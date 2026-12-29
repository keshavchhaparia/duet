"""Tool calls that change something outside the conversation (a booking, a refund), sent once.

A tool says so with ``"changes": true``, or by asking the customer first (asking.py). Anything else is a lookup: it goes straight to the tool, is cancelled with
the turn that asked for it, and runs again when asked again. For a tool that changes something:

* Sent once. The same tool with the same arguments (2 and "2" are the same, see ``plain``), once it has succeeded in
  this conversation, is not sent again: its saved result is used. While a request is still on its way, asking for it again waits for that one.
* It goes out with an ``Idempotency-Key`` header, the same for every attempt at the same request, so a system that
  honours the header treats a second attempt as the first.
* The caller cutting in stops the wait, never the request. What it answered is handed over by ``settle``, which is
  called before the next reply.
* One at a time. A request with other details waits until the earlier one of the same tool has its answer. A shell
  that can talk in the meantime asks ``overlapping`` first and tells the person instead of waiting.
* Written down before it goes out. ``save`` gets each request as it is sent and again with its answer, so a process
  killed in between leaves "no answer", not a blank (``merged`` puts them back into a snapshot).
* No answer is not a failure. ``{"error": ..., "unknown": true}`` means it may have gone through. Only an answer
  counts as done, so asking again sends it again, under the same key.

What this cannot know: whether a reply with no "error" is a refusal in polite words ({"status": "full"}). It counts
as a success, and the same request later gets the same reply. A system that refuses should answer with an HTTP
error. And a request that sets something back and forth (move to Monday, to Friday, to Monday again) is not sent the
third time: leave ``changes`` off for a tool whose repeats do no harm. And whether another process still has the
request on its way: this one calls it unanswered, and until the answer is saved only the key keeps a second attempt
from being a second booking.

Nothing here knows about flows, so any kind of agent can use it.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from .common import env
from .tools import failed

ToolCall = Callable[[dict, dict], Awaitable[Any]]  # (tool, arguments) -> its reply, or {"error": ...}

# How long the next reply waits for a request the caller cut in on. Past it the reply is made without the answer.
SETTLE_MS = int(env("FF_TOOL_SETTLE_MS", "2000"))
KEY_HEADER = "Idempotency-Key"

# Requests on their way, by key, for the whole process: asyncio keeps no strong reference to a task, and a
# conversation restored from its snapshot while its request is still running can wait for that one.
_on_its_way: dict[str, asyncio.Task] = {}


def unknown(result) -> bool:
    """Whether a tool call ended without an answer: it may have gone through."""
    return failed(result) and bool(result.get("unknown"))


def plain(args: dict) -> dict:
    """The arguments as they are compared: a model writes the same value as 2 or "2", true or "true"."""
    def text(value):
        if isinstance(value, bool):
            return str(value).lower()
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value).strip() if isinstance(value, (str, int, float)) else value
    return {name: text(value) for name, value in args.items()}


def merged(saved: list | None, log: list[dict]) -> list[dict]:
    """A snapshot's requests with ``log``, what ``save`` was given since: each request once, as it was last known. One
    whose latest answer the snapshot had not used is handed over by the next ``settle``."""
    runs = {r["key"]: r for r in saved or []}
    for run in log:
        old = runs.get(run["key"])
        had = old is not None and old["used"] and run["answered"] and old["result"] == run["result"]
        runs[run["key"]] = {**run, "used": had}
    return list(runs.values())


@dataclass
class _Request:
    key: str
    tool: str
    args: dict
    about: dict = field(default_factory=dict)   # whatever the caller of ``run`` wants back with a late answer
    result: Any = None
    answered: bool = False
    used: bool = False              # the conversation has had the result
    task: asyncio.Task | None = None  # not saved

    def on_its_way(self) -> bool:
        return self.task is not None and not self.task.done()

    def collect(self) -> None:
        """Take the answer of a finished request."""
        if not self.answered and self.task is not None and self.task.done() and not self.task.cancelled():
            self.result, self.answered = self.task.result(), True

    def saved(self) -> dict:
        return copy.deepcopy({"key": self.key, "tool": self.tool, "args": self.args, "about": self.about,
                              "result": self.result, "answered": self.answered, "used": self.used})

    def told(self) -> dict:
        return copy.deepcopy({"tool": self.tool, "args": self.args, "about": self.about, "result": self.result})


class ToolRuns:
    """One conversation's tool calls. ``saved``: an earlier ``snapshot``. ``save`` is called with a request about to go
    out, and again with its answer, even when the conversation has moved on or its turn was lost. If it raises, the
    request is not sent."""

    def __init__(self, conversation_id: str, tool: ToolCall, saved: list | None = None,
                 save: Callable[[dict], None] = lambda run: None):
        self.conversation_id, self.tool, self.save = conversation_id, tool, save
        self._requests = {r["key"]: _Request(**copy.deepcopy(r)) for r in saved or []}
        for key, request in self._requests.items():
            if not request.answered:
                request.task = _on_its_way.get(key)

    async def run(self, tool: dict, args: dict, about: dict | None = None) -> Any:
        """The tool's reply, as the tool returns it. ``about`` comes back from ``settle`` with a late answer."""
        if not tool.get("changes"):
            return await self.tool(tool, args)
        key = self._key(tool["id"], args)
        while others := [r.task for r in self._requests.values() if r.tool == tool["id"] and r.key != key and r.on_its_way()]:
            await asyncio.wait(others)
        request = self._requests.get(key)
        if request:
            request.collect()
        if request is None or not (request.on_its_way() or (request.answered and not failed(request.result))):
            request = _Request(key, tool["id"], copy.deepcopy(args), dict(about or {}))
            self.save(request.saved())
            self._requests[key] = request
            request.task = self._send(request, tool)
        if not request.answered:
            await asyncio.shield(request.task)   # the caller cutting in ends this wait, not the request
            request.collect()
        request.used = True
        return copy.deepcopy(request.result)

    def done(self, tool_id: str, args: dict) -> bool:
        """Whether this very request succeeded and the conversation has had its answer: ``run`` would return that
        answer and send nothing."""
        request = self._requests.get(self._key(tool_id, args))
        return request is not None and request.used and request.answered and not failed(request.result)

    def went_through(self, tool_id: str) -> list[dict]:
        """The arguments of this tool's requests that succeeded in this conversation."""
        return [copy.deepcopy(r.args) for r in self._requests.values()
                if r.tool == tool_id and r.answered and not failed(r.result)]

    async def settle(self) -> list[dict]:
        """The answers the conversation has not had, [{"tool", "args", "about", "result"}]: requests the caller cut in on
        that have finished since. Waits up to ``SETTLE_MS`` for those still on their way."""
        waiting = [r.task for r in self._requests.values() if not r.used and r.on_its_way()]
        if waiting:
            await asyncio.wait(waiting, timeout=SETTLE_MS / 1000)
        out = []
        for request in self._requests.values():
            request.collect()
            if request.used or request.on_its_way():
                continue
            if not request.answered:   # saved while on its way, and nothing here is waiting for it any more
                request.result, request.answered = {"error": "the answer was lost", "unknown": True}, True
                self.save(request.saved())
            request.used = True
            out.append(request.told())
        return out

    def rewind(self, saved: list) -> None:
        """The conversation went back to ``saved``, an earlier ``snapshot``. The requests did not: each one whose
        answer it had only since then is handed over again by the next ``settle``."""
        had = {r["key"]: r["result"] for r in saved if r["used"]}
        for request in self._requests.values():
            if request.key not in had or had[request.key] != request.result:
                request.used = False

    def unanswered(self) -> list[dict]:
        """The requests still on their way, [{"tool", "args", "about", "result": None}]."""
        return [r.told() for r in self._requests.values() if r.on_its_way()]

    def overlapping(self, tool_id: str, args: dict) -> list[dict]:
        """The requests still on their way for this tool with other arguments, as ``unanswered`` gives them."""
        return [r for r in self.unanswered() if r["tool"] == tool_id and plain(r["args"]) != plain(args)]

    def snapshot(self) -> list[dict]:
        for request in self._requests.values():
            request.collect()
        return [r.saved() for r in self._requests.values()]

    def _key(self, tool_id: str, args: dict) -> str:
        parts = json.dumps([self.conversation_id, tool_id, plain(args)], sort_keys=True, default=str)
        return hashlib.sha256(parts.encode()).hexdigest()

    def _send(self, request: _Request, tool: dict) -> asyncio.Task:
        key, keyed = request.key, {**tool, "headers": {**tool.get("headers", {}), KEY_HEADER: request.key}}

        async def send():
            try:
                result = await self.tool(keyed, request.args)
            except Exception as exc:   # it had been sent, so nobody can say it failed
                result = {"error": f"{type(exc).__name__}: {exc}"[:300], "unknown": True}
            try:
                self.save({**request.saved(), "result": copy.deepcopy(result), "answered": True})
            except Exception as exc:   # it is saved as sent, so it reads as unanswered later: true enough
                logger.error(f"[TOOL] {request.tool}: its answer was not saved ({type(exc).__name__})")
            return result
        task = _on_its_way[key] = asyncio.ensure_future(send())
        task.add_done_callback(lambda done: _on_its_way.pop(key, None) if _on_its_way.get(key) is done else None)
        return task
