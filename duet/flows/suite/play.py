"""A person plays the caller: a live conversation with the agent's saved version, in any mode the agent runs
in, answered by the same mock tools a suite run uses. What happened (transcript, steps, values, tool calls,
ending) is kept so the conversation can be drafted into a test case (``generate.draft_from_play``).

Simulated callers find what a script tells them to; a person finds what nobody thought to script. Voice is
played as typed text, as in a suite run (see note 13: voice is simulated as text only).

Sessions live in the server process, like runs: a restart ends them. The oldest is dropped past
``FF_SUITE_PLAY_SESSIONS``.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field

from duet.flows import a2ui
from duet.flows.components import ComponentError, Screen
from duet.flows.conversation import FlowConversation
from duet.flows.harness.loop import flow_conversation, or_lost

from .campaign import path_of


class PlayError(ValueError):
    """Something a person can fix: an unknown session, a turn while the agent is still replying."""


@dataclass
class Play:
    id: str
    agent_id: str
    version: int | None
    mode: str
    tool_overrides: dict
    start_values: dict
    conv: FlowConversation | None = None
    events: list[dict] = field(default_factory=list)
    transcript: list[dict] = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    shown: Screen = field(default_factory=Screen)   # what the person's screen shows, as in the chat page

    def on_event(self, event: dict) -> None:
        """Every engine event is kept; components also go on the screen, under the reply being made now."""
        self.events.append(event)
        message = sum(1 for t in self.transcript if t["role"] == "agent")
        for item in self.shown.follow(event):
            item.setdefault("message", message)

    def path(self) -> list[str]:
        return path_of([p for e in self.events if e["type"] in ("enter", "notes") for p in e.get("path", [])])

    def tools(self) -> list[dict]:
        return [{"tool": e["tool"], "args": e.get("args", {}), "result": e.get("result")}
                for e in self.events if e["type"] == "tool"]

    def screen(self) -> list[dict]:
        """Components shown and still open. A voice call shows none: the person only hears it."""
        return [] if self.mode == "voice" else self.shown.open()

    def surfaces(self) -> list[dict]:
        """Everything shown, open or not, as A2UI activities with the index of the agent message they follow."""
        if self.mode == "voice":
            return []
        return [{"message": c["message"], **a2ui.activity(c)} for c in self.shown.items]

    def view(self) -> dict:
        ended = self.conv.ended if self.conv else None
        return {"id": self.id, "agent_id": self.agent_id, "version": self.version, "mode": self.mode,
                "tool_overrides": self.tool_overrides, "start_values": self.start_values,
                "transcript": self.transcript, "node": self.conv.state.node if self.conv else None,
                "values": self.conv.state.values() if self.conv else {}, "path": self.path(), "tools": self.tools(),
                "screen": self.screen(), "surfaces": self.surfaces(), "ended": ended["id"] if ended else None}


class Plays:
    """The live sessions, oldest dropped first past ``cap``."""

    def __init__(self, cap: int):
        self.cap = cap
        self._plays: OrderedDict[str, Play] = OrderedDict()

    def get(self, play_id: str) -> Play:
        play = self._plays.get(play_id)
        if play is None:
            raise PlayError(f"no conversation '{play_id}' (it ended, or the server restarted)")
        return play

    async def start(self, agent: dict, version: int | None, mode: str, *, stream, tool,
                    tool_overrides: dict | None = None, start_values: dict | None = None) -> Play:
        """A new conversation, with the agent's opening already said when it speaks first."""
        play = Play(id=uuid.uuid4().hex[:12], agent_id=agent["id"], version=version, mode=mode,
                    tool_overrides=dict(tool_overrides or {}), start_values=dict(start_values or {}),
                    shown=Screen(max_chars=agent["component_inputs"]["max_chars"]))
        make = flow_conversation(stream, tool, values=play.start_values or None)
        play.conv = make(agent, mode, play.on_event)
        self._plays[play.id] = play
        while len(self._plays) > self.cap:
            self._plays.popitem(last=False)
        await self._agent_says(play, play.conv.start())
        return play

    async def say(self, play_id: str, text: str = "", values: dict | None = None, on_piece=None,
                  action: dict | None = None) -> Play:
        """The person's turn: words, or what they picked on screen: ``values`` by field, or ``action``, the
        A2UI action the drawn surface sent. Both are checked as the chat page checks them (components.py).
        ``on_piece(text)`` hears the agent's reply as it is written, for a page that shows it word by word."""
        play = self.get(play_id)
        if play.lock.locked():
            raise PlayError("the agent is still replying")
        if play.conv.ended:
            raise PlayError("this conversation has ended")
        async with play.lock:
            if values or action:
                if play.mode == "voice":
                    raise PlayError("a voice call has no screen")
                try:
                    _, values = (a2ui.answer(action, play.shown) if action else play.shown.answer_fields(values))
                except ComponentError as exc:
                    raise PlayError(str(exc))
                play.transcript.append({"role": "user", "text": f"(used on screen: {json.dumps(values)})", "used": dict(values)})
                await self._agent_says(play, play.conv.submit(dict(values)), on_piece)
            elif text.strip():
                play.transcript.append({"role": "user", "text": text.strip()})
                await self._agent_says(play, play.conv.send(text.strip()), on_piece)
            else:
                raise PlayError("say something, or pick something on screen")
        return play

    @staticmethod
    async def _agent_says(play: Play, pieces, on_piece=None) -> None:
        parts, start = [], len(play.events)
        async for p in or_lost(play.conv, pieces, play.on_event):
            parts.append(p)
            if on_piece:
                on_piece(p)
        said = "".join(parts).strip()
        if said:
            lost = {"lost": True} if any(e["type"] == "turn_lost" for e in play.events[start:]) else {}
            play.transcript.append({"role": "agent", "text": said, **lost})
