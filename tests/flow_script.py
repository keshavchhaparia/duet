"""A scripted conversation for engine tests: the model's replies are given in order, a few characters at a
time, and every tool call is recorded. No network, no model."""

from __future__ import annotations

import asyncio
import copy

from duet.flows.conversation import FlowConversation
from duet.flows.flow_config import load_flow
from duet.flows.model import ModelFailed


def eq(to: str, *rules) -> dict:
    return {"to": to, "condition": {"type": "equation", "match": "all", "rules": [list(r) for r in rules]}}


def when(to: str, text: str) -> dict:
    return {"to": to, "condition": {"type": "prompt", "text": text}}


DOWN = "(no model answers)"   # a reply that fails


class Script:
    """One conversation. ``say`` queues the model's replies and sends the caller's words; ``answers`` maps a
    tool id to its reply, or to an async function of the arguments."""

    def __init__(self, flow: dict, answers: dict | None = None, channel: str = "chat", chunk: int = 7, saved: dict | None = None):
        self.replies, self.prompts, self.requests, self.calls, self.keys, self.events = [], [], [], [], [], []
        self.answers, self.chunk = answers or {}, chunk
        how = {"stream": self._model, "tool": self._tool, "on_event": self.events.append}
        agent = load_flow(flow)
        self.conv = FlowConversation.restore(agent, saved, **how) if saved else FlowConversation(agent, channel, **how)

    @property
    def st(self):
        return self.conv.state

    def _model(self, system, messages, model):
        self.prompts.append(system)
        self.requests.append(messages)
        reply = self.replies.pop(0) if self.replies else "[] (the script has run out)"

        async def gen():
            if reply is DOWN:
                raise ModelFailed("down", spoken=False)
            for i in range(0, len(reply), self.chunk):
                yield reply[i:i + self.chunk]
        return gen()

    async def _tool(self, tool, args):
        self.calls.append((tool["id"], dict(args)))
        self.keys.append(tool["headers"].get("Idempotency-Key"))
        answer = self.answers.get(tool["id"], {})
        return await answer(args) if callable(answer) else answer

    async def listen(self, pieces) -> str:
        return "".join([p async for p in pieces]).strip()

    async def start(self, *replies: str) -> str:
        self.replies += replies
        return await self.listen(self.conv.start())

    async def say(self, words: str, *replies: str) -> str:
        self.replies += replies
        return await self.listen(self.conv.send(words))

    async def tap(self, values: dict, *replies: str) -> str:
        self.replies += replies
        return await self.listen(self.conv.submit(values))

    async def cut_off(self, words: str, *replies: str, until: asyncio.Event, heard: str | None = None) -> None:
        """The caller cuts in on the reply to ``words`` once ``until`` is set, as the voice shell does it: the
        turn is cancelled, then the conversation is told."""
        self.replies += replies
        turn = asyncio.ensure_future(self.listen(self.conv.send(words)))
        await asyncio.wait_for(until.wait(), 5)
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)
        self.conv.interrupted(heard)

    async def fail(self, words: str, *replies: str) -> None:
        """A turn in which the model goes down, and the shell puts the conversation back as it was before it."""
        before = copy.deepcopy(self.conv.snapshot())
        self.replies += [*replies, DOWN]
        try:
            await self.listen(self.conv.send(words))
        except ModelFailed:
            self.conv.rewind(before)
            return
        raise AssertionError("the turn did not fail")

    def kinds(self) -> list[str]:
        return [e["type"] for e in self.events]
