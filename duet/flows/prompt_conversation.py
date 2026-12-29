"""One conversation with a prompt agent, for the same shells, harness and tests as a flow's.

It *is* a ``FlowConversation``, on the one-step flow a prompt agent compiles to (prompt_config.py): what the person has
on screen, what the website reports and what is recorded work as they do there. Only two things differ. The replies are
made by ``PromptTurn``, with the model's own tool calls. And beside the messages it keeps the ``steps`` of each reply:
its words, calls and results in order, which the model reads back on later turns. They are kept apart from the messages
because a chat page is sent those, and what a tool returned is not the person's to read.
"""

from __future__ import annotations

import copy
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict
from datetime import datetime

from . import kb_search, phrasing
from .conversation import FlowConversation
from .flow_config import CHANNELS
from .graph import CallState, Var, prompt_text
from .graph_turn import CallRun, ToolCall
from .history import keep_latest
from .prompt_turn import PromptStream, PromptTurn, instructions, responses_stream
from .tool_runs import ToolRuns
from .tools import call_tool


EARLIER = "(Earlier turns are not shown. What was written down in them is at the end.)"


def _cut_to(heard: str, steps: list[dict]) -> list[dict]:
    """A reply's steps with only the words that were heard. The calls stay: they happened."""
    left, out = len(heard.split()), []
    for step in steps:
        if "text" in step:
            words = step["text"].split()[:left]
            left -= len(words)
            step = {"text": " ".join(words)}
        if step != {"text": ""}:
            out.append(step)
    return out


class PromptConversation(FlowConversation):
    def __init__(self, agent: dict, channel: str, *, stream: PromptStream | None = None, tool: ToolCall = call_tool,
                 on_event: Callable[[dict], None] = lambda e: None, values: dict | None = None,
                 knowledge: kb_search.Knowledge | None = None, conversation_id: str | None = None,
                 tool_runs: list | None = None, started: datetime | None = None):
        """``conversation_id``, ``tool_runs``, ``started``: a restored conversation's own (``restore``)."""
        if channel not in CHANNELS:
            raise ValueError(f"channel must be one of {', '.join(CHANNELS)}")
        if channel not in agent["channels"]:
            raise ValueError(f"agent {agent['id']} does not run in {channel}")
        self.agent, self.messages = agent, []
        self.steps: dict[str, list[dict]] = {}   # by the reply's place in ``messages``, as text: JSON keys are
        self.conversation_id = conversation_id or uuid.uuid4().hex
        clock = {"started": started} if started else {}
        # What was true when the conversation began, for the parts of the prompt that must never change.
        self.beginning = CallState(agent, node=agent["start_node_id"], channel=channel, **clock)
        self.beginning.start(values)
        state = CallState(agent, channel=channel, started=self.beginning.started)
        state.start(values)
        self.run = CallRun(state, on_event=on_event, knowledge=kb_search.for_flow(agent, knowledge))
        self._replying = False      # as in a flow's: stopped now, ``interrupted`` must be called
        if stream is None:
            phrasing.prepare(agent)
        self.turn = PromptTurn(self.run, stream or responses_stream(agent, self.conversation_id, self._heard_of),
                               ToolRuns(self.conversation_id, tool, tool_runs), instructions(self.beginning),
                               write_phrase=phrasing.write if stream is None else None)

    async def start(self) -> AsyncIterator[str]:
        """Its first message, word for word; nothing when the person speaks first."""
        self._enter()
        self.turn.begin()
        first = prompt_text(self.beginning, self.agent["first_message"]).strip()
        if first:
            yield self.turn.open_with(first)
            self._keep_reply()

    async def send(self, text: str, images: list[str] | None = None) -> AsyncIterator[str]:
        self._enter()
        self.messages.append({"role": "user", "content": text, **({"images": list(images)} if images else {})})
        self.run.emit("user", text=text, **({"photos": len(images)} if images else {}))
        self._replying = True
        async for piece in self.turn.reply(*self._history()):
            yield piece
        self._replying = False
        self._keep_reply()

    def interrupted(self, heard: str | None = None) -> None:
        """The person cut in, as in a flow: what was said and done of the reply is kept. ``heard``: how much of the
        last reply they really heard. A question that a tool asks first, cut short, does not count as asked."""
        if self._replying:
            self._replying = False
            self.turn.interrupted()
            self._keep_reply()
        if heard is None or not self.messages or self.messages[-1]["role"] != "assistant":
            return
        self.state.questions.heard_only(heard)
        at = str(len(self.messages) - 1)
        self.messages.pop()
        self.steps[at] = _cut_to(heard, self.steps.get(at, []))
        if heard.strip():
            self.messages.append({"role": "assistant", "content": heard})

    def _heard_of(self, event: dict) -> None:
        """A model request that failed (model.py), told like everything else that happens."""
        self.run.emit(event["type"], **{k: v for k, v in event.items() if k != "type"})

    def _enter(self) -> None:
        if not self.state.node:
            self.state.enter(self.agent["start_node_id"])
            self.run.emit("enter", path=[self.state.node], why="start")

    def _keep_reply(self) -> None:
        if not self.turn.steps or any(steps is self.turn.steps for steps in self.steps.values()):
            return
        self.steps[str(len(self.messages))] = self.turn.steps
        if said := self.turn.said():        # cut off before a word: nothing for a page to show, but the calls happened
            self.messages.append({"role": "assistant", "content": said})

    def _history(self) -> tuple[list[dict], bool]:
        """The latest messages, each reply with its steps (so a call is never parted from its result), and a reply that
        was cut off before its first word in its place. True when older ones were left out: at most ``messages_kept``
        are sent, and they are dropped a quarter at a time, because each time the beginning changes the provider has
        to read all of it again."""
        keep, count = self.agent["messages_kept"], len(self.messages)
        step = max(1, keep // 4)
        drop = -(-max(0, count - keep) // step) * step
        latest = keep_latest(self.messages, max(1, count - drop), EARLIER)
        left_out, out = count - len(latest), []
        for i, m in enumerate(latest, left_out):
            steps = self.steps.get(str(i))
            if steps and m["role"] != "assistant":
                out.append({"role": "assistant", "content": "", "steps": steps})
            out.append({**m, "steps": steps} if m["role"] == "assistant" else m)
        return out, bool(left_out)

    # ---- saved state ---------------------------------------------------------------------------

    def snapshot(self) -> dict:
        """Everything a later request needs, between any two turns. The fields a shell reads (``node``, ``vars``,
        ``messages``, ``ended``, ``handoff``) are named as in a flow's."""
        st = self.state
        return copy.deepcopy({
            "agent_id": self.agent["id"], "conversation_id": self.conversation_id, "channel": st.channel,
            "screen_open": st.screen_open, "node": st.node, "visited": st.visited, "ended": st.ended,
            "vars": {k: asdict(v) for k, v in st.vars.items()}, "known": self.beginning.values(),
            "started": st.started.isoformat(), "handoff": self.run.handoff, "messages": self.messages, "page": st.page,
            "steps": self.steps, "questions": st.questions.snapshot(), "tool_runs": self.turn.runs.snapshot()})

    @classmethod
    def restore(cls, agent: dict, saved: dict, **kwargs) -> "PromptConversation":
        conv = cls(agent, saved["channel"], values=saved["known"], conversation_id=saved["conversation_id"],
                   tool_runs=copy.deepcopy(saved["tool_runs"]), started=datetime.fromisoformat(saved["started"]), **kwargs)
        conv._load(saved)
        return conv

    def _load(self, saved: dict) -> None:
        """The state in ``saved``, but not its tool runs: what was sent is known to this conversation's own ToolRuns
        (``rewind`` relies on it)."""
        saved, st = copy.deepcopy(saved), self.state
        st.screen_open, st.node, st.visited, st.ended = (saved[k] for k in ("screen_open", "node", "visited", "ended"))
        st.started = self.beginning.started
        # A detail added to the agent since is simply not recorded yet.
        st.vars.update({k: Var(**v) for k, v in saved["vars"].items() if k in st.var_defs})
        st.page, self.messages, self.run.handoff = saved["page"], saved["messages"], saved["handoff"]
        self.steps = saved["steps"]
        self.turn.begin()
        st.questions.load(saved.get("questions"))
