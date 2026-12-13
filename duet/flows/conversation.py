"""One conversation with a flow agent, the same for every shell (chat over REST + SSE, voice over Pipecat,
the simulator): start it, send what the person said, submit what they picked on screen, open the screen.
Each yields the agent's text in pieces; everything else (moves, tools, components) goes to ``on_event``.

An agent embedded in a website also sees the page the person has open (``see``, page.py) and hears what
the website reports (``event``: "project created"), which settles values and moves the flow on.

The state round-trips through ``snapshot`` / ``restore``, so a chat shell can keep it between requests.
"""

from __future__ import annotations

import copy
from dataclasses import asdict
from datetime import datetime
from typing import AsyncIterator, Callable

from . import kb_search
from . import page as page_context
from .common import client
from .flow_config import CHANNELS, llm_options
from .graph import CallState, Var
from .graph_turn import CallRun, Stream, ToolCall, Turn, openai_stream
from .history import history
from .tools import call_tool

SCREEN = "screen"  # a voice call with its page open; its channel stays "voice"


class FlowConversation:
    def __init__(self, agent: dict, channel: str, *, stream: Stream | None = None, tool: ToolCall = call_tool,
                 on_event: Callable[[dict], None] = lambda e: None, values: dict | None = None,
                 knowledge: kb_search.Knowledge | None = None):
        """``knowledge``: the server's shared search and models; by default built once from Duet's settings."""
        if channel not in CHANNELS:
            raise ValueError(f"channel must be one of {', '.join(CHANNELS)}")
        if channel not in agent["channels"]:
            raise ValueError(f"agent {agent['id']} does not run in {channel}")
        self.agent, self.messages = agent, []
        state = CallState(agent, channel=channel)
        state.start(values)
        self.run = CallRun(state, on_event=on_event, knowledge=kb_search.for_flow(agent, knowledge))
        self.turn = Turn(self.run, stream or openai_stream(client(), options=lambda m: llm_options(agent, m)), tool)

    @property
    def state(self) -> CallState:
        return self.run.state

    @property
    def ended(self) -> dict | None:
        return self.run.handoff[-1] if self.run.handoff else None

    async def start(self) -> AsyncIterator[str]:
        """The agent's opening, when the agent speaks first; nothing otherwise."""
        if self.agent["start_speaker"] != "agent":
            # The person speaks first: enter the start node now, so their first message has a step to answer.
            self.state.settle(self.agent["start_node_id"])
            self.run.emit("enter", path=[self.state.node], why="start")
            return
        async for text in self._speak(self.turn.opening(history(self.messages, self.run))):
            yield text

    async def send(self, text: str, images: list[str] | None = None) -> AsyncIterator[str]:
        """The person's turn, typed or spoken. ``images``: photos sent with it (data URLs), which the
        model sees with the turn (``photos_kept`` in the agent's settings says how many stay)."""
        self.messages.append({"role": "user", "content": text, **({"images": list(images)} if images else {})})
        self.run.emit("user", text=text, **({"photos": len(images)} if images else {}))
        async for piece in self._speak(self.turn.reply(history(self.messages, self.run))):
            yield piece

    async def submit(self, values: dict) -> AsyncIterator[str]:
        """What the person picked or filled in on screen: settled at once, then the agent replies to it.
        The history gets a plain line for it, so the model and the transcript see what happened."""
        before = self.state.values()
        ignored = self.state.submit(values)
        kept = {k: v for k, v in values.items() if k not in ignored}
        self.state.submitted = {k for k in kept if self.state.values().get(k) != before.get(k)}
        self.run.emit("submitted", values=kept, ignored=ignored)
        line = "Submitted: " + "; ".join(f"{self.state.var_defs[k]['description']}: {v}" for k, v in kept.items())
        async for piece in self.send(line):
            yield piece

    def see(self, page) -> None:
        """The website page the person has open now, as the embed captured it. Checked and trimmed here
        (page.clean), then shown to every reply until the next one replaces it. None or junk clears it."""
        self.state.page = page_context.clean(page)
        if self.state.page:
            self.run.emit("page", path=self.state.page["path"], title=self.state.page["title"],
                          elements=len(self.state.page["elements"]), omitted=self.state.page["omitted"])

    async def event(self, name: str, values: dict | None = None, reply: bool = True) -> AsyncIterator[str]:
        """Something happened in the website the agent is embedded in ("project_created"). Its values are
        settled like a submit, and the flow moves on through every step they settle before the agent replies,
        so the reply comes from where the person really is. ``reply=False``: settle quietly (the
        conversation has not started yet); the history keeps a line for it either way."""
        name = page_context.event_name(name)
        values = {k: page_context.redact(v) if isinstance(v, str) else v for k, v in (values or {}).items()}
        # A declared event (flow "events") brings its own values; what the website sends wins over them.
        declared = next((e for e in self.state.flow["events"] if e["id"] == name), None)
        if declared:
            values = {**declared["sets"], **values}
        ignored = self.state.submit(values)
        kept = {k: v for k, v in values.items() if k not in ignored}
        self.run.emit("app_event", name=name, values=kept, ignored=ignored)
        if self.state.node:
            start = len(self.state.visited)
            self.state.settle(self.state.node, moved=False)
            if len(self.state.visited) > start:
                self.run.emit("enter", path=self.state.visited[start:], why="app_event")
        details = "; ".join(f"{self.state.var_defs[k]['description']}: {v}" for k, v in kept.items())
        meaning = f": {declared['description']}" if declared else ""
        line = f"App event: {name}{meaning}" + (f" ({details})" if details else "")
        if not reply:
            self.messages.append({"role": "user", "content": line})
            return
        async for piece in self.send(line):
            yield piece

    def open_screen(self) -> list[dict]:
        """A voice call's page has opened: from now on components show there. Returns what it shows now."""
        self.state.screen_open = True
        self.run.emit("screen", open=True)
        # Before the conversation has entered a node, there is nothing to show yet: the first reply shows it.
        return self.run.show_components() if self.state.node else []

    async def _speak(self, pieces) -> AsyncIterator[str]:
        async for _source, text in pieces:
            if text:
                yield text
        self.messages.append({"role": "assistant", "content": self.turn.said()})

    # ---- saved state, for a chat shell that keeps conversations between requests -------------

    def snapshot(self) -> dict:
        st, run = self.state, self.run
        return {"agent_id": self.agent["id"], "channel": st.channel, "screen_open": st.screen_open,
                "node": st.node, "vars": {k: asdict(v) for k, v in st.vars.items()}, "visited": st.visited,
                "back": st.back, "tool_results": st.tool_results, "ended": st.ended, "held": st.held,
                "said_back": sorted(st.said_back), "started": st.started.isoformat(),
                "reply_notes": run.reply_notes, "shown": sorted(run.shown), "open_inputs": run.open_inputs,
                "reshown": run.reshown, "entered_with": st.entered_with, "shown_at": run.shown_at,
                "entries": st.entries,
                "handoff": run.handoff,
                "messages": self.messages, "page": st.page}

    @classmethod
    def restore(cls, agent: dict, saved: dict, **kwargs) -> "FlowConversation":
        saved = copy.deepcopy(saved)  # the restored conversation must not change the caller's dict
        conv = cls(agent, saved["channel"], **kwargs)
        st, run = conv.state, conv.run
        st.screen_open, st.node, st.visited, st.back = saved["screen_open"], saved["node"], saved["visited"], saved["back"]
        st.vars = {k: Var(**v) for k, v in saved["vars"].items()}
        st.tool_results, st.ended, st.held = saved["tool_results"], saved["ended"], saved["held"]
        st.said_back, st.started = set(saved["said_back"]), datetime.fromisoformat(saved["started"])
        run.reply_notes, run.shown, run.handoff = saved["reply_notes"], set(saved["shown"]), saved["handoff"]
        # snapshots from before inputs were tracked have none of these
        run.open_inputs, run.reshown = saved.get("open_inputs", {}), saved.get("reshown", {})
        st.entered_with = saved.get("entered_with", {})
        run.shown_at, st.entries = saved.get("shown_at", {}), saved.get("entries", {})
        conv.messages = saved["messages"]
        st.page = saved.get("page")  # snapshots from before pages had none
        return conv
