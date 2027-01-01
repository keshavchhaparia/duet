"""One conversation with a flow agent, the same for every shell (chat over REST + SSE, voice over Pipecat,
the simulator): start it, send what the person said, submit what they picked on screen, open the screen.
Each yields the agent's text in pieces; everything else (moves, tools, components) goes to ``on_event``.
A shell that stops a reply midway (the caller cut in) calls ``interrupted`` before the next turn.

An agent embedded in a website also sees the page the person has open (``see``, page.py) and hears what
the website reports (``event``: "project created"), which settles values and moves the flow on.

The state round-trips through ``snapshot`` / ``restore``, so a chat shell can keep it between requests.
"""

from __future__ import annotations

import copy
import uuid
from dataclasses import asdict
from datetime import datetime
from typing import AsyncIterator, Callable

from . import kb_search, phrasing, second_look
from . import page as page_context
from .asking import APP_EVENT
from .flow_config import CHANNELS, llm_options
from .graph import CallState, Var
from .graph_turn import CLAIM_CHECK_MODEL, CallRun, Stream, ToolCall, Turn
from .history import history
from .model import reply_stream
from .tool_runs import ToolRuns
from .tools import call_tool

SCREEN = "screen"  # a voice call with its page open; its channel stays "voice"


class FlowConversation:
    def __init__(self, agent: dict, channel: str, *, stream: Stream | None = None, tool: ToolCall = call_tool,
                 on_event: Callable[[dict], None] = lambda e: None, values: dict | None = None,
                 knowledge: kb_search.Knowledge | None = None, conversation_id: str | None = None):
        """``knowledge``: the server's shared search and models; by default built once from Duet's settings.
        ``conversation_id``: names this conversation to the systems its tools change (tool_runs.py); made up when
        not given, and kept in the snapshot."""
        if channel not in CHANNELS:
            raise ValueError(f"channel must be one of {', '.join(CHANNELS)}")
        if channel not in agent["channels"]:
            raise ValueError(f"agent {agent['id']} does not run in {channel}")
        self.agent, self.messages = agent, []
        self.conversation_id = conversation_id or uuid.uuid4().hex
        self._replying = False  # a reply is being made; stopped now, ``interrupted`` must be called
        state = CallState(agent, channel=channel)
        state.start(values)
        self.run = CallRun(state, on_event=on_event, knowledge=kb_search.for_flow(agent, knowledge))
        if stream is None:
            phrasing.prepare(agent)
        self.turn = Turn(self.run, stream or reply_stream(
            options=lambda m: llm_options(agent, m), on_event=lambda e: on_event({"node": self.state.node, **e})),
            tool, ToolRuns(self.conversation_id, tool))
        self.turn.second_look = second_look.MODEL if stream is None else ""     # a stream of one's own answers for the reply alone
        self.turn.claim_check = CLAIM_CHECK_MODEL if stream is None else ""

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
        self.state.submitted |= {k for k in kept if self.state.values().get(k) != before.get(k)}
        self.run.emit("submitted", values=kept, ignored=ignored)
        line = "Submitted: " + ("; ".join(f"{self.state.var_defs[k]['description']}: {v}" for k, v in kept.items())
                                or "(an answer that no longer applies)")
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
        before = self.state.values()
        ignored = self.state.submit(values)
        kept = {k: v for k, v in values.items() if k not in ignored}
        # A detail given before that is another one now: what was looked up for it has to be looked up again.
        self.state.submitted |= {k for k in kept if before.get(k) and self.state.values()[k] != before[k]}
        self.run.emit("app_event", name=name, values=kept, ignored=ignored)
        if self.state.node:
            start, stood = len(self.state.visited), self.state.node
            self.state.settle(self.state.node, moved=False)
            if self.state.node != stood:
                self.state.submitted -= set(self.state.nodes[stood].get("collects", []))   # the way on from it was taken
            if len(self.state.visited) > start:
                self.run.emit("enter", path=self.state.visited[start:], why="app_event")
        details = "; ".join(f"{self.state.var_defs[k]['description']}: {v}" for k, v in kept.items())
        meaning = f": {declared['description']}" if declared else ""
        line = f"{APP_EVENT} {name}{meaning}" + (f" ({details})" if details else "")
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

    def keep_runs(self, save: Callable[[dict], None]) -> None:
        """Have ``save`` write down each request that changes something, before it goes out and once it is answered
        (tool_runs.py). A shell that saves the conversation only after a turn needs it: the turn may never finish."""
        self.turn.runs.save = save

    def close_screen(self) -> None:
        """The call's page has closed: the agent stops counting on it. What it showed stays shown, for a reopen."""
        self.state.screen_open = False
        self.run.emit("screen", open=False)

    def interrupted(self, heard: str | None = None) -> None:
        """The person cut in. Call it after stopping the reply being made (cancel the task reading it): what was said
        so far joins the history, and the call goes back from a step it cannot wait in. With no reply being made it
        does nothing, unless ``heard`` is given.

        ``heard``: how much of the last reply the person really heard, when the shell knows (a voice is still
        speaking after the reply is made). The history then holds that, and a question asked before sending something,
        or a read-back, cut short in it does not count as asked."""
        said = self.turn.said()
        if self._replying:
            self._replying = False
            self.turn.interrupted()
            if said:
                self.messages.append({"role": "assistant", "content": said})
        if heard is None or not self.messages or self.messages[-1]["role"] != "assistant":
            return
        self.state.questions.heard_only(heard)
        self.state.note_said_back(heard)
        self.messages.pop()
        if heard.strip():
            self.messages.append({"role": "assistant", "content": heard})

    def filling_in(self) -> bool:
        """Whether the person has something open on their screen to fill in or pick from."""
        return bool(self.state.screen_open and self.run.open_inputs)

    def check_in(self, line: str, seconds: float) -> None:
        """The person has said nothing for ``seconds``, so the shell says ``line`` ("Are you still there?"). What they say
        next answers that: a question asked before it, to go ahead or whether a detail is right, was not answered and is
        asked again."""
        self.state.questions.heard_only("")
        self.state.said_back = set()
        self.run.emit("quiet", seconds=seconds)
        self.messages.append({"role": "assistant", "content": line})

    def rewind(self, saved: dict) -> None:
        """Undo a turn that failed: back to ``saved``, a snapshot from before it, so the person can say it again.
        What they have open now (the page, the screen) stays. An opening has nothing before it to go back to:
        the call stays on its first step, which the person's next words need.

        What the turn's tools changed outside is not undone, because it happened: those requests stay known, so
        nothing is sent twice, and the next reply is told their answers and has the values they filled."""
        if not saved["node"]:
            self.interrupted()
            return
        page, screen_open = self.state.page, self.state.screen_open
        changes = [r for r in self.state.tool_results if "sent_for" in r]
        self.run.state = CallState(self.agent, channel=saved["channel"])
        self._load(saved)
        for entry in changes:
            if entry not in self.state.tool_results:
                self.state.file_result(entry)
        self.turn.runs.rewind(saved.get("tool_runs") or [])
        self._replying = False
        self.state.page, self.state.screen_open = page, screen_open
        self.run.emit("rewound", open=[{"node": key.split(":", 1)[0], "id": key.split(":", 1)[1],
                                        "seq": self.run.reshown.get(key, 0)} for key in self.run.open_inputs])

    async def _speak(self, pieces) -> AsyncIterator[str]:
        self._replying = True
        async for _source, text in pieces:
            if text:
                yield text
        self._replying = False
        self.messages.append({"role": "assistant", "content": self.turn.said()})

    # ---- saved state, for a chat shell that keeps conversations between requests -------------

    def snapshot(self) -> dict:
        st, run = self.state, self.run
        return {"agent_id": self.agent["id"], "conversation_id": self.conversation_id, "channel": st.channel, "screen_open": st.screen_open,
                "node": st.node, "vars": {k: asdict(v) for k, v in st.vars.items()}, "visited": st.visited,
                "back": st.back, "tool_results": st.tool_results, "ended": st.ended, "held": st.held, "pressed": st.pressed,
                "said_back": sorted(st.said_back), "started": st.started.isoformat(),
                "reply_notes": run.reply_notes, "shown": sorted(run.shown), "open_inputs": run.open_inputs,
                "reshown": run.reshown, "entered_with": st.entered_with, "shown_at": run.shown_at,
                "entries": st.entries, "submitted": sorted(st.submitted),
                "handoff": run.handoff,
                "questions": st.questions.snapshot(), "sources": st.sources, "found_with": st.found_with, "not_taken": st.not_taken, "maybe": st.maybe, "weighed": st.weighed, "ahead": st.ahead, "told": st.told, "stood": st.stood, "passed_over": st.passed_over, "talk": st.talk, "hop": st.hop,
                "tool_runs": self.turn.runs.snapshot(),
                "messages": self.messages, "page": st.page}

    @classmethod
    def restore(cls, agent: dict, saved: dict, **kwargs) -> "FlowConversation":
        # snapshots from before 2026-12-29 have no id, no questions asked first and no tool runs
        conv = cls(agent, saved["channel"], **{"conversation_id": saved.get("conversation_id"), **kwargs})
        conv.turn.runs = ToolRuns(conv.conversation_id, conv.turn.tool, saved.get("tool_runs"))
        conv._load(saved)
        return conv

    def _load(self, saved: dict) -> None:
        """The state of a snapshot, all but its tool runs: ``restore`` takes those, ``rewind`` keeps the ones it has."""
        saved = copy.deepcopy(saved)  # the restored conversation must not change the caller's dict
        st, run = self.state, self.run
        st.screen_open, st.node, st.visited, st.back = saved["screen_open"], saved["node"], saved["visited"], saved["back"]
        st.vars = {k: Var(**v) for k, v in saved["vars"].items()}
        st.tool_results, st.ended, st.held = saved["tool_results"], saved["ended"], saved["held"]
        st.pressed = saved.get("pressed")   # not in calls saved before 2026-12-30
        st.said_back, st.started = set(saved["said_back"]), datetime.fromisoformat(saved["started"])
        run.reply_notes, run.shown, run.handoff = saved["reply_notes"], set(saved["shown"]), saved["handoff"]
        # snapshots from before inputs were tracked have none of these
        run.open_inputs, run.reshown = saved.get("open_inputs", {}), saved.get("reshown", {})
        st.entered_with = saved.get("entered_with", {})
        run.shown_at, st.entries = saved.get("shown_at", {}), saved.get("entries", {})
        st.submitted = set(saved.get("submitted", []))
        st.questions.load(saved.get("questions"))
        st.found_with = saved.get("found_with", {})
        st.not_taken, st.maybe = saved.get("not_taken", {}), saved.get("maybe", {})
        st.weighed, st.ahead = saved.get("weighed", []), saved.get("ahead", {})
        st.told, st.passed_over = saved.get("told", {}), saved.get("passed_over", [])
        st.stood = saved.get("stood", [None, 0])
        st.sources, st.talk, st.hop = saved.get("sources", {}), saved.get("talk", saved["node"]), saved.get("hop")
        self.messages = saved["messages"]
        st.page = saved.get("page")  # snapshots from before pages had none
