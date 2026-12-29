"""Web chat for flow agents over the AG-UI protocol (https://docs.ag-ui.com, spec 1.0).

    GET  /api/flows/agents               [{id, name, channels}] of the agents that load
    POST /api/flows/sessions             {agent_id} -> {session_id}; the conversation runs in "chat"
    POST /api/flows/run                  an AG-UI RunAgentInput -> text/event-stream of AG-UI events
    GET  /api/flows/sessions/{id}        {messages, node, values, path, ended, components}

A run's input is a RunAgentInput whose ``threadId`` is the session id. The server keeps the
conversation, so it reads only what is new in the run: ``forwardedProps.a2uiAction.userAction`` (a
tap or a submitted form, see a2ui.py), else ``forwardedProps.duetEvent`` ({name, values}: something
the website reported, see FlowConversation.event), else the newest user message, else, before the
conversation has started, nothing (the agent's opening). An event before the start is settled quietly.
Any run may also carry ``forwardedProps.duetPage``, the page the person has open (page.py), which the
agent sees from that run on.

A run streams, in order:

    RUN_STARTED                                    threadId, runId, protocolVersion
    TEXT_MESSAGE_START / _CONTENT / _END           the agent's reply, piece by piece as the model writes it
    STATE_SNAPSHOT                                 {node, values, path, ended} whenever it changed
    ACTIVITY_SNAPSHOT  activityType "a2ui-surface" a component as an A2UI surface (a2ui.py); a submit
                                                   first re-sends the surface it answers, drawn answered
    CUSTOM  name "duet.page_action"                {action: "highlight", ref, name, path}: ring and scroll to
                                                   an element of the person's page, as the reply starts
    RUN_FINISHED | RUN_ERROR                       the last event of every run

Between requests a conversation lives only as its snapshot (``FlowConversation.snapshot``) in a
``SessionStore`` (chat_store.py; the server keeps it in Duet's database); each run restores it. A run's snapshot
is saved only when it finishes, so an abandoned run leaves the conversation as it was. One run at a time per
session (409 otherwise), held by a lease that every event of the run renews: a run whose page went away before
its stream was ever read unlocks the session after FLOWS_RUN_LEASE_SECONDS, and a run that lost its lease saves
nothing.

A run no model answered (model.py) ends as a normal reply, asking the person to say it again; the conversation
is saved as it was before the run. Any other failure is a RUN_ERROR and saves nothing.

What a tool changed outside is not undone with its run. Each such request is saved on its own, before it goes out and
once answered, so the next run knows of it even if the server was killed in between.

A conversation stays on the version of the agent it started with, so a save in the builder changes only new
ones: its values and steps belong to that version. When that version is gone or no longer loads, the answer is
410: carrying on with another version would be a different agent halfway through.
"""

from __future__ import annotations

import os
import sqlite3
import uuid
from contextlib import aclosing
from dataclasses import dataclass, field
from functools import partial
from typing import AsyncIterator, Callable

from ag_ui.core import (PROTOCOL_VERSION, ActivitySnapshotEvent, BaseEvent, CustomEvent, RunAgentInput, RunErrorEvent,
                        RunFinishedEvent, RunStartedEvent, StateSnapshotEvent, TextMessageContentEvent,
                        TextMessageEndEvent, TextMessageStartEvent)
from ag_ui.encoder import EventEncoder
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from loguru import logger
from pydantic import BaseModel

from duet import logs
from duet.history import AGENT, PERSON, History

from . import a2ui, agents, agui
from .chat_store import Leases, LeaseStore, MemoryStore, SessionStore, SqliteLeases, SqliteStore
from .components import AlreadyAnswered, ComponentError, Screen
from .conversation import FlowConversation
from . import store as agent_store
from .flow_config import ConfigError
from .graph_turn import Stream, ToolCall
from .mocks import mock_tool
from .model import ModelFailed, lost_line
from .tool_runs import merged
from .tools import log_details
from .watched import Line, saved_line

CHANNEL = "chat"
MODEL_TROUBLE = ("model_slow", "model_failed")
PAGE_ACTION = "duet.page_action"  # the CUSTOM event's name for a page action
# How long a run keeps its session locked after its last event. Long enough for a slow model or tool
# between two events; short enough that a page that vanished does not lock the chat for long.
LEASE_SECONDS = float(os.getenv("FLOWS_RUN_LEASE_SECONDS", "90"))

router = APIRouter(prefix="/api/flows", tags=["flows"])

# What every conversation talks to. Tests replace these: a scripted stream, no network.
# None means the engine's own default (the OpenAI Responses API with the agent's model).
stream_factory: Callable[[dict], Stream | None] = lambda agent: None
# A POC chat answers tools from their mocks (mocks.py); a tool without one is called for real.
tool: ToolCall = mock_tool


# ---- where conversations are kept between requests ---------------------------------------

# In memory until the server names its database (``keep_in``).
store: SessionStore = MemoryStore()
leases: LeaseStore = Leases(LEASE_SECONDS)
# Writes a finished run down for the builder's Calls view: (session id, agent, its lines, what the agent ended it with).
write_down: Callable[[str, dict, list[Line], dict | None], None] = lambda *args: None


def keep_in(db: sqlite3.Connection, keep_days: float, history: History | None = None) -> None:
    """Keep conversations, and which run holds each, in this database from now on. ``history``: where they can be looked
    at afterwards, for as long as the chat itself is kept."""
    global store, leases, write_down
    store, leases = SqliteStore(db, keep_days), SqliteLeases(db, LEASE_SECONDS)
    if history is not None:
        write_down = partial(_write_down, history, keep_days)


def _write_down(history: History, keep_days: float, session_id: str, agent: dict, lines: list[Line], ended: dict | None) -> None:
    history.start(session_id, agent_id=agent["id"], agent_name=agent["name"], channel=CHANNEL)
    for line in lines:
        history.add(session_id, *line)
    # Nobody hangs up a chat: until the agent ends it, it stands as left after each turn.
    history.end(session_id, *((AGENT, ended["id"]) if ended else (PERSON, "")))
    if keep_days:
        history.forget(CHANNEL, keep_days)


# ---- what a run asks for ----------------------------------------------------------------------

class SessionBody(BaseModel):
    agent_id: str


@dataclass
class Turn:
    kind: str                                    # "start", "text", "submit" or "event"
    text: str = ""
    values: dict = field(default_factory=dict)   # submit, event: {variable: value}
    answers: dict | None = None                  # submit: the component it answers
    name: str = ""                               # event: what happened ("project_created")
    page: dict | None = None                     # the page the person has open, when the run carries it

    def lines(self) -> list[Line]:
        """What the person did, as lines of the history: none for the start."""
        text = {"text": self.text, "submit": "; ".join(f"{k}: {v}" for k, v in self.values.items()), "event": self.name}
        return [("user", self.kind, text[self.kind], {"values": self.values})] if self.kind in text else []


def _screen(agent: dict, record: dict) -> Screen:
    """What this conversation has shown, kept in its record (components.py decides what is open)."""
    return Screen(record["components"], agent["component_inputs"]["max_chars"])


def _turn(run: RunAgentInput, record: dict, agent: dict) -> Turn:
    """What is new in this run, checked against where the conversation is (HTTP errors otherwise)."""
    props = agui.props(run)
    action = agui.user_action(run)
    event = props.get("duetEvent") if isinstance(props.get("duetEvent"), dict) else None
    typed = agui.user_text(run)
    if action is not None:
        turn = Turn(kind="submit")
    elif event is not None:
        values = event.get("values") if isinstance(event.get("values"), dict) else {}
        turn = Turn(kind="event", name=str(event.get("name") or ""), values=values)
        if not turn.name.strip():
            raise HTTPException(400, "an event needs a name")
    elif typed is not None:
        turn = Turn(kind="text", text=typed)
    else:
        turn = Turn(kind="start")
    turn.page = props.get("duetPage") if isinstance(props.get("duetPage"), dict) else None
    if turn.kind == "start" and record["started"]:
        raise HTTPException(409, "the conversation has already started")
    if turn.kind not in ("start", "event") and not record["started"]:
        raise HTTPException(409, "start the conversation first")
    if turn.kind != "start" and record["snapshot"]["ended"]:
        raise HTTPException(409, "the conversation has ended")
    if turn.kind == "text" and not turn.text:
        raise HTTPException(400, "text is required")
    if turn.kind == "submit":
        try:
            turn.answers, turn.values = a2ui.answer(action, _screen(agent, record))
        except AlreadyAnswered as e:
            raise HTTPException(409, str(e))
        except ComponentError as e:
            raise HTTPException(400, str(e))
    return turn


# ---- helpers --------------------------------------------------------------------------------

def _agent_of(record: dict) -> dict:
    """The agent this conversation runs on: the version it started with (records from before versions were kept
    have none and use the current one)."""
    try:
        return agent_store.load_version(record["agent_id"], record.get("version"))[0]
    except (LookupError, ConfigError) as e:
        logger.warning(f"[FLOWS-CHAT] {record['agent_id']} version {record.get('version')} cannot run: {e}")
        raise HTTPException(410, "This conversation can't go on: its agent has been removed or replaced. "
                                 "Please start a new one.")


def _record(session_id: str) -> dict:
    record = store.get(session_id)
    if record is None:
        raise HTTPException(404, "session not found")
    # What was sent in a turn that was lost (a killed server, a page that went away) is known all the same.
    snapshot = record["snapshot"]
    snapshot["tool_runs"] = merged(snapshot.get("tool_runs"), store.tool_runs(session_id))
    # A chat from before conversations had ids needs one that stays the same when its turn is lost.
    snapshot["conversation_id"] = snapshot.get("conversation_id") or session_id
    return record


def _conversation(agent: dict, record: dict, on_event: Callable[[dict], None] = lambda e: None) -> FlowConversation:
    return agents.restore(agent, record["snapshot"], stream=stream_factory(agent), tool=tool,
                                    on_event=on_event)


def _surface_event(item: dict) -> ActivitySnapshotEvent:
    return ActivitySnapshotEvent(**a2ui.activity(item), replace=True)


# ---- one run as AG-UI events ----------------------------------------------------------------

class RunEvents:
    """Turns the engine's events into AG-UI events, in the order they happened. ``on_event`` is called
    from inside the conversation's own iteration, so events are buffered and flushed between text
    pieces: no second task, no queue."""

    def __init__(self, record: dict, screen: Screen):
        self.record, self.screen, self.pending, self.last_state = record, screen, [], None
        self.did: list[tuple[dict, Line]] = []      # each event worth keeping, and its line in the history
        self.conv: FlowConversation | None = None

    def on_event(self, event: dict) -> None:
        if self.conv is not None and (line := saved_line(event, self.conv.state)):
            self.did.append((event, line))
        self._follow(event.get("path") or [])
        self._follow([event["node"]] if event.get("node") else [])
        if event["type"] == "page_action":
            self.pending.append(CustomEvent(name=PAGE_ACTION, value={k: event[k] for k in ("action", "ref", "name", "path")}))
        if event["type"] in ("components", "components_done"):
            # New ones show under the reply being made now: its index among the agent's messages.
            message = sum(1 for m in self.record["snapshot"]["messages"] if m["role"] == "assistant")
            for item in self.screen.follow(event):
                item.setdefault("message", message)
                self.pending.append(_surface_event(item))

    def _follow(self, nodes: list[str]) -> None:
        """The path the conversation took, each node once per visit, for the side panel."""
        path = self.record["path"]
        for node in nodes:
            if not path or path[-1] != node:
                path.append(node)

    def rewind(self, before: dict) -> list[dict]:
        """The run failed: the record is as ``before`` again. Returns the components to draw again, because this
        run (or the tap that started it) had changed them on the page."""
        changed = [b for b, now in zip(before["components"], self.record["components"]) if b != now]
        self.record["components"][:], self.record["path"][:] = before["components"], before["path"]
        self.pending = []
        self.did = [(event, line) for event, line in self.did if event["type"] in ("tool", *MODEL_TROUBLE)]
        return changed

    def flush(self, conv: FlowConversation) -> list[BaseEvent]:
        """The buffered events, with a STATE_SNAPSHOT first whenever the state changed."""
        state = {"node": conv.state.node, "values": conv.state.values(), "path": list(self.record["path"]),
                 "ended": conv.ended}
        out, self.pending = self.pending, []
        if state != self.last_state:
            self.last_state = state
            out.insert(0, StateSnapshotEvent(snapshot=state))
        return out


async def _events(session_id: str, run_id: str, agent: dict, record: dict, turn: Turn) -> AsyncIterator[BaseEvent]:
    """One run, as AG-UI events. Raises on failure; ``_run`` turns that into RUN_ERROR."""
    events = RunEvents(record, _screen(agent, record))
    conv = events.conv = _conversation(agent, record, events.on_event)
    conv.keep_runs(partial(store.put_tool_run, session_id))
    if turn.page is not None:
        conv.see(turn.page)
    if turn.kind == "start":
        pieces = conv.start()
    elif turn.kind == "text":
        pieces = conv.send(turn.text)
    elif turn.kind == "event":
        pieces = conv.event(turn.name, turn.values, reply=record["started"])
    else:
        yield _surface_event(turn.answers)
        pieces = conv.submit(turn.values)
    message_id = f"{run_id}-reply"
    said, reply = False, ""
    try:
        async with aclosing(pieces):  # the page went away: the model request is closed now, not later
            async for piece in pieces:
                for event in events.flush(conv):
                    yield event
                if not said:
                    said = True
                    yield TextMessageStartEvent(message_id=message_id, role="assistant")
                reply += piece
                yield TextMessageContentEvent(message_id=message_id, delta=piece)
    except ModelFailed:
        before = store.get(session_id)   # nothing of this run has been saved
        conv.rewind(before["snapshot"])
        for item in events.rewind(before):
            yield _surface_event(item)
        if turn.kind == "event":
            # The website reports it once and the person cannot repeat it: settle it without a reply.
            async for _ in conv.event(turn.name, turn.values, reply=False):
                pass
        else:
            if not said:
                yield TextMessageStartEvent(message_id=message_id, role="assistant")
            lost = f" {lost_line(agent)}" if said else lost_line(agent)
            yield TextMessageContentEvent(message_id=message_id, delta=lost)
            said, reply = True, reply + lost
    if said:
        yield TextMessageEndEvent(message_id=message_id)
    for event in events.flush(conv):
        yield event
    if not leases.renew(session_id, run_id):  # renewed, not only checked: it cannot run out before the save
        raise TimeoutError("this run took too long and the session was handed to another run; nothing was saved")
    record["started"] = record["started"] or turn.kind != "event"  # a quiet event does not start it
    record["snapshot"] = conv.snapshot()
    store.put(session_id, record)
    write_down(session_id, agent, [*turn.lines(), *(line for _, line in events.did),
                                   *([("agent", "text", reply, {})] if reply.strip() else [])], conv.ended)


async def _run(session_id: str, run_id: str, agent: dict, record: dict, turn: Turn) -> AsyncIterator[str]:
    encoder = EventEncoder()
    try:
        yield encoder.encode(RunStartedEvent(thread_id=session_id, run_id=run_id, protocol_version=PROTOCOL_VERSION))
        async with aclosing(_events(session_id, run_id, agent, record, turn)) as events:
            async for event in events:
                leases.renew(session_id, run_id)
                yield encoder.encode(event)
        yield encoder.encode(RunFinishedEvent(thread_id=session_id, run_id=run_id))
    except Exception as e:  # the page gets a readable error; the saved conversation is untouched
        logs.raised(f"[FLOWS-CHAT] run in session {session_id}", e, log_details())
        yield encoder.encode(RunErrorEvent(message=f"{type(e).__name__}: {e}", code=type(e).__name__))
    finally:
        leases.release(session_id, run_id)


# ---- routes ---------------------------------------------------------------------------------

@router.get("/agents")
async def list_agents():
    agents = []
    for entry in agent_store.default_store().list():
        try:
            flow = agent_store.load_agent(entry["id"])
        except Exception as e:  # one that no longer validates is skipped, not fatal for the list
            logger.info(f"[FLOWS-CHAT] skipping {entry['id']}: {e}")
            continue
        agents.append({"id": flow["id"], "name": flow["name"], "channels": flow["channels"]})
    return sorted(agents, key=lambda a: a["id"])


@router.post("/sessions")
async def create_session(body: SessionBody):
    try:
        agent, version = agent_store.load_version(body.agent_id)
    except LookupError:
        raise HTTPException(404, "agent not found")
    if CHANNEL not in agent["channels"]:
        raise HTTPException(400, "this agent doesn't chat")
    conv = agents.conversation(agent, CHANNEL, stream=stream_factory(agent), tool=tool)
    session_id = uuid.uuid4().hex
    store.put(session_id, {"agent_id": agent["id"], "version": version, "started": False, "snapshot": conv.snapshot(),
                           "components": [], "path": []})
    return {"session_id": session_id}


@router.post("/run")
async def run(body: RunAgentInput):
    session_id = body.thread_id
    # Taken before the response starts, so a second run arriving meanwhile is refused. Released when
    # the run ends, fails or its page goes away; if its stream is never read, the lease runs out.
    run_id = body.run_id or uuid.uuid4().hex
    if not leases.take(session_id, run_id):
        raise HTTPException(409, "a run is already going in this session")
    try:  # read only once it is ours: another process may have just saved a turn
        record = _record(session_id)
        agent = _agent_of(record)
        turn = _turn(body, record, agent)
    except Exception:
        leases.release(session_id, run_id)
        raise
    return StreamingResponse(_run(session_id, run_id, agent, record, turn), media_type=EventEncoder().get_content_type(),
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/sessions/{session_id}")
async def get_session(session_id: str):
    record = _record(session_id)
    _agent_of(record)   # a page that comes back to a conversation that cannot go on starts a new one
    snap = record["snapshot"]
    return {"agent_id": record["agent_id"], "messages": snap["messages"], "node": snap["node"],
            "values": {k: v["value"] for k, v in snap["vars"].items() if v["value"]}, "path": record["path"],
            "ended": snap["handoff"][-1] if snap["handoff"] else None,
            "components": [{"message": c["message"], **a2ui.activity(c)} for c in record["components"]]}
