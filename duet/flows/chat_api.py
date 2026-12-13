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
``SessionStore``; each run restores it, so the store can later be SQLite or Postgres without touching
the routes. A run's snapshot is saved only when it finishes, so a failed or abandoned run leaves the
conversation as it was. One run at a time per session (409 otherwise), held by a lease that every
event of the run renews: a run whose page went away before its stream was ever read unlocks the
session after FLOWS_RUN_LEASE_SECONDS, and a run that lost its lease saves nothing.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import AsyncIterator, Callable, Protocol

from ag_ui.core import (PROTOCOL_VERSION, ActivitySnapshotEvent, BaseEvent, CustomEvent, RunAgentInput, RunErrorEvent,
                        RunFinishedEvent, RunStartedEvent, StateSnapshotEvent, TextMessageContentEvent,
                        TextMessageEndEvent, TextMessageStartEvent)
from ag_ui.encoder import EventEncoder
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from loguru import logger
from pydantic import BaseModel

from . import a2ui, agui
from .components import AlreadyAnswered, ComponentError, Screen
from .conversation import FlowConversation
from . import store as agent_store
from .graph_turn import Stream, ToolCall
from .mocks import mock_tool

CHANNEL = "chat"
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

class SessionStore(Protocol):
    def get(self, session_id: str) -> dict | None: ...
    def put(self, session_id: str, record: dict) -> None: ...


class MemoryStore:
    """Records kept as JSON text: every read is a fresh copy (a restored conversation mutates the
    lists it is given), and anything that would not survive a database fails here first."""

    def __init__(self):
        self._records: dict[str, str] = {}

    def get(self, session_id: str) -> dict | None:
        text = self._records.get(session_id)
        return json.loads(text) if text is not None else None

    def put(self, session_id: str, record: dict) -> None:
        self._records[session_id] = json.dumps(record)


store: SessionStore = MemoryStore()


# ---- one run at a time per session --------------------------------------------------------

class Leases:
    """Which run holds each session, until when. In-process: the server runs one worker; several
    workers would keep these next to the records, in the store."""

    def __init__(self, seconds: float, clock: Callable[[], float] = time.monotonic):
        self.seconds, self.clock = seconds, clock
        self._held: dict[str, tuple[str, float]] = {}

    def take(self, session_id: str, run_id: str) -> bool:
        held = self._held.get(session_id)
        if held and held[1] > self.clock():
            return False
        self._held[session_id] = (run_id, self.clock() + self.seconds)
        return True

    def renew(self, session_id: str, run_id: str) -> bool:
        """Extends the lease while the run still holds it; False once another run has taken it."""
        if not self.holds(session_id, run_id):
            return False
        self._held[session_id] = (run_id, self.clock() + self.seconds)
        return True

    def holds(self, session_id: str, run_id: str) -> bool:
        held = self._held.get(session_id)
        return bool(held and held[0] == run_id)

    def release(self, session_id: str, run_id: str) -> None:
        if self.holds(session_id, run_id):
            del self._held[session_id]


leases = Leases(LEASE_SECONDS)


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

def _load_agent(agent_id: str) -> dict:
    """The agent's current version in the builder's store (store.py), so what the builder saves is what runs."""
    try:
        return agent_store.load_agent(agent_id)
    except LookupError:
        raise HTTPException(404, "agent not found")


def _record(session_id: str) -> dict:
    record = store.get(session_id)
    if record is None:
        raise HTTPException(404, "session not found")
    return record


def _conversation(agent: dict, record: dict, on_event: Callable[[dict], None] = lambda e: None) -> FlowConversation:
    return FlowConversation.restore(agent, record["snapshot"], stream=stream_factory(agent), tool=tool,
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

    def on_event(self, event: dict) -> None:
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
    conv = _conversation(agent, record, events.on_event)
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
    message_id = None
    async for piece in pieces:
        for event in events.flush(conv):
            yield event
        if message_id is None:
            message_id = f"{run_id}-reply"
            yield TextMessageStartEvent(message_id=message_id, role="assistant")
        yield TextMessageContentEvent(message_id=message_id, delta=piece)
    if message_id is not None:
        yield TextMessageEndEvent(message_id=message_id)
    for event in events.flush(conv):
        yield event
    if not leases.holds(session_id, run_id):
        raise TimeoutError("this run took too long and the session was handed to another run; nothing was saved")
    record["started"] = record["started"] or turn.kind != "event"  # a quiet event does not start it
    record["snapshot"] = conv.snapshot()
    store.put(session_id, record)


async def _run(session_id: str, run_id: str, agent: dict, record: dict, turn: Turn) -> AsyncIterator[str]:
    encoder = EventEncoder()
    try:
        yield encoder.encode(RunStartedEvent(thread_id=session_id, run_id=run_id, protocol_version=PROTOCOL_VERSION))
        async for event in _events(session_id, run_id, agent, record, turn):
            leases.renew(session_id, run_id)
            yield encoder.encode(event)
        yield encoder.encode(RunFinishedEvent(thread_id=session_id, run_id=run_id))
    except Exception as e:  # the page gets a readable error; the saved conversation is untouched
        logger.exception(f"[FLOWS-CHAT] run failed in session {session_id}")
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
    agent = _load_agent(body.agent_id)
    if CHANNEL not in agent["channels"]:
        raise HTTPException(400, "this agent doesn't chat")
    conv = FlowConversation(agent, CHANNEL, stream=stream_factory(agent), tool=tool)
    session_id = uuid.uuid4().hex
    store.put(session_id, {"agent_id": agent["id"], "started": False, "snapshot": conv.snapshot(),
                           "components": [], "path": []})
    return {"session_id": session_id}


@router.post("/run")
async def run(body: RunAgentInput):
    session_id = body.thread_id
    record = _record(session_id)
    agent = _load_agent(record["agent_id"])
    turn = _turn(body, record, agent)
    # Taken before the response starts, so a second run arriving meanwhile is refused. Released when
    # the run ends, fails or its page goes away; if its stream is never read, the lease runs out.
    run_id = body.run_id or uuid.uuid4().hex
    if not leases.take(session_id, run_id):
        raise HTTPException(409, "a run is already going in this session")
    return StreamingResponse(_run(session_id, run_id, agent, record, turn), media_type=EventEncoder().get_content_type(),
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/sessions/{session_id}")
async def get_session(session_id: str):
    record = _record(session_id)
    snap = record["snapshot"]
    return {"agent_id": record["agent_id"], "messages": snap["messages"], "node": snap["node"],
            "values": {k: v["value"] for k, v in snap["vars"].items() if v["value"]}, "path": record["path"],
            "ended": snap["handoff"][-1] if snap["handoff"] else None,
            "components": [{"message": c["message"], **a2ui.activity(c)} for c in record["components"]]}
