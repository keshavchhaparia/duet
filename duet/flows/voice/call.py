"""A voice call with a flow agent on Duet's runtime: Duet's speech, turn-taking, page and history, with
``FlowBrain`` where a voice agent would have its LLM service (duet/runtime.py holds what calls share).

    browser mic -> transport.input -> Flux STT -> UserTranscriptTap -> user aggregator
      -> FlowBrain (the flow engine: notes, nodes, tools, knowledge) -> ShowSplitter
      -> Cartesia TTS (the flow's voice) -> transport.output -> assistant aggregator (the transcript)

The engine's events go where Duet already shows things: components to the companion page, tool calls and
handoffs to the conversation history, lookups and every raw event to the live listeners (the demo log).

Env, read when a call starts (default in brackets):
    DUET_FLOW_AGENT           flow agent id (a file in FF_AGENTS_DIR) a call uses when its request names no
                              agent; empty: the first flow agent that takes calls [""]
    DUET_FLOW_TOOLS           "mock": a tool with a mock answers from it (the POC agents' tools have no real
                              endpoints), others are called; "live": every tool calls its url [mock]
    DUET_FLOW_END_ON_HANDOFF  "1": an end or transfer node ends the call after its last line [1]
"""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable
from functools import partial

from loguru import logger

from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport

from duet import runtime as duet_runtime
from duet.flows import a2ui, agents
from duet.flows.components import ComponentError, Screen
from duet.flows import store as agent_store
from duet.flows.graph_turn import Stream, ToolCall
from duet.flows.mocks import mock_tool
from duet.flows.tools import call_tool
from duet.flows.voice.brain import FlowAppEventFrame, FlowBrain, FlowEvents, FlowStartFrame, FlowSubmitFrame
from duet.flows.voice.watch import watch
from duet.flows.watched import engine_line, tool_line
from duet.flows.kb_search import DuetSearcher, Knowledge
from duet.pairing import join_link
from duet.processors import ShowSplitter, TurnLatencyLogger, UserTranscriptTap
from duet.sessions import CallSession, SpeakingTracker

CHANNEL = "voice"
TOOLS = {"mock": mock_tool, "live": call_tool}


def default_flow_id() -> str:
    """DUET_FLOW_AGENT, else the first flow agent that takes calls; "" when there is none."""
    if chosen := os.getenv("DUET_FLOW_AGENT", "").strip():
        return chosen
    return next((a["id"] for a in agent_store.default_store().list() if CHANNEL in a["channels"]), "")


def load_voice_flow(flow_id: str) -> dict:
    """An agent of either kind that takes calls. Raises LookupError for an unknown or malformed id, ValueError for an
    agent without voice or a file that does not validate (flow_config.ConfigError)."""
    try:
        flow = agent_store.load_agent(flow_id)  # what the builder last saved
    except LookupError:
        raise LookupError(f"no flow agent {flow_id!r}")
    if CHANNEL not in flow["channels"]:
        raise ValueError(f"flow agent {flow_id!r} doesn't take voice calls")
    return flow


def call_tool_for_flows() -> ToolCall:
    mode = os.getenv("DUET_FLOW_TOOLS", "mock")
    if mode not in TOOLS:
        raise ValueError(f"DUET_FLOW_TOOLS must be one of {', '.join(TOOLS)}")
    return TOOLS[mode]


# ---- the engine's events, where Duet shows them ----------------------------------------------

async def _components(session: CallSession, event: dict) -> None:
    """New components, or ones now answered, closed or open again, go to the page as A2UI surfaces, the same as in the
    flow chat (a2ui.py). The page's ``Screen`` decides which are still open."""
    changed = session.flow.screen.follow(event) if session.flow is not None else event.get("items")
    if changed:
        await session.hub.send({"type": "surfaces", "items": [a2ui.activity(item) for item in changed]})


async def _tool(session: CallSession, event: dict) -> None:
    session.record(*tool_line(event))


async def _lookup(session: CallSession, event: dict) -> None:
    """The lookup in the shape of Duet's own (prefetch.lookup_event), so the demo log shows it the same way."""
    ms = event.get("ms") or {}
    session.emit({"type": "retrieval", "outcome": event["outcome"], "gate": event.get("gate"),
                  "queries": [event["query"]] if event.get("query") else [], "heard": "", "rewrite": "",
                  "timings_ms": {k: v for k, v in ms.items() if k != "total"}, "total_ms": round(ms.get("total", 0)),
                  "hits": [{"source": h.get("chunk"), "heading": "", "text": h.get("text", ""), "figures": [],
                            "similarity": h.get("similarity")} for h in event.get("hits", [])]})


async def _ended(session: CallSession, event: dict) -> None:
    action = event["action"]
    where = f" to {action['to']}" if action.get("to") else ""
    session.record("agent", "handoff", f"{action['type']}{where} at {event['id']}",
                   {"action": action, "values": event["values"]})


async def _page_action(session: CallSession, event: dict) -> None:
    """A ring around an element of the website the call is embedded in (page.py), sent to the embed."""
    await session.hub.send({"type": "page_action", **{k: event[k] for k in ("action", "ref", "name", "path")}})


EVENT_HANDLERS: dict[str, Callable[[CallSession, dict], Awaitable[None]]] = {
    "components": _components, "components_done": _components, "rewound": _components,
    "tool": _tool, "kb_lookup": _lookup, "ended": _ended, "page_action": _page_action}


def deliver_to(session: CallSession) -> Callable[[dict], Awaitable[None]]:
    """Every engine event goes to the live listeners as ``flow``; some also go to the page or the history."""
    async def deliver(event: dict) -> None:
        session.emit({**event, "type": "flow", "event": event["type"]})
        handler = EVENT_HANDLERS.get(event["type"])
        if handler is not None:
            await handler(session, event)
    return deliver


class FlowPage:
    """The session's link to the flow (``sessions.PageFlow``): the page opening, closing, and its submits."""

    def __init__(self, name: str, brain: FlowBrain):
        self.name, self.brain = name, brain
        # Components sent to the page; an action may only answer one still open there.
        self.screen = Screen(max_chars=brain.conv.state.flow["component_inputs"]["max_chars"])

    def accept(self, action) -> tuple[dict, dict | None, str]:
        """A user action from the page -> (its surface to draw again, {variable: value} or None, why not).
        Accepted: drawn answered, with the values to settle. Refused: drawn as it is now, so the page lets go
        of it, with the reason. The page is not trusted to say what it may set (a2ui.answer)."""
        try:
            item, values = a2ui.answer(action, self.screen)
        except ComponentError as e:
            sid = action.get("surfaceId") if isinstance(action, dict) else None
            item = next((c for c in reversed(self.screen.items) if a2ui.surface_id(c) == sid), None)
            return (a2ui.activity(item) if item else None), None, str(e)
        return a2ui.activity(item), values, ""

    async def page_opened(self) -> None:
        await self.brain.open_screen()

    def page_closed(self) -> None:
        self.brain.close_screen()

    def submit_frames(self, values: dict) -> list:
        return [FlowSubmitFrame(values=values)]

    def see(self, page) -> None:
        """The website page the caller has open (an embedded agent): the next reply sees it."""
        self.brain.conv.see(page)

    def event_frames(self, name: str, values: dict) -> list:
        return [FlowAppEventFrame(event=name, values=values)]

    def ending(self) -> tuple[str, str]:
        return self.brain.ending()


# ---- the call ------------------------------------------------------------------------------------

def server_knowledge(rt: duet_runtime.Runtime) -> Knowledge | None:
    """What the server already holds for search: its planner (loaded once at boot) and its retrievers (one
    Quarry client per knowledge base), so a flow call loads and connects nothing of its own."""
    if not rt.settings.quarry_url:
        return None
    return Knowledge(DuetSearcher(rt.retriever_for), rt.planner, rt.settings.kb_top_k,
                     rt.settings.kb_prefetch_budget_ms)


def flow_brain(flow: dict, session: CallSession, rt: duet_runtime.Runtime, stream: Stream | None = None) -> FlowBrain:
    """The flow engine for one call, with the server's shared knowledge models and Quarry client.
    ``stream``: the model (tests and experiments); None is the engine's own (the OpenAI Responses API)."""
    events = FlowEvents(deliver_to(session))
    conv = agents.conversation(flow, CHANNEL, stream=stream, tool=call_tool_for_flows(), on_event=events,
                              knowledge=server_knowledge(rt))
    end = os.getenv("DUET_FLOW_END_ON_HANDOFF", "1") == "1"
    brain = FlowBrain(conv, events, end_on_handoff=end)
    session.flow = FlowPage(flow["name"], brain)
    return brain


def flow_voice_worker(transport, flow: dict, rt: duet_runtime.Runtime,
                      stream: Stream | None = None, test: bool = False) -> tuple[PipelineWorker, CallSession]:
    """``test``: the call is made to try the agent, not by a customer."""
    settings = rt.settings
    session = rt.registry.create(LLMContext(), agent_id=flow["id"], channel=CHANNEL)
    rt.history.start(session.call_id, agent_id=flow["id"], agent_name=flow["name"], channel=CHANNEL, test=test)
    write = partial(rt.history.add, session.call_id)
    session.record = duet_runtime.recorder(session, write)
    brain = flow_brain(flow, session, rt, stream)

    async def write_down(told: dict) -> None:
        if told["event"] != "tool":     # recorded with the rest of the conversation (_tool)
            write(*engine_line(told))
    watch(brain, write_down)
    user_agg, assistant_agg = duet_runtime.aggregators(settings, session.context, session, flow["silence"]["check_in_after_s"])
    duet_runtime.record_turns(session, user_agg, assistant_agg)
    brain.follow(assistant_agg)
    pipeline = Pipeline([
        transport.input(), duet_runtime.stt_service(settings), UserTranscriptTap(session, on_partial=session.emit),
        user_agg, brain, ShowSplitter(session), duet_runtime.tts_service(settings, flow["voice"]["voice_id"]),
        transport.output(), assistant_agg,
    ])
    worker = PipelineWorker(pipeline, params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
                            observers=[TurnLatencyLogger(on_turn=session.emit), SpeakingTracker(session)])
    session.worker = worker
    brain.listen_for_silence(user_agg, worker.queue_frames)
    return worker, session


def page_code(session: CallSession, rt: duet_runtime.Runtime) -> dict:
    """A pairing code for the call's page, also told to live listeners (the demo's phone joins with it)."""
    code = rt.registry.codes.issue(session.call_id)
    link = join_link(rt.settings.join_url, code)
    session.emit({"type": "pairing_code", "code": code, "link": link})
    return {"type": "pairing_code", "code": code, "join_url": rt.settings.join_url, "link": link}


async def offer_page(session: CallSession, rt: duet_runtime.Runtime) -> None:
    """A flow agent with a screen gets its page link on the call page as the call starts: the flow has no
    tool to open the page, and a link to tap needs no reading out."""
    await session.worker.rtvi.send_server_message(page_code(session, rt))


async def run_flow_call(connection: SmallWebRTCConnection, flow: dict, rt: duet_runtime.Runtime,
                        watched: bool = False) -> None:
    """``watched``: the browser that made the call is also told what the engine does (watch.py)."""
    transport = SmallWebRTCTransport(webrtc_connection=connection,
                                     params=TransportParams(audio_in_enabled=True, audio_out_enabled=True))
    worker, session = flow_voice_worker(transport, flow, rt, test=watched)
    if watched:
        watch(session.flow.brain, worker.rtvi.send_server_message)

    @worker.rtvi.event_handler("on_client_ready")
    async def _on_client_ready(rtvi):
        await rtvi.send_server_message({"type": "call", "call_id": session.call_id, "agent": flow["name"]})
        if flow["screen"]:
            await offer_page(session, rt)
        await worker.queue_frames([FlowStartFrame()])

    @transport.event_handler("on_client_disconnected")
    async def _on_disconnected(_transport, _client):
        await worker.cancel()

    logger.info(f"[FLOW] {session.call_id} started ({agents.kind_of(flow)}={flow['id']}, start={flow['start_node_id']}, "
                f"lookup={flow['knowledge_lookup']}, screen={flow['screen']})")
    await duet_runtime.run_worker(worker, session, rt)
