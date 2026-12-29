"""The voice shell of flow agents (duet/flows/voice): FlowBrain in a Pipecat pipeline, the page link, the
events, and the shared knowledge lookup.

A scripted model stands in for OpenAI: each reply has its notes bracket in front, the way the real model
writes it, and is streamed a few characters at a time. A reply can stall at a given character, so a test
can cut the caller in mid-reply. No network.
"""

import asyncio
import json

import pytest
from pipecat.frames.frames import (
    EndWorkerFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.tests.utils import SleepFrame, run_test

from duet.config import load_settings
from duet.flows import flow_config
from duet.flows.conversation import FlowConversation
from duet.flows.flow_config import load_flow, resolve
from duet.flows.model import ModelFailed, guarded
from duet.flows.voice import call as flow_call
from duet.flows.voice.brain import FlowAppEventFrame, FlowBrain, FlowEvents, FlowStartFrame, FlowSubmitFrame
from duet.sessions import CallSession

AGENT = "bright_smile_dental_mm"   # voice and chat, buttons on "ask_visit", a "patient_lookup" function node
BOOK = "[go get_name] Happy to help. Could I get your full name?"
NAME = "[set caller_name=Maria Gonzalez] Is that Maria Gonzalez?"   # a spoken name is read back first
CONFIRM = "[confirm caller_name; go lookup_patient] Thanks, Maria."
TO_VISIT = ("book a cleaning", "Maria Gonzalez", "yes")   # the caller's turns to the visit step
VISIT = "Found you. What kind of visit do you need?"


class ScriptedModel:
    """Replies in order, each streamed a few characters at a time. A reply given as (text, stall_at)
    stops after ``stall_at`` characters and waits until it is cancelled. Records what it was asked."""

    def __init__(self, *replies, chunk: int = 6):
        self.replies, self.chunk, self.calls = list(replies), chunk, []

    def __call__(self, system: str, messages: list[dict], model: str):
        self.calls.append({"system": system, "messages": [dict(m) for m in messages]})
        reply = self.replies.pop(0)
        reply, stall_at = reply if isinstance(reply, tuple) else (reply, None)

        async def gen():
            for i in range(0, len(reply), self.chunk):
                if stall_at is not None and i >= stall_at:
                    await asyncio.Event().wait()   # the caller cuts in here
                yield reply[i:i + self.chunk]
        return gen()


async def patient_found(tool: dict, args: dict) -> dict:
    return {"patient": {"found": "yes"}}


async def never_returns(tool: dict, args: dict) -> dict:
    await asyncio.Event().wait()


def brain_for(model: ScriptedModel, tool=patient_found, **kwargs) -> tuple[FlowBrain, list[dict]]:
    """A brain on the dental agent; the second value collects every event the engine delivers."""
    delivered: list[dict] = []

    async def deliver(event):
        delivered.append(event)
    events = FlowEvents(deliver)
    conv = FlowConversation(load_flow(resolve(AGENT)), "voice", stream=model, tool=tool, on_event=events)
    return FlowBrain(conv, events, **kwargs), delivered


def caller(*turns: str) -> LLMContextFrame:
    """The user aggregator's frame after these caller turns (and the agent's replies between them)."""
    messages = []
    for i, text in enumerate(turns):
        if i:
            messages.append({"role": "assistant", "content": "(spoken)"})
        messages.append({"role": "user", "content": text})
    return LLMContextFrame(LLMContext(messages))


def spoken(frames) -> list[str]:
    return [f.text for f in frames if isinstance(f, LLMTextFrame)]


async def run(brain, *frames, end=True):
    return await asyncio.wait_for(run_test(brain, frames_to_send=list(frames), send_end_frame=end), 10)


# ---- FlowBrain ----------------------------------------------------------------------------------

async def test_a_turn_streams_only_the_words_between_response_frames():
    model = ScriptedModel(BOOK)
    brain, _ = brain_for(model)
    down, _ = await run(brain, FlowStartFrame(), caller("I'd like to book a cleaning"))

    replies = []
    for f in down:
        if isinstance(f, LLMFullResponseStartFrame):
            replies.append([])
        elif isinstance(f, LLMTextFrame):
            replies[-1].append(f.text)
    assert len(replies) == 2                                  # the greeting, then the reply
    assert "".join(replies[0]).startswith("Thanks for calling")  # the greet node's voice line: no model call
    assert "".join(replies[1]) == "Happy to help. Could I get your full name?"   # notes never spoken
    assert len(replies[1]) > 1                                # streamed in pieces, not one block
    assert sum(isinstance(f, LLMFullResponseEndFrame) for f in down) == 2
    assert not any(isinstance(f, LLMContextFrame) for f in down)   # the brain is the LLM: it stops here
    assert brain.conv.state.node == "get_name"
    assert len(model.calls) == 1


async def test_notes_and_repeated_context_frames_start_no_turn():
    model = ScriptedModel(BOOK)
    brain, _ = brain_for(model)
    note = LLMContext([{"role": "user", "content": "hi"}, {"role": "user", "content": "[Note: the page opened]"}])
    await run(brain, FlowStartFrame(), caller("hi"), caller("hi"), LLMContextFrame(note))
    assert len(model.calls) == 1   # "hi" answered once; the same context again and a note: nothing


async def test_interruption_cancels_mid_turn_and_the_next_turn_sees_what_was_said():
    model = ScriptedModel((BOOK + " And is this your first visit with us?", len(BOOK) + 2),
                          "[] Sure. Your full name, please?")
    brain, delivered = brain_for(model)
    down, _ = await run(brain, FlowStartFrame(), caller("I'd like to book a cleaning"), SleepFrame(0.3),
                        InterruptionFrame(), caller("I'd like to book a cleaning", "sorry, what?"))

    # The cut-off reply ended cleanly and the next one was spoken whole.
    assert sum(isinstance(f, LLMFullResponseStartFrame) for f in down) == 3
    assert sum(isinstance(f, LLMFullResponseEndFrame) for f in down) == 3
    assert "".join(spoken(down)).endswith("Sure. Your full name, please?")
    assert any(e["type"] == "interrupted" for e in delivered)

    # The engine kept what was said before the cut, with its notes, so the next request reads it back.
    history = model.calls[1]["messages"]
    assert [m["role"] for m in history] == ["assistant", "user", "assistant", "user"]
    assert history[2]["content"].startswith("[go get_name] Happy to help. Could I get your full name?")
    assert "first visit" not in history[2]["content"]
    assert history[3]["content"] == "sorry, what?"
    assert brain.conv.state.node == "get_name"


async def test_cut_off_while_a_function_node_runs_goes_back_to_the_step_before():
    model = ScriptedModel(BOOK, NAME, CONFIRM)
    brain, delivered = brain_for(model, tool=never_returns)
    await run(brain, FlowStartFrame(), caller(*TO_VISIT[:1]), caller(*TO_VISIT[:2]), caller(*TO_VISIT),
              SleepFrame(0.5), InterruptionFrame())
    # The lookup never finished: the call cannot wait inside a function node, so it is back at get_name,
    # with the name the notes recorded.
    assert brain.conv.state.node == "get_name"
    assert brain.conv.state.values()["caller_name"] == "Maria Gonzalez"
    assert brain.conv.messages[-1]["role"] == "assistant"    # the reply, however far it got, is in the history
    assert [e["path"] for e in delivered if e["type"] == "enter"][-1] == ["get_name"]


async def test_reaching_an_end_or_transfer_node_ends_the_pipeline():
    handed = []

    async def on_handoff(record):
        handed.append(record)
    model = ScriptedModel("[go front_desk] Sure, let me put you through to the front desk.")
    brain, delivered = brain_for(model, on_handoff=on_handoff)
    # No EndFrame from the test: the pipeline must end by itself, after the last line.
    down, _ = await run(brain, FlowStartFrame(), caller("I have a billing question"), end=False)
    assert handed and handed[0]["id"] == "front_desk" and handed[0]["action"]["type"] == "transfer"
    assert any(e["type"] == "ended" for e in delivered)
    ends = [i for i, f in enumerate(down) if isinstance(f, EndWorkerFrame)]
    last_text = max(i for i, f in enumerate(down) if isinstance(f, LLMTextFrame))
    assert ends and ends[0] > last_text


async def test_a_turn_after_the_end_is_not_answered():
    model = ScriptedModel("[go front_desk] Sure, let me put you through.")
    brain, _ = brain_for(model, end_on_handoff=False)
    await run(brain, FlowStartFrame(), caller("billing"), caller("billing", "hello?"))
    assert len(model.calls) == 1


async def test_a_submit_from_the_screen_moves_the_flow():
    model = ScriptedModel(BOOK, NAME, CONFIRM, VISIT, "[] Great. Which day suits you?")
    brain, delivered = brain_for(model)
    await brain.open_screen()   # the page opened before the call reached a step with components
    await run(brain, FlowStartFrame(), caller(*TO_VISIT[:1]), caller(*TO_VISIT[:2]), caller(*TO_VISIT),
              FlowSubmitFrame(values={"visit_type": "Cleaning"}))

    shown = [i for e in delivered if e["type"] == "components" for i in e["items"]]
    assert any(i["id"] == "visit" and i["type"] == "buttons" and "cleaning" in i["options"] for i in shown)
    assert brain.conv.state.values()["visit_type"] == "cleaning"   # settled by the submit, not the model
    assert model.calls[-1]["messages"][-1]["content"].startswith("Submitted: ")
    assert brain.conv.messages[-1]["content"] == "Great. Which day suits you?"


class Outage(ScriptedModel):
    """A model that is down: a reply given as an exception breaks off there."""
    def __call__(self, system, messages, model):
        if not isinstance(self.replies[0], tuple) or not isinstance(self.replies[0][1], Exception):
            return super().__call__(system, messages, model)
        words, error = self.replies.pop(0)
        self.calls.append({"system": system, "messages": [dict(m) for m in messages]})

        async def gen():
            if words:
                yield words
            raise error
        return gen()


DOWN = ModelFailed("no reply", spoken=False)


async def test_a_lost_turn_is_apologised_for_and_can_be_repeated():
    # The caller used to hear nothing at all: the failure only reached the log.
    model = Outage(("[go get_name] Happy to help. Could", DOWN), BOOK)
    brain, _ = brain_for(model)
    down, _ = await run(brain, FlowStartFrame(), caller("book a cleaning"), caller("book a cleaning", "book a cleaning"))
    said = "".join(spoken(down))
    assert "Happy to help. Sorry, I lost that. Could you say it again?Happy to help. Could I get your full name?" in said
    assert sum(isinstance(f, LLMFullResponseStartFrame) for f in down) == sum(
        isinstance(f, LLMFullResponseEndFrame) for f in down) == 3
    # The failed turn left nothing behind: the model is asked again with the history it had the first time.
    assert model.calls[1]["messages"] == model.calls[0]["messages"]
    assert brain.conv.state.node == "get_name"


async def test_an_opening_that_fails_is_not_silent_and_the_caller_is_answered():
    model = Outage(("", DOWN), BOOK)
    brain, _ = brain_for(model)
    brain.conv.agent["nodes"][0]["instruction"] = {"type": "prompt", "text": "Greet the caller."}
    down, _ = await run(brain, FlowStartFrame(), caller("book a cleaning"))
    assert "".join(spoken(down)) == "Sorry, I lost that. Could you say it again?Happy to help. Could I get your full name?"


async def test_an_app_event_whose_reply_fails_is_still_recorded():
    """The website reports it once and nobody can repeat it, so it is settled quietly and no one is asked to."""
    model = Outage(BOOK, ("", DOWN))
    brain, _ = brain_for(model)
    down, _ = await run(brain, FlowStartFrame(), caller("book"), FlowAppEventFrame(event="signed_in", values={}))
    assert "Sorry" not in "".join(spoken(down))
    assert brain.conv.messages[-1] == {"role": "user", "content": "App event: signed_in"}


async def test_cutting_in_closes_the_model_request_and_is_not_a_failure(monkeypatch):
    from duet.flows import model as model_module
    closed, failures = [], []

    def open_(name):
        async def gen():
            try:
                yield BOOK
                await asyncio.Event().wait()
            finally:
                closed.append(name)
        return gen()
    monkeypatch.setattr(model_module, "PATIENCE_S", 5)
    brain, _ = brain_for(lambda system, messages, m: guarded(open_, ["main", "backup"], on_event=failures.append))
    down, _ = await run(brain, FlowStartFrame(), caller("book"), SleepFrame(0.2), InterruptionFrame(), SleepFrame(0.1))
    assert closed == ["main"] and failures == []
    assert "Sorry" not in "".join(spoken(down))


async def test_a_failed_model_request_keeps_the_conversation_usable():
    class Broken(ScriptedModel):
        def __call__(self, system, messages, model):
            if not self.calls:
                self.calls.append({"messages": messages})
                raise RuntimeError("model down")
            return super().__call__(system, messages, model)
    model = Broken(BOOK)
    brain, _ = brain_for(model)
    down, _ = await run(brain, FlowStartFrame(), caller("book"), caller("book", "book a cleaning"))
    assert "".join(spoken(down)).endswith("Happy to help. Could I get your full name?")
    assert brain.conv.state.node == "get_name"


# ---- the page and Duet's plumbing -------------------------------------------------------------

class FakeRTVI:
    async def interrupt_bot(self):
        self.interrupted = True


class FakeWorker:
    def __init__(self):
        self.rtvi, self.queued = FakeRTVI(), []

    async def flush_pipeline(self):
        return True

    async def queue_frames(self, frames):
        self.queued.extend(frames)


class FakeSocket:
    def __init__(self):
        self.sent = []

    async def send_json(self, data):
        self.sent.append(data)


def session_for(brain: FlowBrain) -> CallSession:
    session = CallSession(call_id="c1", settings=load_settings(), context=LLMContext())
    session.worker = FakeWorker()
    session.flow = flow_call.FlowPage("Dental", brain)
    return session


async def test_the_page_opening_shows_the_current_step_and_a_tap_becomes_a_submit():
    model = ScriptedModel(BOOK, NAME, CONFIRM, VISIT)
    brain, delivered = brain_for(model)
    await run(brain, FlowStartFrame(), caller(*TO_VISIT[:1]), caller(*TO_VISIT[:2]), caller(*TO_VISIT))
    assert brain.conv.state.node == "ask_visit"
    session = session_for(brain)
    brain.events.deliver = flow_call.deliver_to(session)
    page = FakeSocket()
    await session.hub.attach(page)
    lines = []
    session.record = lambda *a: lines.append(a)

    await session.page_attached()
    surfaces = [e for e in page.sent if e["type"] == "surfaces"]
    assert surfaces and any(a["message_id"].endswith("ask_visit.visit") for a in surfaces[0]["items"])
    assert brain.conv.state.screen_open

    # A tap is an A2UI action; only one that answers a component this call showed is accepted. A refused
    # one comes back drawn as it is, so the page lets go of it, with the reason.
    drawn, values, why = session.flow.accept({"name": "submit", "surfaceId": "ask_visit.visit", "context": {"phone": "1"}})
    assert values is None and "does not ask for phone" in why and "answered" not in drawn["content"]
    drawn, values, why = session.flow.accept({"name": "submit", "surfaceId": "ask_visit.visit",
                                              "context": {"visit_type": "root canal"}})
    assert values is None and "pick one of the choices" in why
    drawn, values, why = session.flow.accept({"name": "submit", "surfaceId": "ask_visit.visit",
                                              "context": {"visit_type": "Cleaning"}})
    assert values == {"visit_type": "cleaning"} and drawn["content"]["answered"] == values and not why
    _, values_again, why = session.flow.accept({"name": "submit", "surfaceId": "ask_visit.visit",
                                                "context": {"visit_type": "Cleaning"}})   # a second tap
    assert values_again is None and why
    assert session.flow.accept({"name": "submit", "surfaceId": "nowhere.x", "context": {}})[0] is None
    await session.page_submit(values)
    assert session.worker.rtvi.interrupted                       # the agent stops talking first
    [frame] = session.worker.queued
    assert isinstance(frame, FlowSubmitFrame) and frame.values == {"visit_type": "cleaning"}
    assert lines[-1][:3] == ("user", "submit", "visit_type: cleaning")

    session.hub.detach(page)
    await session.page_detached()
    assert not brain.conv.state.screen_open


async def test_a_single_prompt_call_ignores_submits():
    session = CallSession(call_id="c1", settings=load_settings(), context=LLMContext())
    session.worker = FakeWorker()
    await session.page_submit({"x": "y"})
    assert session.worker.queued == []


async def test_engine_events_reach_the_page_the_history_and_the_live_log():
    session = CallSession(call_id="c1", settings=load_settings(), context=LLMContext())
    page, lines, live = FakeSocket(), [], []
    await session.hub.attach(page)
    session.record = lambda *a: lines.append(a)
    session.listeners.append(live.append)
    deliver = flow_call.deliver_to(session)

    item = {"id": "visit", "type": "buttons", "node": "ask_visit", "options": ["cleaning"], "title": "Visit",
            "text": "", "url": "", "fields": [{"id": "visit_type", "label": "kind of visit", "type": "enum",
                                               "options": ["cleaning"]}]}
    await deliver({"type": "components", "node": "ask_visit", "items": [item]})
    await deliver({"type": "tool", "node": "lookup_patient", "tool": "patient_lookup",
                   "args": {"name": "Maria"}, "result": {"found": "yes"}, "values": {}})
    await deliver({"type": "kb_lookup", "node": "faq", "outcome": "used", "query": "parking", "gate": 0.9,
                   "ms": {"gate": 3.0, "search": 40.0, "total": 45.2},
                   "hits": [{"chunk": "c1", "similarity": 0.8, "text": "Free parking"}]})
    await deliver({"type": "ended", "node": "front_desk", "id": "front_desk",
                   "action": {"type": "transfer", "to": "+15550100"}, "values": {}})

    assert page.sent[-1]["type"] == "surfaces"
    assert page.sent[-1]["items"][0]["activity_type"] == "a2ui-surface"
    assert lines[0][:3] == ("tool", "patient_lookup", 'patient_lookup({"name": "Maria"})')
    assert lines[1][:3] == ("agent", "handoff", "transfer to +15550100 at front_desk")
    retrieval = next(e for e in live if e["type"] == "retrieval")
    assert retrieval["queries"] == ["parking"] and retrieval["total_ms"] == 45
    assert retrieval["hits"][0]["text"] == "Free parking"
    assert [e["event"] for e in live if e["type"] == "flow"] == ["components", "tool", "kb_lookup", "ended"]


def test_a_call_picks_a_flow_agent_by_id(flow_agents_in_memory):
    assert flow_call.load_voice_flow(AGENT)["id"] == AGENT
    for bad in ("nope", "../etc"):
        with pytest.raises(LookupError):
            flow_call.load_voice_flow(bad)
    chat_only = json.loads(flow_config.agent_path(AGENT).read_text())
    chat_only.update(id="chat_only", channels=["chat"], screen=False)
    flow_agents_in_memory.save("chat_only", chat_only, "test")
    with pytest.raises(ValueError, match="voice"):
        flow_call.load_voice_flow("chat_only")


def test_flow_agent_env_and_tool_mode(monkeypatch, flow_agents_in_memory):
    monkeypatch.delenv("DUET_FLOW_AGENT", raising=False)
    first_voice = next(a["id"] for a in flow_agents_in_memory.list() if "voice" in a["channels"])
    assert flow_call.default_flow_id() == first_voice   # unset: the first flow agent that takes calls
    monkeypatch.setenv("DUET_FLOW_AGENT", AGENT)
    assert flow_call.default_flow_id() == AGENT
    monkeypatch.setenv("DUET_FLOW_TOOLS", "live")
    assert flow_call.call_tool_for_flows() is flow_call.call_tool
    monkeypatch.setenv("DUET_FLOW_TOOLS", "nonsense")
    with pytest.raises(ValueError):
        flow_call.call_tool_for_flows()


def test_server_refuses_unknown_flow_agents():
    from fastapi import HTTPException

    from duet.server import _chosen_flow, _flow
    with pytest.raises(HTTPException) as e:
        _flow("nope")
    assert e.value.status_code == 404
    with pytest.raises(HTTPException) as e:
        _chosen_flow(None, "nope")                      # ?agent= names a flow agent too
    assert e.value.status_code == 404
    assert _chosen_flow(None, AGENT)["id"] == AGENT


def test_no_default_flow_agent_when_none_takes_calls(monkeypatch):
    from fastapi import HTTPException
    from duet.flows import store
    from duet.server import _chosen_flow
    monkeypatch.delenv("DUET_FLOW_AGENT", raising=False)
    store.use_store(store.open_store(":memory:", seed_from=None, mirror_dir=None))
    assert flow_call.default_flow_id() == ""
    with pytest.raises(HTTPException) as e:
        _chosen_flow(None, None)
    assert e.value.status_code == 404


# ---- knowledge --------------------------------------------------------------------------------

def test_flow_calls_search_through_the_servers_planner_and_retrievers():
    from types import SimpleNamespace
    planner, retriever = object(), object()
    settings = SimpleNamespace(quarry_url="http://quarry.test", kb_top_k=5, kb_prefetch_budget_ms=400)
    rt = SimpleNamespace(settings=settings, planner=planner, retriever_for=lambda kb: retriever)
    knowledge = flow_call.server_knowledge(rt)
    assert knowledge.planner is planner and knowledge.searcher.retriever_for("kb") is retriever
    assert (knowledge.k, knowledge.budget_ms) == (5, 400)
    assert flow_call.server_knowledge(SimpleNamespace(settings=SimpleNamespace(quarry_url=""))) is None


# ---- card numbers never reach a tool -----------------------------------------------------------

async def test_a_card_number_never_reaches_a_tool():
    # A caller read out a card number and the model passed it to tools as a "serial number". The engine
    # refuses the call as a failure (the flow takes its else edge), and the tool call is recorded without it.
    called, events = [], []

    async def spy(tool, args):
        called.append(args)
        return {"patient": {"found": "yes"}}

    card = "4111 1111 1111 1111"
    model = ScriptedModel(BOOK, f"[set caller_name={card}] Is that right?", "[confirm caller_name; go lookup_patient] Thanks.",
                          "Let's get you set up as a new patient.", "Let's get you set up as a new patient.")
    conv = FlowConversation(load_flow(resolve(AGENT)), "voice", stream=model, tool=spy, on_event=events.append)
    for turn in (conv.start(), conv.send("book a cleaning"), conv.send(card), conv.send("yes")):
        async for _ in turn:
            pass
    assert called == []
    tool = next(e for e in events if e["type"] == "tool")
    assert tool["result"]["error"].startswith("refused")
    assert tool["args"] == {"caller_name": "(card number refused)"}   # what the history records


def test_card_numbers_are_told_from_other_numbers():
    from duet.flows.tools import card_number_in, without_card_numbers
    assert card_number_in({"serial": "4111-1111-1111-1111"})
    assert not card_number_in({"serial": "15302248", "phone": "4111111111111112"})   # too short; fails Luhn
    assert without_card_numbers({"serial": "4111 1111 1111 1111", "amount": 42.5}) == {
        "serial": "(card number refused)", "amount": 42.5}


# ---- photos from the page ----------------------------------------------------------------------

PHOTO = "data:image/jpeg;base64,AAAA"


async def test_a_photo_from_the_page_reaches_the_model_with_the_turn():
    model = ScriptedModel(BOOK, "[] I can see it.")
    brain, _ = brain_for(model)
    photo_turn = {"role": "user", "content": [{"type": "text", "text": "[On the page] [Photo from the user]"},
                                              {"type": "image_url", "image_url": {"url": PHOTO}}]}
    with_photo = LLMContext([{"role": "user", "content": "I'd like to book a cleaning"},
                             {"role": "assistant", "content": "(spoken)"}, photo_turn])
    await run(brain, FlowStartFrame(), caller("I'd like to book a cleaning"), LLMContextFrame(with_photo))
    last = model.calls[-1]["messages"][-1]
    assert last["content"] == "[On the page] [Photo from the user]" and last["images"] == [PHOTO]


def test_only_the_latest_photos_stay_attached():
    from duet.flows.graph import CallState
    from duet.flows.graph_turn import CallRun, _responses_message
    from duet.flows.history import OLD_PHOTO, history
    flow = load_flow(resolve(AGENT))
    flow["photos_kept"] = 2
    run_ = CallRun(CallState(flow, channel="voice"))
    messages = [{"role": "user", "content": f"photo {i}", "images": [f"{PHOTO}{i}"]} for i in range(3)]
    sent = history(messages, run_)
    assert [m.get("images") for m in sent] == [None, [f"{PHOTO}1"], [f"{PHOTO}2"]]
    assert sent[0]["content"] == f"photo 0 {OLD_PHOTO}"
    assert _responses_message(sent[2])["content"] == [{"type": "input_text", "text": "photo 2"},
                                                      {"type": "input_image", "image_url": f"{PHOTO}2"}]
    assert _responses_message({"role": "user", "content": "hi"}) == {"role": "user", "content": "hi"}


def test_photos_kept_must_be_a_whole_number():
    raw = json.loads(flow_config.agent_path(AGENT).read_text())
    raw["photos_kept"] = -1
    with pytest.raises(Exception, match="photos_kept"):
        load_flow(raw)
