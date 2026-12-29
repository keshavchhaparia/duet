"""The flow agents' web chat over AG-UI (duet/flows/chat_api.py): sessions, runs as AG-UI event
streams, components as A2UI surfaces, user actions back to values, leases, restore.

A scripted model stands in for OpenAI: each reply is a string with its notes bracket in front, the way
the real model writes it, streamed in small pieces. No network.
"""

import asyncio
import json
import uuid

import httpx
import pytest
from ag_ui.core import EventType, RunAgentInput
from fastapi import FastAPI

from duet.flows import a2ui, chat_api
from duet.flows.conversation import FlowConversation
from duet.flows.flow_config import load_flow, resolve
from duet.flows.model import LOST_LINE, ModelFailed, guarded

AGENT = "bright_smile_dental_mm"   # voice and chat, with buttons on its "ask_visit" step
VOICE_ONLY = "bright_smile_dental"


class ScriptedModel:
    """Replies in order, each streamed a few characters at a time. Records what it was asked."""

    def __init__(self, *replies: str, chunk: int = 7):
        self.replies, self.chunk, self.calls = list(replies), chunk, []
        self.gate: asyncio.Event | None = None  # set by a test to hold a reply mid-stream

    def add(self, *replies: str) -> None:
        self.replies.extend(replies)

    def __call__(self, system: str, messages: list[dict], model: str):
        self.calls.append({"system": system, "messages": messages})
        reply = self.replies.pop(0)

        async def gen():
            for i in range(0, len(reply), self.chunk):
                if self.gate is not None:
                    await self.gate.wait()
                yield reply[i:i + self.chunk]
        return gen()


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


async def found_patient(tool: dict, args: dict) -> dict:
    return {"patient": {"found": "yes"}}


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def model(monkeypatch, clock):
    scripted = ScriptedModel()
    monkeypatch.setattr(chat_api, "stream_factory", lambda agent: scripted)
    monkeypatch.setattr(chat_api, "tool", found_patient)
    monkeypatch.setattr(chat_api, "store", chat_api.MemoryStore())
    monkeypatch.setattr(chat_api, "leases", chat_api.Leases(30, clock))
    return scripted


@pytest.fixture
async def client():
    app = FastAPI()
    app.include_router(chat_api.router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        yield c


# ---- an AG-UI client in a few lines ---------------------------------------------------------------

def run_input(session_id: str, text: str | None = None, action: dict | None = None, run_id: str | None = None) -> dict:
    """A RunAgentInput the way the page sends it: only what is new."""
    return {"threadId": session_id, "runId": run_id or uuid.uuid4().hex, "state": {}, "tools": [], "context": [],
            "messages": [{"id": uuid.uuid4().hex, "role": "user", "content": text}] if text is not None else [],
            "forwardedProps": {"a2uiAction": {"userAction": action}} if action else {}}


def parse_sse(body: str) -> list[dict]:
    """AG-UI frames: "data: {json}" blocks, each naming its own type."""
    events = []
    for block in body.strip().split("\n\n"):
        data = "".join(line[len("data: "):] for line in block.split("\n") if line.startswith("data: "))
        events.append(json.loads(data))
    return events


async def run(client, session_id: str, **kwargs) -> list[dict]:
    r = await client.post("/api/flows/run", json=run_input(session_id, **kwargs))
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/event-stream")
    return parse_sse(r.text)


def types(events) -> list[str]:
    return [e["type"] for e in events]


def text_of(events) -> str:
    return "".join(e["delta"] for e in events if e["type"] == EventType.TEXT_MESSAGE_CONTENT)


def last_state(events) -> dict:
    return [e["snapshot"] for e in events if e["type"] == EventType.STATE_SNAPSHOT][-1]


def surfaces(events) -> list[dict]:
    return [e for e in events if e["type"] == EventType.ACTIVITY_SNAPSHOT and e["activityType"] == a2ui.ACTIVITY_TYPE]


def surface_ids(events) -> list[str]:
    return [a2ui_surface_id(e) for e in surfaces(events)]


def a2ui_surface_id(activity: dict) -> str:
    return next(op["createSurface"]["surfaceId"] for op in activity["content"][a2ui.OPERATIONS_KEY] if "createSurface" in op)


def tap(activity: dict, value: str) -> dict:
    """What the A2UI renderer sends when the button for ``value`` is tapped."""
    components = next(op["updateComponents"]["components"] for op in activity["content"][a2ui.OPERATIONS_KEY]
                      if "updateComponents" in op)
    button = next(c for c in components if c["component"] == "Button"
                  and value in c["action"]["event"]["context"].values())
    return {"name": button["action"]["event"]["name"], "surfaceId": a2ui_surface_id(activity),
            "sourceComponentId": button["id"], "timestamp": "2026-12-12T10:00:00Z",
            "context": button["action"]["event"]["context"]}


async def new_session(client, agent_id: str = AGENT) -> str:
    r = await client.post("/api/flows/sessions", json={"agent_id": agent_id})
    assert r.status_code == 200, r.text
    return r.json()["session_id"]


async def to_ask_visit(client, model) -> tuple[str, list]:
    """Start, ask to book, give a name: the patient is found and the call reaches the visit buttons."""
    sid = await new_session(client)
    await run(client, sid)
    model.add("[go get_name] Happy to help. Could I get your full name?")
    await run(client, sid, text="I'd like to book a cleaning")
    model.add("[set caller_name=Maria Gonzalez; go lookup_patient] Thanks, Maria.",
              "Found you. What kind of visit do you need, and which day suits you?")
    events = await run(client, sid, text="Maria Gonzalez")
    return sid, events


# ---- sessions and agents ------------------------------------------------------------------------

async def test_agents_lists_those_that_load(client):
    r = await client.get("/api/flows/agents")
    agents = {a["id"]: a for a in r.json()}
    assert agents[AGENT]["channels"] == ["voice", "chat"]
    assert agents[VOICE_ONLY]["channels"] == ["voice"]
    assert agents[AGENT]["name"]


async def test_voice_only_agent_cannot_chat(client, model):
    r = await client.post("/api/flows/sessions", json={"agent_id": VOICE_ONLY})
    assert r.status_code == 400


async def test_unknown_agent_and_session(client, model):
    assert (await client.post("/api/flows/sessions", json={"agent_id": "nope"})).status_code == 404
    assert (await client.post("/api/flows/sessions", json={"agent_id": "../etc"})).status_code == 404
    assert (await client.get("/api/flows/sessions/missing")).status_code == 404
    assert (await client.post("/api/flows/run", json=run_input("missing"))).status_code == 404


async def test_run_input_must_be_agui(client, model):
    sid = await new_session(client)
    r = await client.post("/api/flows/run", json={"threadId": sid})   # no runId, no messages
    assert r.status_code == 422


# ---- the event stream -------------------------------------------------------------------------------

async def test_start_then_text_streams_agui_events(client, model):
    sid = await new_session(client)
    events = await run(client, sid, run_id="run-1")
    assert events[0] == {"type": "RUN_STARTED", "threadId": sid, "runId": "run-1", "protocolVersion": "1.0"}
    assert events[-1] == {"type": "RUN_FINISHED", "threadId": sid, "runId": "run-1"}
    # The greeting is the step's fixed chat line: no model call.
    assert text_of(events).startswith("Hi, this is Ava from Bright Smile Dental")
    assert last_state(events)["node"] == "greet"
    assert model.calls == []

    model.add("[go get_name] Happy to help. Could I get your full name?")
    events = await run(client, sid, text="I'd like to book a cleaning")
    assert text_of(events) == "Happy to help. Could I get your full name?"   # the notes are never shown
    kinds = types(events)
    assert kinds.count("TEXT_MESSAGE_CONTENT") > 1                          # streamed in pieces
    start, end = kinds.index("TEXT_MESSAGE_START"), kinds.index("TEXT_MESSAGE_END")
    assert start < kinds.index("TEXT_MESSAGE_CONTENT") and end > max(i for i, k in enumerate(kinds) if k == "TEXT_MESSAGE_CONTENT")
    message_ids = {e["messageId"] for e in events if e["type"].startswith("TEXT_MESSAGE")}
    assert len(message_ids) == 1
    assert next(e for e in events if e["type"] == "TEXT_MESSAGE_START")["role"] == "assistant"
    state = last_state(events)
    assert state["node"] == "get_name" and state["path"] == ["greet", "get_name"] and state["ended"] is None


async def test_components_arrive_as_a2ui_surfaces_after_the_reply(client, model):
    sid, events = await to_ask_visit(client, model)
    state = last_state(events)
    assert state["node"] == "ask_visit" and state["values"]["caller_name"] == "Maria Gonzalez"
    assert state["path"] == ["greet", "get_name", "lookup_patient", "ask_visit"]
    # The step asks for the visit and the day: its buttons come one at a time, the visit first.
    assert surface_ids(events) == ["ask_visit.visit"]
    visit = surfaces(events)[0]
    assert visit["messageId"] == "a2ui-surface-ask_visit.visit" and visit["replace"] is True
    ops = visit["content"][a2ui.OPERATIONS_KEY]
    assert [next(iter(k for k in op if k != "version")) for op in ops] == ["createSurface", "updateComponents", "updateDataModel"]
    assert all(op["version"] == a2ui.VERSION for op in ops)
    # Surfaces come after the reply's words, not in the middle of them.
    kinds = types(events)
    assert kinds.index("ACTIVITY_SNAPSHOT") > kinds.index("TEXT_MESSAGE_END")


async def test_tap_submits_the_value_and_redraws_the_surface_answered(client, model):
    sid, events = await to_ask_visit(client, model)
    visit = surfaces(events)[0]
    model.add("[] Great. Which day suits you?")   # the model's notes set nothing
    events = await run(client, sid, action=tap(visit, "cleaning"))
    # First the tapped surface again, answered: the picked button primary, the rest plain.
    answered = surfaces(events)[0]
    assert types(events)[1] == "ACTIVITY_SNAPSHOT" and answered["messageId"] == visit["messageId"]
    assert answered["content"]["answered"] == {"visit_type": "cleaning"}
    buttons = {c["id"]: c for op in answered["content"][a2ui.OPERATIONS_KEY] if "updateComponents" in op
               for c in op["updateComponents"]["components"] if c["component"] == "Button"}
    assert [b["variant"] for b in buttons.values()].count("primary") == 1
    assert last_state(events)["values"]["visit_type"] == "cleaning"
    assert text_of(events) == "Great. Which day suits you?"
    # With the visit answered, the day's buttons come next, after the reply.
    assert surface_ids(events) == ["ask_visit.visit", "ask_visit.day"]
    assert "answered" not in surfaces(events)[1]["content"]
    # The model saw a plain line for what was picked.
    assert model.calls[-1]["messages"][-1]["content"].startswith("Submitted: ")

    session = (await client.get(f"/api/flows/sessions/{sid}")).json()
    assert session["values"]["visit_type"] == "cleaning"
    shown = {c["message_id"]: c for c in session["components"]}
    assert shown["a2ui-surface-ask_visit.visit"]["content"]["answered"] == {"visit_type": "cleaning"}
    assert "answered" not in shown["a2ui-surface-ask_visit.day"]["content"]
    # The buttons came with the agent's third reply (index 2: greeting, name question, visit question),
    # the day's with the fourth.
    assert shown["a2ui-surface-ask_visit.visit"]["message"] == 2
    assert shown["a2ui-surface-ask_visit.day"]["message"] == 3


async def test_bad_actions_are_refused_before_the_run(client, model):
    sid, events = await to_ask_visit(client, model)
    visit = surfaces(events)[0]
    good = tap(visit, "cleaning")
    refused = [
        {**good, "name": "delete_everything"},                             # not a submit
        {**good, "surfaceId": "elsewhere.visit"},                          # not shown in this conversation
        {**good, "context": {"booking_id": "X-1"}},                        # a value this surface does not fill
        {**good, "context": {"visit_type": "  "}},                         # empty
        {**good, "context": {"visit_type": "root canal"}},                 # not one of the buttons
        {**good, "context": "cleaning"},                                   # not a set of values
    ]
    for action in refused:
        r = await client.post("/api/flows/run", json=run_input(sid, action=action))
        assert r.status_code == 400, action
    r = await client.post("/api/flows/run", json=run_input(sid, action={**good, "context": {"visit_type": "Root canal"}}))
    assert "pick one of the choices shown" in r.json()["detail"]
    model.add("[] Great. Which day suits you?")
    await run(client, sid, action=good)
    r = await client.post("/api/flows/run", json=run_input(sid, action=good))   # a double tap
    assert r.status_code == 409


async def test_out_of_order_runs_are_refused(client, model):
    sid = await new_session(client)
    url = "/api/flows/run"
    assert (await client.post(url, json=run_input(sid, text="hi"))).status_code == 409    # not started
    await run(client, sid)
    assert (await client.post(url, json=run_input(sid))).status_code == 409               # started twice
    assert (await client.post(url, json=run_input(sid, text=" "))).status_code == 400


# ---- one run at a time, with a lease -----------------------------------------------------------------

async def test_second_concurrent_run_is_refused(client, model):
    sid = await new_session(client)
    await run(client, sid)
    model.add("[go get_name] Happy to help. Could I get your full name?")
    model.gate = asyncio.Event()  # the first run waits inside its model stream
    first = asyncio.create_task(client.post("/api/flows/run", json=run_input(sid, text="book a cleaning")))
    while not model.calls:
        await asyncio.sleep(0.01)
    second = await client.post("/api/flows/run", json=run_input(sid, text="hello?"))
    assert second.status_code == 409
    model.gate.set()
    assert text_of(parse_sse((await first).text)) == "Happy to help. Could I get your full name?"
    # Once the first run is over the session takes runs again.
    model.add("[] Sure, what's your full name?")
    assert text_of(await run(client, sid, text="hello?")) == "Sure, what's your full name?"


async def test_a_run_whose_stream_is_never_read_unlocks_when_its_lease_runs_out(client, model, clock):
    sid = await new_session(client)
    await run(client, sid)
    # A page that went away before reading its response: the lease is taken, the stream never runs.
    assert chat_api.leases.take(sid, "vanished")
    assert (await client.post("/api/flows/run", json=run_input(sid, text="hi"))).status_code == 409
    clock.now += 31
    model.add("[go get_name] Hi. Your full name?")
    assert text_of(await run(client, sid, text="hi")) == "Hi. Your full name?"
    assert not chat_api.leases.holds(sid, "vanished")


async def test_a_run_that_lost_its_lease_saves_nothing(client, model, clock):
    sid = await new_session(client)
    await run(client, sid)
    before = chat_api.store.get(sid)
    model.add("[go get_name] Happy to help. Could I get your full name?")
    model.gate = asyncio.Event()
    slow = asyncio.create_task(client.post("/api/flows/run", json=run_input(sid, text="book a cleaning")))
    while not model.calls:
        await asyncio.sleep(0.01)
    clock.now += 31                                   # stalled past its lease
    assert chat_api.leases.take(sid, "another-run")   # someone else takes the session
    model.gate.set()
    events = parse_sse((await slow).text)
    assert events[-1]["type"] == "RUN_ERROR"
    assert chat_api.store.get(sid) == before
    assert chat_api.leases.holds(sid, "another-run")  # the slow run does not release a lease it lost


def test_lease_is_renewed_by_activity():
    clock = FakeClock()
    leases = chat_api.Leases(10, clock)
    assert leases.take("s", "a")
    clock.now += 8
    assert leases.renew("s", "a")
    clock.now += 8                     # 16 s after taking it, 8 after the renewal: still held
    assert not leases.take("s", "b")
    clock.now += 3
    assert leases.take("s", "b")       # 11 s of silence: gone
    assert not leases.renew("s", "a")


# ---- restore, errors, the end -------------------------------------------------------------------------

async def test_restored_conversation_continues(client, model):
    """Every run restores the conversation from its snapshot: later runs still see the earlier ones
    (with their notes), the node and the values."""
    sid, events = await to_ask_visit(client, model)
    model.add("[] Great. Which day suits you?")
    await run(client, sid, action=tap(surfaces(events)[0], "cleaning"))

    history = model.calls[-1]["messages"]
    assert history[0]["content"].startswith("[stay] Hi, this is Ava")
    assert history[1] == {"role": "user", "content": "I'd like to book a cleaning"}
    assert history[2]["content"].startswith("[go get_name]")   # the agent's own notes put back
    assert "Ask what kind of visit they need" in model.calls[-1]["system"]   # still prompted as ask_visit

    session = (await client.get(f"/api/flows/sessions/{sid}")).json()
    assert session["values"]["caller_name"] == "Maria Gonzalez"
    assert session["values"]["visit_type"] == "cleaning"
    roles = [m["role"] for m in session["messages"]]
    assert roles == ["assistant", "user", "assistant", "user", "assistant", "user", "assistant"]

    # The snapshot round-trips exactly.
    saved = chat_api.store.get(sid)["snapshot"]
    agent = load_flow(resolve(AGENT))
    assert FlowConversation.restore(agent, saved, stream=model).snapshot() == saved


async def test_failed_run_reports_run_error_and_keeps_the_conversation(client, model):
    sid = await new_session(client)
    await run(client, sid)
    before = chat_api.store.get(sid)
    events = await run(client, sid, text="hello")   # no scripted reply left: the model fails
    assert types(events)[0] == "RUN_STARTED" and types(events)[-1] == "RUN_ERROR"
    assert "RUN_FINISHED" not in types(events)
    assert chat_api.store.get(sid) == before
    model.add("[go get_name] Hi again. Your full name?")
    assert text_of(await run(client, sid, text="hello")) == "Hi again. Your full name?"


async def test_reaching_the_end_shows_in_state_and_closes_the_session(client, model):
    sid = await new_session(client)
    await run(client, sid)
    model.add("[go front_desk] Sure, let me put you through to the front desk.")
    events = await run(client, sid, text="I have a billing question")
    ended = last_state(events)["ended"]
    assert ended["id"] == "front_desk" and ended["action"]["type"] == "transfer"
    r = await client.post("/api/flows/run", json=run_input(sid, text="hello?"))
    assert r.status_code == 409
    assert (await client.get(f"/api/flows/sessions/{sid}")).json()["ended"]["id"] == "front_desk"


async def test_the_reply_after_a_lookup_may_end_the_call_the_caller_already_ended(client, model):
    # "Order 10482, do I need to sign? That's all": the whole request came in one message, so the reply
    # after the lookup says goodbye. Its notes may move the call to an ending, else it stayed and the
    # step's question was added after the goodbye (templates testing, 2026-12-12).
    sid = await new_session(client)
    await run(client, sid)
    model.add("[go get_name] Happy to help. Could I get your full name?")
    await run(client, sid, text="I just want to check you have me on file")
    model.add("[set caller_name=Maria Gonzalez; go lookup_patient] Thanks, Maria.",
              "[go end_call] Yes, you're on file with us. Take care!")
    events = await run(client, sid, text="Maria Gonzalez, that's all I needed")
    state = last_state(events)
    assert state["ended"]["id"] == "end_call" and state["node"] == "end_call"
    assert text_of(events).endswith("Take care!")   # no step question after the goodbye
    assert "write [go STEP] instead" in model.calls[-1]["system"] and "end_call (" in model.calls[-1]["system"]


async def test_the_reply_after_a_lookup_cannot_jump_to_an_ordinary_step(client, model):
    sid = await new_session(client)
    await run(client, sid)
    model.add("[go get_name] Happy to help. Could I get your full name?")
    await run(client, sid, text="I'd like to book a cleaning")
    model.add("[set caller_name=Maria Gonzalez; go lookup_patient] Thanks, Maria.",
              "[go offer_time] Found you. What kind of visit do you need?")
    state = last_state(await run(client, sid, text="Maria Gonzalez"))
    assert state["node"] == "ask_visit" and state["ended"] is None


async def test_an_answer_typed_instead_of_tapped_closes_the_buttons_as_answered(client, model):
    sid, events = await to_ask_visit(client, model)
    model.add("[set visit_type=checkup] A checkup it is. Which day suits you?")
    events = await run(client, sid, text="just a checkup please")
    # The visit buttons are drawn again, answered with what they typed; the day's come next.
    assert surface_ids(events) == ["ask_visit.visit", "ask_visit.day"]
    visit, day = surfaces(events)
    assert visit["content"]["answered"] == {"visit_type": "checkup"} and "answered" not in day["content"]
    r = await client.post("/api/flows/run", json=run_input(sid, action=tap(visit, "cleaning")))
    assert r.status_code == 409   # answered already: a tap there now changes nothing


async def test_an_aside_keeps_the_steps_buttons_open(client, model):
    """A question answered mid-step (the clinic's hours) comes back to the step: its buttons stay usable."""
    sid, events = await to_ask_visit(client, model)
    visit = surfaces(events)[0]
    model.add("[go clinic_faq] We're open 8 to 6, Monday to Friday.")
    events = await run(client, sid, text="actually what are your opening hours?")
    assert "ask_visit.visit" not in surface_ids(events)                      # nothing closed
    model.add("[] Great, a cleaning. Which day suits you?")
    r = await client.post("/api/flows/run", json=run_input(sid, action=tap(visit, "cleaning")))
    assert r.status_code == 200


# ---- a run no model answered ----------------------------------------------------------------------------

class Outage:
    """Stands in front of the scripted model: while ``down``, a request says ``words`` and then fails."""

    def __init__(self, model, words=""):
        self.model, self.words, self.down = model, words, True

    def __call__(self, system, messages, name):
        if not self.down:
            return self.model(system, messages, name)

        async def gen():
            if self.words:
                yield self.words
            raise ModelFailed("no reply", spoken=bool(self.words))
        return gen()


async def test_a_run_no_model_answered_asks_again_and_changes_nothing(client, model, monkeypatch):
    sid, events = await to_ask_visit(client, model)
    before = chat_api.store.get(sid)
    outage = Outage(model, "[set visit_type=checkup] A checkup it is. Which")
    monkeypatch.setattr(chat_api, "stream_factory", lambda agent: outage)
    events = await run(client, sid, text="a checkup")
    assert types(events)[-1] == "RUN_FINISHED"
    assert text_of(events) == f"A checkup it is. {LOST_LINE}"
    assert "visit_type" not in last_state(events)["values"]
    assert chat_api.store.get(sid) == before
    outage.down = False
    model.add("[set visit_type=checkup] A checkup it is. Which day suits you?")
    assert last_state(await run(client, sid, text="a checkup"))["values"]["visit_type"] == "checkup"


async def test_a_tap_whose_reply_was_lost_can_be_tapped_again(client, model, monkeypatch):
    sid, events = await to_ask_visit(client, model)
    visit = surfaces(events)[0]
    outage = Outage(model)
    monkeypatch.setattr(chat_api, "stream_factory", lambda agent: outage)
    events = await run(client, sid, action=tap(visit, "cleaning"))
    assert text_of(events) == LOST_LINE
    drawn = surfaces(events)
    assert "answered" in drawn[0]["content"] and "answered" not in drawn[-1]["content"]   # answered, then open again
    outage.down = False
    model.add("[] Great. Which day suits you?")
    assert last_state(await run(client, sid, action=tap(visit, "cleaning")))["values"]["visit_type"] == "cleaning"


async def test_an_app_event_whose_reply_was_lost_is_kept(client, model, monkeypatch):
    sid = await new_session(client)
    await run(client, sid)
    monkeypatch.setattr(chat_api, "stream_factory", lambda agent: Outage(model))
    body = {**run_input(sid), "forwardedProps": {"duetEvent": {"name": "signed_in", "values": {}}}}
    events = parse_sse((await client.post("/api/flows/run", json=body)).text)
    assert types(events)[-1] == "RUN_FINISHED" and text_of(events) == ""
    assert chat_api.store.get(sid)["snapshot"]["messages"][-1]["content"] == "App event: signed_in"


async def test_a_page_that_leaves_mid_reply_closes_the_model_request_and_frees_the_chat(client, model, monkeypatch):
    sid = await new_session(client)
    await run(client, sid)
    closed = []

    def open_(name):
        async def gen():
            try:
                yield "[] One moment. Let"
                await asyncio.Event().wait()
            finally:
                closed.append(name)
        return gen()
    monkeypatch.setattr(chat_api, "stream_factory", lambda agent: lambda *request: guarded(open_, ["main", "backup"]))
    before = chat_api.store.get(sid)
    response = await chat_api.run(RunAgentInput.model_validate(run_input(sid, text="book")))
    async for frame in response.body_iterator:
        if "TEXT_MESSAGE_CONTENT" in frame:
            break
    await response.body_iterator.aclose()   # what the server does when the connection drops
    await asyncio.sleep(0.01)
    assert closed == ["main"]
    assert chat_api.store.get(sid) == before and chat_api.leases.take(sid, "next")


# ---- the version a conversation runs on -------------------------------------------------------------------

def _renamed_step(doc: dict) -> dict:
    """The agent as edited in the builder: its first step now has another id, and the greeting changed."""
    text = json.dumps(doc).replace('"greet"', '"welcome"').replace("Hi, this is Ava", "Hello, this is Ava")
    return json.loads(text)


async def test_a_save_in_the_builder_changes_only_new_conversations(client, model, flow_agents_in_memory):
    sid = await new_session(client)
    await run(client, sid)
    flow_agents_in_memory.save(AGENT, _renamed_step(flow_agents_in_memory.get(AGENT)), "edited")
    model.add("[go get_name] Happy to help. Could I get your full name?")
    assert last_state(await run(client, sid, text="book"))["path"] == ["greet", "get_name"]
    assert text_of(await run(client, await new_session(client))).startswith("Hello, this is Ava")


async def test_a_conversation_whose_version_is_gone_says_so(client, model, flow_agents_in_memory):
    sid = await new_session(client)
    await run(client, sid)
    record = chat_api.store.get(sid)
    chat_api.store.put(sid, {**record, "version": 999})
    r = await client.post("/api/flows/run", json=run_input(sid, text="book"))
    assert r.status_code == 410 and "start a new one" in r.json()["detail"]
    assert (await client.get(f"/api/flows/sessions/{sid}")).status_code == 410   # so the embed starts afresh
    del record["version"]                                                        # saved before versions were kept
    chat_api.store.put(sid, record)
    model.add("[go get_name] Happy to help. Could I get your full name?")
    assert last_state(await run(client, sid, text="book"))["node"] == "get_name"
