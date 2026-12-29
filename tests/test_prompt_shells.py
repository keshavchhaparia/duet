"""A prompt agent in everything a flow runs in: the web chat, a voice call, the harness, the test suite, the builder's
API and Pilot. The model is a script of native tool calls; no network."""

import asyncio
import copy
import json

import httpx
import pytest
from fastapi import FastAPI

from duet.flows import agents, builder_api, chat_api, templates
from duet.flows.assistant.config import AssistantConfig
from duet.flows.assistant.ops import PROMPT_FIELDS, apply_ops
from duet.flows.assistant.session import Sessions
from duet.flows.assistant.tools import Toolbox
from duet.flows.harness import run_tests
from duet.flows.harness.user import brief
from duet.flows.mocks import mock_tool
from duet.flows.suite import coverage
from duet.flows.suite.cases import case_warnings, normalize_case
from duet.flows.suite.generate import TOOL_FAILURE, targets
from duet.flows.suite.library import Suite
from duet.flows.suite.store import SuiteStore
from duet.flows.voice.brain import FlowBrain, FlowEvents, FlowStartFrame
from duet.flows import store as agent_store
from tests.test_flows_chat_api import last_state, run, text_of
from tests.test_flows_harness import config, fake_judge, scripted
from tests.test_flows_voice import caller, spoken
from tests.test_flows_voice import run as run_pipeline
from tests.test_prompt_agent import Model, call

SHOP = "repair_shop"
TUESDAY = {"name": "Priya Nolan", "repair": "squealing brakes", "day": "Tuesday", "time": "11:00"}
ASKED = "Shall I book squealing brakes for Priya Nolan, Tuesday at 11:00?"
BOOKS = [["Let me look. ", call("find_repair_times", {"day": "Tuesday"})], ["Tuesday has 9:30, 11:00 and 15:30."],
         [call("record_details", {"customer_name": "Priya Nolan", "problem": "squealing brakes"}), call("book_repair", TUESDAY)],
         [call("book_repair", TUESDAY)], ["Booked. Your reference is LC-4182."], [call("end_call")]]
SAYS = ["My brakes squeal, is Tuesday free?", "11, I'm Priya Nolan", "Yes", "Bye"]


@pytest.fixture
def shop(flow_agents_in_memory):
    """The shipped template, saved as an agent."""
    flow_agents_in_memory.save(SHOP, templates.instantiate(SHOP, SHOP, "Repair shop"), "from the template")
    return agent_store.load_agent(SHOP)


@pytest.fixture
async def client():
    app = FastAPI()
    app.include_router(chat_api.router)
    app.include_router(builder_api.router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        yield c


# ---- the web chat ---------------------------------------------------------------------------------

async def test_a_whole_chat_saved_and_restored_at_every_turn(shop, client, monkeypatch):
    model = Model(*BOOKS)
    monkeypatch.setattr(chat_api, "stream_factory", lambda agent: model)
    monkeypatch.setattr(chat_api, "store", chat_api.MemoryStore())
    sid = (await client.post("/api/flows/sessions", json={"agent_id": SHOP})).json()["session_id"]
    assert text_of(await run(client, sid)).startswith("Hi, this is Wren")
    assert text_of(await run(client, sid, text=SAYS[0])) == "Let me look. Tuesday has 9:30, 11:00 and 15:30."
    assert text_of(await run(client, sid, text=SAYS[1])) == ASKED
    events = await run(client, sid, text=SAYS[2])
    assert text_of(events) == "Booked. Your reference is LC-4182."
    assert last_state(events)["values"]["booking_ref"] == "LC-4182"
    events = await run(client, sid, text=SAYS[3])
    assert last_state(events)["ended"]["id"] == "end_call"
    page = (await client.get(f"/api/flows/sessions/{sid}")).json()
    assert page["ended"]["id"] == "end_call" and page["path"] == ["main", "end_call"]
    assert "find_repair_times" not in json.dumps(page["messages"])
    assert (await client.post("/api/flows/run", json={"threadId": sid, "runId": "r", "state": {}, "tools": [], "context": [],
                              "messages": [{"id": "m", "role": "user", "content": "hi"}], "forwardedProps": {}})).status_code == 409


# ---- a voice call -----------------------------------------------------------------------------------

async def test_a_voice_call_speaks_the_replies_and_ends_the_call(shop):
    delivered = []

    async def deliver(event):
        delivered.append(event["type"])
    events = FlowEvents(deliver)
    conv = agents.conversation(shop, "voice", stream=Model(["Bye then. ", call("end_call")]), tool=mock_tool, on_event=events)
    down, _ = await run_pipeline(FlowBrain(conv, events), FlowStartFrame(), caller("That's all"), end=False)
    assert "".join(spoken(down)) == f"{shop['first_message']}Bye then. Thanks for calling by. Ride safe!"
    assert any(type(f).__name__ == "EndWorkerFrame" for f in down) and "ended" in delivered


async def test_a_voice_caller_cutting_in_keeps_what_was_heard(shop):
    from pipecat.frames.frames import InterruptionFrame
    from pipecat.tests.utils import SleepFrame

    class Stalls(Model):
        def __call__(self, request):
            if self.requests:
                return super().__call__(request)
            self.requests.append(request)

            async def gen():
                yield "We open at nine. "
                yield "And "
                await asyncio.Event().wait()
            return gen()

    model = Stalls(["Yes, Mondays too."])
    events = FlowEvents()
    conv = agents.conversation(shop, "voice", stream=model, tool=mock_tool, on_event=events)
    await run_pipeline(FlowBrain(conv, events), FlowStartFrame(), caller("Hours?"), SleepFrame(sleep=0.1),
                       InterruptionFrame(), SleepFrame(sleep=0.05), caller("Hours?", "Mondays?"))
    said = [m["content"] for m in conv.messages if m["role"] == "assistant"]
    assert said == [shop["first_message"], "We open at nine.", "Yes, Mondays too."]


# ---- the harness and the suite -----------------------------------------------------------------------

async def test_its_own_tests_run_through_the_same_harness(shop, tmp_path):
    user = scripted(*({"action": "say", "text": t} for t in SAYS))
    summary = await run_tests(shop, ["chat"], tests=["books_after_a_yes"], config=config(tmp_path), llm=fake_judge,
                              stream=Model(*BOOKS), user=user, sha=lambda: None)
    row = summary.rows[0]
    assert row["pass"], row
    assert row["entered"] == ["main", "end_call"] and [e["tool"] for e in row["events"] if e["type"] == "tool"] == [
        "find_repair_times", "book_repair"]


def test_the_pretend_caller_is_not_given_the_script(shop):
    assert brief(shop).startswith("You are Wren") and "offer at most three" not in brief(shop)


def test_the_suite_sees_an_agent_with_endings_to_cover(shop):
    assert {t["outcome"] for t in targets(shop, "happy", 5)} == {"end_call", "workshop"}
    for kind in ("branch", "knowledge", "edge", "adversarial", "tool_failure", "values", "channel"):
        targets(shop, kind, 3)
    assert {i["id"] for i in coverage.items(shop)} >= {"node:end_call", "node:workshop"}
    assert [t["tool_overrides"] for t in targets(shop, "tool_failure", 1)] == [{"find_repair_times": TOOL_FAILURE}]
    case = normalize_case({"title": "Books", "caller": "Book.", "expect": {"values": {"booking_ref": "LC-4182"}},
                           "criteria": {"expected_flow": ["end_call"]}})
    assert case_warnings(case, shop) == []      # a value one of its tools fills in can be expected


async def test_a_person_can_talk_to_it_in_the_builder(shop, flow_agents_in_memory):
    suite = Suite(flow_agents_in_memory, SuiteStore(agent_store.connect(":memory:")), stream=Model(*BOOKS), sha=lambda: None)
    played = await suite.play_start(SHOP, "chat")
    for text in SAYS:
        played = await suite.play_say(played["id"], text)
    assert played["ended"] == "end_call" and [t["tool"] for t in played["tools"]] == ["find_repair_times", "book_repair"]
    assert suite.sets(SHOP)     # its own tests, as a set


# ---- the builder -----------------------------------------------------------------------------------------

async def test_the_builder_lists_saves_checks_and_copies_both_kinds(shop, client):
    base = "/api/flows/builder"
    cards = {a["id"]: a for a in agent_store.default_store().list()}
    assert cards[SHOP]["kind"] == "prompt" and cards[SHOP]["about"].startswith("You are Wren")
    assert len(cards[SHOP]["shape"]["nodes"]) == 3 and cards["bright_smile_dental"]["kind"] == "flow"
    doc = (await client.get(f"{base}/agents/{SHOP}")).json()
    assert "nodes" not in doc                                   # what is stored is what was written
    assert (await client.put(f"{base}/agents/{SHOP}", json=doc)).status_code == 200
    bad = await client.put(f"{base}/agents/{SHOP}", json={**doc, "prompt": ""})
    assert bad.status_code == 400 and "Write a prompt" in bad.json()["errors"][0]
    assert (await client.post(f"{base}/validate", json={**doc, "endings": "x"})).json()["errors"] == ["endings must be a list"]
    kinds = {t["id"]: t["kind"] for t in (await client.get(f"{base}/templates")).json()["templates"]}
    assert kinds[SHOP] == kinds["blank_prompt"] == "prompt" and kinds["blank"] == "flow"
    r = await client.post(f"{base}/agents/helper/from-template", json={"template": "blank_prompt", "name": "Helper"})
    assert r.status_code == 201 and agent_store.load_agent("helper")["kind"] == "prompt"
    assert (await client.get(f"{base}/defaults")).json()["prompt_agent"]["tool_rounds"] == 5


def test_a_broken_file_does_not_take_the_agents_page_down(flow_agents_in_memory):
    flow_agents_in_memory.save("odd", {"kind": "prompt", "id": "odd", "endings": "oops"}, "x")
    assert "odd" in {a["id"] for a in flow_agents_in_memory.list()}


# ---- Pilot ---------------------------------------------------------------------------------------------------

async def test_pilot_reads_and_edits_what_a_prompt_agent_has(shop, tmp_path, flow_agents_in_memory):
    store = flow_agents_in_memory
    s = Sessions(tmp_path).new(SHOP, store.get(SHOP), is_new=False)
    box = Toolbox(s, store, AssistantConfig())
    assert json.loads(await box.read_agent())["kind"] == "prompt"
    result = json.loads(await box.propose([
        {"op": "set", "field": "first_message", "value": "Hello!", "why": "shorter"},
        {"op": "upsert", "kind": "ending", "item": {"id": "sales", "type": "transfer", "when": "they want to buy a bike",
                                                    "say": "Over to sales.", "destination": "+15550143"}, "why": "sales"},
        {"op": "remove", "kind": "detail", "id": "problem", "why": "not needed"}]))
    assert result == {"errors": [], "lint": [], "not_applied": []}
    assert "no node" in await box.read_node("main")
    result = json.loads(await box.propose([{"op": "upsert", "kind": "node", "item": {"id": "x"}, "why": "y"},
                                           {"op": "set", "field": "global_prompt", "value": "z", "why": "y"}]))
    assert len(result["not_applied"]) == 2 and "ending" in result["not_applied"][0]["error"]


def test_pilot_cannot_give_a_flow_a_prompt_agents_parts():
    flow = {"id": "f", "nodes": []}
    _, changes = apply_ops(flow, [{"op": "set", "field": "prompt", "value": "x"}, {"op": "upsert", "kind": "ending", "item": {"id": "e"}}])
    assert all(c["error"] for c in changes)
    assert not {"kind", "nodes", "global_prompt", "start_node_id"} & set(PROMPT_FIELDS)


# ---- a flow is untouched ----------------------------------------------------------------------------------------

def test_a_flow_is_still_run_by_the_flow_engine():
    from duet.flows.conversation import FlowConversation
    flow = agent_store.load_agent("bright_smile_dental")
    conv = agents.conversation(flow, "voice", stream=lambda *a: None)
    assert type(conv) is FlowConversation and "kind" not in flow
    assert type(agents.restore(flow, copy.deepcopy(conv.snapshot()), stream=lambda *a: None)) is FlowConversation
