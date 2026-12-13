"""Pilot across agents (assistant/workspace_tools.py): a session on the agents page starts with no agent
open, sees every agent with its tests, and opens or creates the one to work on, saving the last one's
changes as it moves on."""

import httpx
import pytest
from fastapi import FastAPI

from duet.flows import builder_api
from duet.flows.assistant import api as assistant_api
from duet.flows.assistant.agent import model_tools
from duet.flows.assistant.config import AssistantConfig
from duet.flows.assistant.service import AssistantService
from duet.flows.assistant.workspace_tools import free_id
from duet.flows.suite import library
from tests.test_flows_assistant import REMINDER_OPS, scripted_runner
from tests.test_flows_suite import AGENT, agents, make_suite  # noqa: F401 (agents is a fixture)

BASE = "/api/flows/builder/assistant"


@pytest.fixture
def suite(agents):  # noqa: F811
    library.use_suite(make_suite(agents))
    yield library.default_suite()
    library.use_suite(None)


def service(tmp_path, steps):
    return AssistantService(AssistantConfig(sessions_dir=tmp_path / "sessions"), runner=scripted_runner(steps))


async def turn(svc, store, s, text="go"):
    svc.turn(store, s, text)
    await s.task
    return s.events


async def test_with_no_agent_open_only_the_workspace_tools_run(tmp_path, agents, suite):  # noqa: F811
    svc = service(tmp_path, [])
    s = svc.start(agents)
    assert s.agent_id == "" and s.home
    tools = {t.name: t for t in model_tools(svc_box(svc, agents, s))}
    assert "No agent is open yet" in await tools["read_agent"].ainvoke({})
    assert "No agent is open yet" in await tools["propose"].ainvoke({"ops": REMINDER_OPS})
    listed = await tools["list_agents"].ainvoke({})
    assert AGENT in listed and '"test_sets":1' in listed and '"open_now":null' in listed


def svc_box(svc, store, s):
    from duet.flows.assistant.tools import Toolbox
    return Toolbox(s, store, svc.config, save=lambda: svc.apply(store, s))


async def test_opening_an_agent_moves_the_session_and_the_builder_follows(tmp_path, agents, suite):  # noqa: F811
    svc = service(tmp_path, [("open_agent", {"agent_id": AGENT}), ("propose", {"ops": REMINDER_OPS})])
    s = svc.start(agents)
    events = await turn(svc, agents, s)
    moved = next(e for e in events if e["type"] == "agent")
    assert moved["agent_id"] == AGENT and moved["is_new"] is False
    assert any(e["type"] == "applied" for e in events) and events[-1]["type"] == "done"
    assert any(v["id"] == "wants_reminder" for v in agents.get(AGENT)["variables"])
    # Listed on the agents page and, now, under the agent it opened.
    assert [x["session"] for x in svc.sessions.for_home()] == [s.id]
    assert [x["session"] for x in svc.sessions.for_agent(AGENT)] == [s.id]


async def test_moving_to_a_new_agent_saves_the_open_ones_changes_first(tmp_path, agents, suite):  # noqa: F811
    steps = [("propose", {"ops": REMINDER_OPS}), ("create_agent", {"name": "Demo Clinic"})]
    svc = service(tmp_path, steps)
    s = svc.start(agents, AGENT)
    events = await turn(svc, agents, s)
    applied = [e for e in events if e["type"] == "applied"]
    assert len(applied) == 1 and applied[0]["agent_id"] == AGENT
    assert s.agent_id == "demo_clinic" and s.is_new and s.ops == []
    result = next(e for e in events if e["type"] == "tool_result" and e["name"] == "create_agent")
    assert f"Your changes to {AGENT} were sa" in result["preview"]


def test_a_new_agents_id_comes_from_its_name_and_is_free(agents):  # noqa: F811
    assert free_id(agents, "Demo Clinic!") == "demo_clinic"
    assert free_id(agents, AGENT) == f"{AGENT}_2"
    assert free_id(agents, "24/7 desk") == "agent_24_7_desk"
    assert free_id(agents, "...") == "agent"


async def test_the_router_starts_and_lists_agents_page_sessions(tmp_path, agents, suite):  # noqa: F811
    svc = service(tmp_path, [])
    app = FastAPI()
    app.include_router(builder_api.router)
    app.include_router(assistant_api.router)
    app.dependency_overrides[assistant_api.get_service] = lambda: svc
    app.dependency_overrides[builder_api.get_store] = lambda: agents
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        sid = (await c.post(f"{BASE}/sessions", json={"home": True})).json()["session"]
        listed = (await c.get(f"{BASE}/sessions")).json()["sessions"]
        assert [x["session"] for x in listed] == [sid] and listed[0]["agent_id"] == ""
        assert (await c.get(f"{BASE}/sessions", params={"agent": AGENT})).json()["sessions"] == []


async def test_a_new_agent_is_saved_the_first_time_its_tests_need_it(tmp_path, agents, suite):  # noqa: F811
    # Found by the Pilot study: a new agent waited for the end of the turn to be saved, so it could not be
    # tested in the turn that built it, and its first version was its last.
    svc = service(tmp_path, [])
    doc = {**agents.get(AGENT), "id": "clinic_copy", "name": "Clinic copy"}
    s = svc.sessions.new("clinic_copy", doc, is_new=True)
    box = svc_box(svc, agents, s)
    await box.propose(REMINDER_OPS)
    listed = await box.list_test_sets()
    assert "not saved yet" not in listed and not s.is_new
    assert agents.exists("clinic_copy") and any(e["type"] == "applied" and e["created"] for e in s.events)


async def test_an_empty_new_agent_is_not_saved_and_says_why(tmp_path, agents, suite):  # noqa: F811
    svc = service(tmp_path, [])
    s = svc.sessions.new("brand_new", {}, is_new=True)
    assert "does not pass check" in await svc_box(svc, agents, s).start_test_run()
    assert not agents.exists("brand_new")
