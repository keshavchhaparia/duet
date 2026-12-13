"""The flow builder's API (duet/flows/builder_api.py): agents, validation, versions, import, tools, mocks
and simulations. The store is an in-memory SQLite seeded from the repo's agents; simulations run on a
scripted runner, so nothing here calls a model."""

import asyncio
import copy

import httpx
import pytest
from fastapi import FastAPI

from duet.flows import builder_api
from duet.flows.flow_config import AGENTS_DIR, load_flow
from duet.flows.store import SqliteAgentStore, connect

AGENT = "bright_smile_dental_mm"   # voice and chat with a screen; components on several steps
BASE = "/api/flows/builder"


@pytest.fixture
def store():
    s = SqliteAgentStore(connect(":memory:"))
    s.seed(AGENTS_DIR)
    return s


@pytest.fixture
async def client(store, monkeypatch):
    monkeypatch.setattr(builder_api, "jobs", {})
    app = FastAPI()
    app.include_router(builder_api.router)
    app.dependency_overrides[builder_api.get_store] = lambda: store
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        yield c


async def agent(client) -> dict:
    return (await client.get(f"{BASE}/agents/{AGENT}")).json()


# ---- agents, validation, versions -------------------------------------------------------------------

async def test_lists_and_opens_the_seeded_agents(client):
    rows = (await client.get(f"{BASE}/agents")).json()["agents"]
    mm = next(r for r in rows if r["id"] == AGENT)
    assert mm["channels"] == ["voice", "chat"]
    doc = await agent(client)
    assert doc["id"] == AGENT and doc["screen"] is True
    assert (await client.get(f"{BASE}/agents/nobody")).status_code == 404
    assert (await client.get(f"{BASE}/agents/Not-An-Id")).status_code == 400


async def test_editing_a_component_saves_a_new_version(client):
    doc = await agent(client)
    node = next(n for n in doc["nodes"] if n["id"] == "ask_visit")
    node["components"][0]["title"] = "What kind of visit?"
    node["components"][0]["on"] = "chat"
    r = await client.put(f"{BASE}/agents/{AGENT}", params={"note": "retitled the visit buttons"}, json=doc)
    assert r.status_code == 200
    saved = await agent(client)
    comp = next(n for n in saved["nodes"] if n["id"] == "ask_visit")["components"][0]
    assert comp["title"] == "What kind of visit?" and comp["on"] == "chat"
    versions = (await client.get(f"{BASE}/agents/{AGENT}/versions")).json()["versions"]
    assert [v["note"] for v in versions] == ["retitled the visit buttons", f"imported from {AGENT}.json"]
    assert versions[0]["current"] and versions[0]["id"] == r.json()["version"]


async def test_an_invalid_save_is_refused_with_the_validators_sentences(client):
    doc = await agent(client)
    node = next(n for n in doc["nodes"] if n["id"] == "ask_visit")
    node["components"].append({"id": "pick", "type": "buttons", "fills": ["no_such_variable"]})
    doc["channels"] = ["chat"]   # screen needs voice
    r = await client.put(f"{BASE}/agents/{AGENT}", json=doc)
    assert r.status_code == 400
    errors = r.json()["errors"]
    assert "node ask_visit component pick: fills unknown variables no_such_variable" in errors
    assert "screen needs the voice channel: it is a page opened next to a call" in errors
    assert len((await client.get(f"{BASE}/agents/{AGENT}/versions")).json()["versions"]) == 1   # nothing saved


async def test_save_refuses_an_id_that_does_not_match_the_url(client):
    doc = await agent(client)
    r = await client.put(f"{BASE}/agents/other_agent", json=doc)
    assert r.status_code == 400 and "id must be 'other_agent'" in r.json()["errors"][0]


async def test_validate_reports_problems_without_saving(client):
    doc = await agent(client)
    assert (await client.post(f"{BASE}/validate", json=doc)).json() == {"errors": []}
    doc["nodes"][0]["voice"] = {"instruction": {"type": "prompt", "text": "Speak first."}}
    assert (await client.post(f"{BASE}/validate", json=doc)).json() == {"errors": []}   # a channel override is fine
    doc["start_node_id"] = "nowhere"
    assert "start_node_id must name a node" in (await client.post(f"{BASE}/validate", json=doc)).json()["errors"]
    assert (await client.post(f"{BASE}/validate", json=[1, 2])).json()["errors"] == ["The agent must be a JSON object."]
    malformed = (await client.post(f"{BASE}/validate", json={"id": "x", "nodes": "not a list"})).json()["errors"]
    assert malformed and malformed[0].startswith("Could not read the agent")


async def test_revert_restores_an_old_version_as_the_newest(client):
    original = await agent(client)
    first = (await client.get(f"{BASE}/agents/{AGENT}/versions")).json()["versions"][0]["id"]
    edited = copy.deepcopy(original)
    edited["name"] = "Renamed"
    await client.put(f"{BASE}/agents/{AGENT}", json=edited)
    assert (await agent(client))["name"] == "Renamed"
    r = await client.post(f"{BASE}/agents/{AGENT}/revert/{first}")
    assert r.status_code == 200
    assert await agent(client) == original
    versions = (await client.get(f"{BASE}/agents/{AGENT}/versions")).json()["versions"]
    assert versions[0]["note"] == f"reverted to version {first}" and len(versions) == 3
    old = await client.get(f"{BASE}/agents/{AGENT}/versions/{versions[1]['id']}")
    assert old.json()["name"] == "Renamed"
    assert (await client.post(f"{BASE}/agents/{AGENT}/revert/99999")).status_code == 404


async def test_defaults_and_schema_describe_the_editor(client):
    d = (await client.get(f"{BASE}/defaults")).json()
    assert d["channels"] == ["voice", "chat"]
    assert d["component_types"] == ["buttons", "date", "form", "card", "link"]
    assert d["shown_on"] == ["chat", "screen", "both"] and "exists" in d["unary_operators"]
    assert d["flow"]["llm"]["model"] and d["sim_modes"] == ["voice", "chat", "screen"]
    assert "COMPONENT" in (await client.get(f"{BASE}/schema")).json()["doc"]


# ---- tools and mocks ------------------------------------------------------------------------------------

async def test_a_tool_test_can_answer_from_its_mock(client):
    tool = {"id": "lookup", "url": "http://localhost:1/never", "description": "x",
            "mock": {"cases": [{"when": {"name": "maria"}, "reply": {"found": "yes"}}], "default": {"found": "no"}}}
    r = await client.post(f"{BASE}/tools/test", json={"tool": tool, "args": {"name": "Maria Gonzalez"}, "use_mock": True})
    assert r.json() == {"result": {"found": "yes"}}
    bad = await client.post(f"{BASE}/tools/test", json={"tool": {"id": "x", "url": "ftp://x"}})
    assert bad.status_code == 400


async def test_a_tool_test_without_a_mock_calls_the_url(client):
    r = await client.post(f"{BASE}/tools/test", json={"tool": {"id": "x", "url": "http://127.0.0.1:9/none", "timeout_ms": 500}})
    assert "error" in r.json()["result"]   # a failed call is a result to show, not a crash


async def test_mock_routes_answer_from_the_mocks_folder(client):
    r = await client.post(f"{BASE}/mock/patient_lookup", json={"caller_name": "Maria Gonzalez"})
    assert r.status_code == 200 and r.json()
    assert (await client.get(f"{BASE}/mock/no_such_mock")).status_code == 404
    assert (await client.get(f"{BASE}/mock/..%2Fsecrets")).status_code == 404


# ---- simulation ----------------------------------------------------------------------------------------

async def test_a_simulation_runs_in_the_background_and_reports_rows(client, monkeypatch):
    seen = {}

    async def scripted(agent, mode, runs, only, on_result):
        seen.update(agent=agent["id"], mode=mode, runs=runs, only=only)
        rows = []
        for t in [t for t in agent["tests"] if t["id"] in only]:
            await asyncio.sleep(0)
            row = {"test": t["id"], "run": 0, "pass": True, "checks": {"outcome": True}, "outcome": t["expect"]["outcome"],
                   "latency_ms": [400, 600], "path": ["greet", "ask_visit"], "transcript": []}
            on_result(row)
            rows.append(row)
        return rows

    monkeypatch.setattr(builder_api, "run_tests", scripted)
    r = await client.post(f"{BASE}/agents/{AGENT}/simulate", json={"mode": "chat", "runs": 1, "tests": ["returning_cleaning", "emergency"]})
    assert r.status_code == 200 and r.json()["total"] == 2
    job = r.json()["job"]
    for _ in range(50):
        body = (await client.get(f"{BASE}/simulate/{job}")).json()
        if body["done"]:
            break
        await asyncio.sleep(0.01)
    assert body["done"] and body["summary"]["pass"] == "2/2" and body["summary"]["first_word_p50_ms"] == 600
    assert seen == {"agent": AGENT, "mode": "chat", "runs": 1, "only": {"returning_cleaning", "emergency"}}
    assert (await client.get(f"{BASE}/simulate/nope")).status_code == 404


async def test_a_failing_runner_is_reported_not_raised(client, monkeypatch):
    async def broken(*a, **k):
        raise RuntimeError("no model key")

    monkeypatch.setattr(builder_api, "run_tests", broken)
    job = (await client.post(f"{BASE}/agents/{AGENT}/simulate", json={"mode": "voice"})).json()["job"]
    for _ in range(50):
        body = (await client.get(f"{BASE}/simulate/{job}")).json()
        if body["done"]:
            break
        await asyncio.sleep(0.01)
    assert "no model key" in body["error"]


async def test_a_simulation_the_agent_cannot_run_is_refused(client, store):
    voice_only = (await client.get(f"{BASE}/agents/bright_smile_dental")).json()
    r = await client.post(f"{BASE}/agents/bright_smile_dental/simulate", json={"mode": "chat"})
    assert r.status_code == 400 and "does not run in chat" in r.json()["errors"][0]
    assert "screen" not in voice_only or not voice_only["screen"]
    r = await client.post(f"{BASE}/agents/bright_smile_dental/simulate", json={"mode": "screen"})
    assert "has no screen" in " ".join(r.json()["errors"])
    r = await client.post(f"{BASE}/agents/{AGENT}/simulate", json={"runs": 999})
    assert "runs must be" in r.json()["errors"][0]
    r = await client.post(f"{BASE}/agents/{AGENT}/simulate", json={"tests": ["no_such_test"]})
    assert "no tests to run" in r.json()["errors"][0]


async def test_a_draft_steps_components_can_be_previewed_without_saving(client):
    doc = await agent(client)
    shown = (await client.post(f"{BASE}/preview/ask_visit", json=doc)).json()["components"]
    assert [p["id"] for p in shown] == ["visit", "day"] and all(p["activity"] for p in shown)
    doc["nodes"][next(i for i, n in enumerate(doc["nodes"]) if n["id"] == "ask_visit")]["components"][0]["options"] = ["only one"]
    shown = (await client.post(f"{BASE}/preview/ask_visit", json=doc)).json()["components"]
    assert shown[0]["notes"] == ["It offers only one choice."]
    assert (await client.post(f"{BASE}/preview/ask_visit", json=["not an agent"])).status_code == 400


async def test_the_agent_list_carries_each_agents_latest_test_result(client, monkeypatch):
    class Runs:
        def latest_run(self, agent_id):
            return {"passed": 11, "conversations": 12, "pass_rate": 0.917, "status": "done"} if agent_id == AGENT else None
    monkeypatch.setattr(builder_api, "default_suite", Runs)
    rows = {r["id"]: r for r in (await client.get(f"{BASE}/agents")).json()["agents"]}
    assert rows[AGENT]["latest_run"]["passed"] == 11
    assert all(r["latest_run"] is None for k, r in rows.items() if k != AGENT)
