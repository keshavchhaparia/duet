"""The flow builder's assistant (duet/flows/assistant) without its model: the edit operations, the linter,
sessions, auto-apply with versions, the tools, the router and the skills library. A scripted runner stands
in for the model and a scripted simulator for the harness, so nothing here needs the optional dependencies
or the network."""

import asyncio
import copy
import json

import httpx
import pytest
import yaml
from fastapi import FastAPI

from duet.flows import builder_api
from duet.flows.assistant import api as assistant_api
from duet.flows.assistant.config import AssistantConfig
from duet.flows.assistant.lint import lint
from duet.flows.assistant.ops import CODE_REFUSED, FIELDS, apply_ops, blank_agent, touched_nodes
from duet.flows.assistant.service import AssistantService, Refused
from duet.flows.assistant.session import Sessions, fingerprint
from duet.flows.assistant.tools import Toolbox, mock_only
from duet.flows.flow_config import DEFAULTS, validate, with_defaults

AGENT = "bright_smile_dental"
BASE = "/api/flows/builder/assistant"

SMALL = {
    "id": "demo", "name": "Demo", "global_prompt": "Be kind.", "start_node_id": "greet",
    "variables": [{"id": "email", "description": "email", "question": "Your email?", "confirm": True}],
    "tools": [], "tests": [], "knowledge_bases": [{"id": "faq", "title": "FAQ", "text": "hours 9-5"}],
    "knowledge_base_ids": ["faq"],
    "nodes": [
        {"id": "greet", "type": "conversation", "name": "Greet", "position": {"x": 0, "y": 0},
         "instruction": {"type": "static_text", "text": "Hi"}, "always_edge": {"to": "ask"}},
        {"id": "ask", "type": "conversation", "name": "Ask", "position": {"x": 400, "y": 0},
         "instruction": {"type": "prompt", "text": "Ask for the email"}, "collects": ["email"],
         "edges": [{"id": "ask_e1", "to": "bye", "condition": {"type": "prompt", "text": "email confirmed"}}]},
        {"id": "bye", "type": "end", "name": "Bye", "position": {"x": 800, "y": 0}, "say": "Bye"},
    ],
}
REMINDER_OPS = [
    {"op": "upsert", "kind": "variable", "why": "remember the answer",
     "item": {"id": "wants_reminder", "description": "whether they want a reminder text", "type": "boolean"}},
    {"op": "set", "field": "chat_style", "value": "Short written replies.", "why": "terser chat"},
]


# ---- the edit operations ---------------------------------------------------------------------------

def test_apply_leaves_the_base_alone_and_reports_each_change():
    agent, changes = apply_ops(SMALL, [
        {"op": "set", "field": "channels", "value": ["voice", "chat"], "why": "chat too"},
        {"op": "upsert", "kind": "node", "item": {"id": "ask", "name": "Ask for email"}, "why": "clearer name"},
        {"op": "upsert", "kind": "node", "item": {"id": "human", "type": "transfer", "name": "Human", "say": "One moment",
                                                  "destination": "+15550000"}, "why": "reach a person"},
        {"op": "add_edge", "node": "ask", "edge": {"to": "human", "condition": {"type": "prompt", "text": "wants a person"}},
         "why": "route to a person"},
    ])
    assert agent["channels"] == ["voice", "chat"] and "channels" not in SMALL
    ask = next(n for n in agent["nodes"] if n["id"] == "ask")
    assert ask["name"] == "Ask for email" and [e["id"] for e in ask["edges"]] == ["ask_e1", "ask_e2"]
    assert next(n for n in agent["nodes"] if n["id"] == "human")["position"]["x"] > 800
    assert [c["error"] for c in changes] == [None] * 4
    assert changes[1]["before"]["name"] == "Ask" and changes[2]["before"] is None
    assert touched_nodes(changes) == ["ask", "human"]
    assert validate(with_defaults(agent)) == []


def test_every_engine_default_is_a_settable_field():
    assert {"chat_style", "channels", "screen", "rules", "knowledge_lookup", "name", "global_prompt"} <= set(FIELDS)
    assert not {"nodes", "variables", "tools", "tests", "knowledge_bases", "id"} & set(FIELDS)
    assert set(DEFAULTS["flow"]) - {"variables", "tools", "tests", "knowledge_bases"} <= set(FIELDS)


def test_a_bad_op_changes_nothing_and_says_why():
    agent, changes = apply_ops(SMALL, [
        {"op": "remove", "kind": "node", "id": "nope"},
        {"op": "set", "field": "nodes", "value": []},
        {"op": "set", "field": "id", "value": "other_agent"},
        {"op": "upsert", "kind": "widget", "item": {"id": "x"}},
        {"op": "explode"},
        "not an op",
    ])
    assert agent == SMALL
    assert all(c["error"] for c in changes)


def test_removing_a_node_takes_the_transitions_into_it():
    agent, _ = apply_ops(SMALL, [{"op": "remove", "kind": "node", "id": "ask", "why": "x"}])
    greet = next(n for n in agent["nodes"] if n["id"] == "greet")
    assert greet["always_edge"] is None


def test_channel_overrides_must_have_the_engines_shape():
    # A live build once wrote "chat": {"instruction": "Hi ..."}, which passed validation and broke at run time.
    _, changes = apply_ops(SMALL, [
        {"op": "upsert", "kind": "node", "item": {"id": "ask", "chat": {"instruction": "Hi there"}}},
        {"op": "upsert", "kind": "node", "item": {"id": "ask", "voice": "Hi there"}},
        {"op": "upsert", "kind": "node", "item": {"id": "ask", "chat": {"instruction": {"type": "static_text",
                                                                                        "text": "Hi there"}}}},
        {"op": "upsert", "kind": "node", "item": {"id": "bye", "chat": {"say": "Bye for now"}}},
    ])
    errors = [c["error"] for c in changes]
    assert "chat.instruction" in errors[0] and '"voice" must be an object' in errors[1]
    assert errors[2:] == [None, None]


def test_the_assistant_cannot_write_code():
    with_code = copy.deepcopy(SMALL)
    with_code["nodes"].append({"id": "calc", "type": "code", "code": "result = {}", "edges": [], "else_edge": {"to": "bye"}})
    _, changes = apply_ops(with_code, [
        {"op": "upsert", "kind": "node", "item": {"id": "new_code", "type": "code", "code": "import os"}},
        {"op": "upsert", "kind": "node", "item": {"id": "calc", "code": "import os"}},
        {"op": "upsert", "kind": "node", "item": {"id": "ask", "type": "code"}},
    ])
    assert [c["error"] for c in changes] == [CODE_REFUSED] * 3
    # Wiring up a code node a person wrote is fine.
    agent, changes = apply_ops(with_code, [{"op": "upsert", "kind": "node", "item": {"id": "calc", "name": "Total"}},
                                           {"op": "upsert", "kind": "node", "item": {"id": "calc", "code": "result = {}"}}])
    assert [c["error"] for c in changes] == [None, None]


# ---- the linter -----------------------------------------------------------------------------------

def test_lint_finds_design_problems_the_validator_allows():
    agent = copy.deepcopy(SMALL)
    agent["channels"], agent["screen"] = ["voice"], True
    agent["tools"] = [{"id": "book", "description": "book", "url": "https://example.invalid/replace-me/book"}]
    agent["nodes"][1]["components"] = [{"id": "c1", "type": "buttons", "fills": ["email"], "options": ["a"], "on": "chat"}]
    agent["nodes"][1]["edges"].append({"id": "ask_e2", "to": "dead_end", "condition": {"type": "prompt", "text": "x"}})
    agent["nodes"].append({"id": "dead_end", "type": "conversation", "name": "Dead end"})
    found = lint(agent)
    assert any("dead_end has no way out" in f for f in found)
    assert any("Tool book is defined but no node uses it" in f for f in found)
    assert any("Tool book has no mock" in f for f in found)
    assert any("component c1 is shown chat" in f for f in found)
    assert any("no component is shown on it" in f for f in found)
    assert any("no tests" in f for f in found)


def test_lint_names_a_transfer_or_tool_left_to_the_models_judgement():
    def agent(condition_type: str, text: str = "", to: str = "sales") -> dict:
        cond = {"type": condition_type, "text": text} if condition_type == "prompt" else \
            {"type": "equation", "match": "all", "rules": [["ok", "==", "yes"]]}
        return {"tools": [{"id": "find_owner"}], "nodes": [
            {"id": "ask", "type": "conversation", "edges": [{"to": to, "condition": cond}]},
            {"id": "sales", "type": "transfer"}, {"id": "next", "type": "conversation"}]}

    judged = lint(agent("prompt", "the caller said yes to being put through"))
    assert any("ask transfers to sales when the model judges" in f for f in judged)
    assert not [f for f in lint(agent("equation")) if "model judges" in f]
    named = lint(agent("prompt", "find_owner has run", to="next"))
    assert any("names the tool find_owner" in f for f in named)
    assert not [f for f in lint(agent("prompt", "the caller is happy", to="next")) if "model judges" in f or "names the tool" in f]


def test_lint_lets_a_step_hand_over_to_a_person_anyone_can_ask_for_anyway():
    def judged(**transfer) -> list[str]:
        return [f for f in lint({"nodes": [
            {"id": "ask", "type": "conversation", "edges": [{"to": "desk", "condition": {"type": "prompt", "text": "they have no number"}}]},
            {"id": "desk", "type": "transfer", **transfer}]}) if "model judges" in f]
    assert judged() and not judged(**{"global": {"condition": "they ask for a person"}})


def test_lint_does_not_take_an_ordinary_word_for_a_tool():
    def named(tool: str, text: str) -> list[str]:
        return [f for f in lint({"tools": [{"id": tool}], "nodes": [
            {"id": "ask", "type": "conversation", "edges": [{"to": "next", "condition": {"type": "prompt", "text": text}}]},
            {"id": "next", "type": "conversation"}]}) if "names the tool" in f]
    assert not named("cancel", "they want to cancel") and not named("find_order", "find_orders is a word here")
    assert named("find_order", "find_order has run")


def test_lint_names_the_endings_of_one_step_together():
    cut = [f for f in lint({"nodes": [{"id": "book", "type": "function", "edges": [{"to": "a"}, {"to": "b"}]},
                                      {"id": "a", "type": "end"}, {"id": "b", "type": "end"}]}) if "cut off" in f]
    assert len(cut) == 1 and "a, b" in cut[0]


def test_lint_names_an_ending_a_step_goes_to_by_its_else_edge():
    def cut(**book) -> list[str]:
        return [f for f in lint({"nodes": [{"id": "book", "type": "function", **book}, {"id": "a", "type": "end"},
                                           {"id": "more", "type": "conversation"}]}) if "cut off" in f]
    assert cut(else_edge={"to": "a"}) and not cut(edges=[{"to": "more"}], else_edge={"to": "a"})


def test_lint_names_a_read_back_asked_for_before_the_check():
    def findings(text, to="check", confirm=False):
        return [f for f in lint({"variables": [{"id": "email", "confirm": confirm}], "nodes": [
            {"id": "ask", "type": "conversation", "collects": ["email"], "else_edge": {"to": to},
             "instruction": {"type": "prompt", "text": text}},
            {"id": "check", "type": "code"}, {"id": "next", "type": "conversation"}]}) if "read a detail back" in f]

    assert findings("Ask for the email and read it back letter by letter.")
    assert not findings("Ask for the email. Don't read it back here.")
    assert not findings("Ask for the email and read it back.", to="next")
    assert not findings("Ask for the email and read it back.", confirm=True)  # held here until confirmed
    assert not findings("Ask for the email.")


def test_lint_reads_a_half_built_draft_without_failing():
    assert lint(blank_agent("x", "X")) == ["The agent has no nodes yet."]
    assert lint({"nodes": [{"id": "a", "edges": [None, {"condition": None}]}, "junk"], "tools": [None]})


def test_a_seeded_agent_with_mocks_lints_clean_of_mock_findings():
    from duet.flows.store import default_store
    found = lint(default_store().get(AGENT))
    assert not any("no mock" in f for f in found)


# ---- sessions, auto-apply and catching up ---------------------------------------------------------

def scripted_runner(steps):
    """A runner that calls the toolbox as a model would: each step is (tool name, kwargs)."""

    async def run(session, box, message):
        session.emit("text", delta=f"Working on: {message[:40]}")
        for name, kwargs in steps:
            session.emit("tool", name=name, args=json.dumps(kwargs))
            result = await getattr(box, name)(**kwargs)
            session.emit("tool_result", name=name, preview=str(result)[:80])
        session.emit("text", delta="Done.")
    return run


def service_with(tmp_path, steps=(), simulator=None):
    config = AssistantConfig(sessions_dir=tmp_path / "sessions")
    kwargs = {"simulator": simulator} if simulator else {}
    return AssistantService(config, runner=scripted_runner(list(steps)), **kwargs)


async def finish(service, store, session, text="add a reminder question"):
    service.turn(store, session, text)
    await session.task if session.task else None
    return [e["type"] for e in session.events]


async def test_a_clean_draft_is_saved_as_a_version_with_an_undo_point(tmp_path, flow_agents_in_memory):
    store = flow_agents_in_memory
    service = service_with(tmp_path, [("propose", {"ops": REMINDER_OPS})])
    s = service.start(store, AGENT)
    before = next(v["id"] for v in store.versions(AGENT) if v["current"])
    types = await finish(service, store, s)
    assert types[0] == "user" and "draft" in types and types[-1] == "done"
    applied = next(e for e in s.events if e["type"] == "applied")
    assert applied["undo_to"] == before and applied["version"] != before and not applied["created"]
    assert [c["label"] for c in applied["changes"]] == ["Add variable 'wants_reminder'", "Set chat_style"]
    saved = store.get(AGENT)
    assert saved["chat_style"] == "Short written replies." and any(v["id"] == "wants_reminder" for v in saved["variables"])
    assert s.ops == [] and s.base_fingerprint == fingerprint(saved)
    # Undo is the builder's revert to the version before.
    store.revert(AGENT, applied["undo_to"])
    assert "chat_style" not in store.get(AGENT)


async def test_a_draft_with_errors_is_not_saved_and_stays_for_the_next_turn(tmp_path, flow_agents_in_memory):
    store = flow_agents_in_memory
    broken = [{"op": "upsert", "kind": "node", "why": "x",
               "item": {"id": "orphan", "type": "conversation", "name": "Orphan"}}]
    service = service_with(tmp_path, [("propose", {"ops": broken})])
    s = service.start(store, AGENT)
    before = store.versions(AGENT)
    await finish(service, store, s)
    not_applied = next(e for e in s.events if e["type"] == "not_applied")
    assert any("orphan" in err for err in not_applied["errors"])
    assert store.versions(AGENT) == before and len(s.ops) == 1


async def test_a_turn_catches_up_with_a_save_made_in_the_builder(tmp_path, flow_agents_in_memory):
    store = flow_agents_in_memory
    service = service_with(tmp_path, [("propose", {"ops": REMINDER_OPS})])
    s = service.start(store, AGENT)
    edited = store.get(AGENT)
    edited["name"] = "Renamed in the builder"
    store.save(AGENT, edited, "saved in the builder")
    await finish(service, store, s)
    saved = store.get(AGENT)
    assert saved["name"] == "Renamed in the builder" and saved["chat_style"] == "Short written replies."
    assert any(e["type"] == "status" and "latest saved" in e["text"] for e in s.events)


async def test_a_save_in_the_builder_during_a_turn_holds_the_draft_back(tmp_path, flow_agents_in_memory):
    store = flow_agents_in_memory

    async def run(session, box, message):
        await box.propose(REMINDER_OPS)
        edited = store.get(AGENT)
        edited["name"] = "Saved meanwhile"
        store.save(AGENT, edited, "saved in the builder")

    service = AssistantService(AssistantConfig(sessions_dir=tmp_path), runner=run)
    s = service.start(store, AGENT)
    await finish(service, store, s)
    assert any(e["type"] == "not_applied" and "while the assistant worked" in e["errors"][0] for e in s.events)
    assert store.get(AGENT)["name"] == "Saved meanwhile" and len(s.ops) == 2


async def test_a_new_agent_is_created_by_its_first_save(tmp_path, flow_agents_in_memory):
    store = flow_agents_in_memory
    nodes = [{"id": "hello", "type": "conversation", "name": "Hello",
              "instruction": {"type": "prompt", "text": "Greet them and help."},
              "edges": [{"to": "bye", "condition": {"type": "prompt", "text": "done"}}]},
             {"id": "bye", "type": "end", "name": "Bye", "say": "Goodbye."}]
    ops = [{"op": "set", "field": "global_prompt", "value": "You help callers.", "why": "who it is"},
           *({"op": "upsert", "kind": "node", "item": n, "why": "step"} for n in nodes),
           {"op": "set", "field": "start_node_id", "value": "hello", "why": "start"}]
    service = service_with(tmp_path, [("propose", {"ops": ops}), ("check", {})])
    s = service.start(store, new={"id": "plumbing_desk", "name": "Plumbing desk"})
    assert not store.exists("plumbing_desk")
    await finish(service, store, s, "build a plumbing desk")
    applied = next(e for e in s.events if e["type"] == "applied")
    assert applied["created"] and applied["undo_to"] is None
    assert store.get("plumbing_desk")["name"] == "Plumbing desk" and not s.is_new
    with pytest.raises(Refused):
        service.start(store, new={"id": "plumbing_desk", "name": "Again"})


async def test_stop_cancels_a_running_turn_and_discard_drops_the_draft(tmp_path, flow_agents_in_memory):
    store = flow_agents_in_memory
    gate = asyncio.Event()

    async def slow(session, box, message):
        await box.propose(REMINDER_OPS)
        await gate.wait()

    service = AssistantService(AssistantConfig(sessions_dir=tmp_path), runner=slow)
    s = service.start(store, AGENT)
    service.turn(store, s, "go")
    await asyncio.sleep(0)
    with pytest.raises(Refused):
        service.turn(store, s, "again")
    task = s.task
    assert service.stop(s)
    await task   # the turn ends quietly: a stop is not an error of the server
    assert s.events[-1]["type"] == "error" and not s.busy and len(s.ops) == 2
    service.discard(s)
    assert s.ops == [] and s.events[-1]["type"] == "discarded"


def test_sessions_live_on_disk_one_file_each(tmp_path):
    sessions = Sessions(tmp_path)
    a = sessions.new("one", copy.deepcopy(SMALL), is_new=False)
    a.add_ops(REMINDER_OPS)
    a.emit("user", text="hello")
    a.save()
    sessions.new("two", copy.deepcopy(SMALL), is_new=False)
    again = Sessions(tmp_path)
    loaded = again.get(a.id)
    assert loaded.ops == REMINDER_OPS and loaded.events[0]["text"] == "hello"
    # Its turn never ended (the server stopped mid-turn): read again, it ends, so the drawer stops waiting.
    assert loaded.events[-1]["type"] == "error" and "restarted" in loaded.events[-1]["text"]
    assert len(Sessions(tmp_path).get(a.id).events) == len(loaded.events), "ended once, not on every read"
    assert [x["session"] for x in again.for_agent("one")] == [a.id]
    assert again.get("../etc") is None and again.get("missing") is None


# ---- tools -----------------------------------------------------------------------------------------

async def test_a_malformed_draft_gets_validator_errors_not_a_crash(tmp_path, flow_agents_in_memory):
    # A plain-string condition is a natural slip for a model; lint used to fail on it mid-propose.
    store = flow_agents_in_memory
    s = Sessions(tmp_path).new(AGENT, store.get(AGENT), is_new=False)
    box = Toolbox(s, store, AssistantConfig())
    result = json.loads(await box.propose([{"op": "add_edge", "node": "greet",
                                            "edge": {"to": "greet", "condition": "they want a person"}}]))
    assert result["errors"] and result["lint"] == []


async def test_read_tools_show_the_draft_and_mark_untrusted_text(tmp_path, flow_agents_in_memory):
    store = flow_agents_in_memory
    s = Sessions(tmp_path).new(AGENT, store.get(AGENT), is_new=False)
    box = Toolbox(s, store, AssistantConfig(kb_read_chars=20))
    await box.propose(REMINDER_OPS)
    overview = json.loads(await box.read_agent())
    assert any(v["id"] == "wants_reminder" for v in overview["variables"])
    assert {"id", "type", "goes_to"} <= set(overview["nodes"][0])
    assert json.loads(await box.read_node("greet"))["id"] == "greet"
    kb = overview["knowledge_bases"][0]["id"]
    text = await box.read_knowledge(kb)
    assert text.startswith("<untrusted") and "more characters" in text
    assert "rules" in json.loads(await box.read_defaults())["flow"]
    assert json.loads(await box.check())["errors"] == []


async def test_simulate_runs_the_draft_in_each_channel_and_keeps_the_rows(tmp_path, flow_agents_in_memory):
    store = flow_agents_in_memory
    seen = {}

    async def simulator(agent, modes, runs, tests, on_result):
        seen.update(agent=agent, modes=modes, runs=runs, tests=tests)
        rows = []
        for t in agent["tests"][:2]:
            row = {"test": t["id"], "mode": modes[0], "run": 0, "pass": t is agent["tests"][0],
                   "checks": {"outcome": True, "value:caller_name": False}, "outcome": "booked",
                   "entered": ["greet", "greet", "get_name"], "transcript": [{"role": "agent", "text": "Hi"}],
                   "judge": {"note": "kept an old name"}}
            on_result(row)
            rows.append(row)
        return rows

    s = Sessions(tmp_path).new(AGENT, store.get(AGENT), is_new=False)
    box = Toolbox(s, store, AssistantConfig(), simulator)
    await box.propose(REMINDER_OPS)
    result = json.loads(await box.simulate())
    assert seen["modes"] == ["voice"] and seen["runs"] == 1 and seen["tests"] is None
    assert any(v["id"] == "wants_reminder" for v in seen["agent"]["variables"])   # the draft, not the saved agent
    assert result["passed"] == "1/2" and result["runs"][1]["failed"] == ["value:caller_name"]
    assert result["runs"][0]["path"] == ["greet", "get_name"] and "<untrusted" in result["runs"][0]["transcript"]
    assert [e["type"] for e in s.events if e["type"] in ("status", "simulated")][-1] == "simulated"
    listed = json.loads(await box.list_simulations())
    assert listed[0] == {"ref": "assistant", "passed": "1/2"}
    detail = json.loads(await box.read_simulation("assistant", test=result["runs"][1]["test"]))
    assert detail[0]["judge_note"] == "kept an old name" and "transcript" in detail[0]
    assert "no simulation" in await box.read_simulation("run:../../etc/passwd")


async def test_simulate_refuses_what_cannot_run(tmp_path, flow_agents_in_memory):
    store = flow_agents_in_memory
    s = Sessions(tmp_path).new(AGENT, store.get(AGENT), is_new=False)
    box = Toolbox(s, store, AssistantConfig())
    assert "error" in json.loads(await box.simulate(modes=["chat"]))      # a voice-only agent
    assert "expect_outcome" in await box.simulate(caller="You want a cleaning.")
    await box.propose([{"op": "set", "field": "start_node_id", "value": "nowhere", "why": "break it"}])
    assert "fix them" in json.loads(await box.simulate())["error"]


async def test_simulated_tools_answer_only_from_mocks():
    no_mock = {"id": "live", "url": "https://example.invalid/replace-me/live"}
    assert "never call a real url" in (await mock_only(no_mock, {}))["error"]
    mocked = {"id": "book", "url": "https://example.invalid/x", "mock": {"cases": [{"when": {"day": "sat"}, "reply": {"ok": False}}],
                                                                       "default": {"ok": True}}}
    assert await mock_only(mocked, {"day": "Saturday"}) == {"ok": False}
    assert await mock_only(mocked, {"day": "Monday"}) == {"ok": True}


# ---- the router --------------------------------------------------------------------------------------

@pytest.fixture
async def client(tmp_path, monkeypatch):
    service = service_with(tmp_path, [("read_agent", {}), ("propose", {"ops": REMINDER_OPS}),
                                      ("show_on_canvas", {"node_ids": ["greet"], "note": "here"})])
    app = FastAPI()
    app.include_router(builder_api.router)
    app.include_router(assistant_api.router)
    app.dependency_overrides[assistant_api.get_service] = lambda: service
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        c.service = service
        yield c


async def events(client, sid, after=-1):
    r = await client.get(f"{BASE}/sessions/{sid}/events", params={"after": after, "follow": "false"})
    assert r.headers["content-type"].startswith("text/event-stream")
    return [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ")]


async def test_a_turn_through_the_router_streams_its_steps_and_saves(client):
    assert (await client.get(f"{BASE}/status")).json()["available"] is True
    sid = (await client.post(f"{BASE}/sessions", json={"agent_id": AGENT})).json()["session"]
    assert (await client.post(f"{BASE}/sessions/{sid}/turns", json={"text": "add a reminder", "screen": {"selected": None}})).json() == {"started": True}
    await client.service.sessions.get(sid).task
    got = await events(client, sid)
    types = [e["type"] for e in got]
    assert types[0] == "user" and got[0]["text"] == "add a reminder"
    assert {"text", "tool", "tool_result", "draft", "ui", "applied"} <= set(types) and types[-1] == "done"
    assert [e["seq"] for e in await events(client, sid, after=2)] == list(range(3, len(got)))
    applied = next(e for e in got if e["type"] == "applied")
    versions = (await client.get(f"/api/flows/builder/agents/{AGENT}/versions")).json()["versions"]
    assert versions[0]["id"] == applied["version"] and versions[0]["note"].startswith("assistant: ")
    # Undo through the builder's own route.
    assert (await client.post(f"/api/flows/builder/agents/{AGENT}/revert/{applied['undo_to']}")).status_code == 200
    review = (await client.get(f"{BASE}/sessions/{sid}")).json()
    assert review["agent_id"] == AGENT and review["changes"] == [] and review["busy"] is False
    listed = (await client.get(f"{BASE}/sessions", params={"agent": AGENT})).json()["sessions"]
    assert listed[0]["session"] == sid and listed[0]["turns"] == 1


async def test_the_router_refuses_bad_requests(client):
    assert (await client.post(f"{BASE}/sessions", json={"agent_id": "Bad-Id"})).status_code == 400
    assert (await client.post(f"{BASE}/sessions", json={"agent_id": "nobody"})).status_code == 404
    assert (await client.post(f"{BASE}/sessions", json={"new": {"id": AGENT, "name": "x"}})).status_code == 409
    assert (await client.get(f"{BASE}/sessions/nosuchsession")).status_code == 404
    sid = (await client.post(f"{BASE}/sessions", json={"agent_id": AGENT})).json()["session"]
    assert (await client.post(f"{BASE}/sessions/{sid}/turns", json={"text": "  "})).status_code == 409
    assert (await client.post(f"{BASE}/sessions/{sid}/turns", content=b"not json")).status_code == 400
    assert (await client.post(f"{BASE}/sessions/{sid}/stop")).json() == {"stopped": False}
    assert (await client.post(f"{BASE}/sessions/{sid}/discard")).json() == {"discarded": True}


async def test_without_the_optional_dependencies_the_router_says_how_to_enable_it(tmp_path, monkeypatch):
    service = AssistantService(AssistantConfig(sessions_dir=tmp_path))   # no runner given: the real one
    monkeypatch.setattr(assistant_api, "available", lambda: False)
    app = FastAPI()
    app.include_router(assistant_api.router)
    app.dependency_overrides[assistant_api.get_service] = lambda: service
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        state = (await c.get(f"{BASE}/status")).json()
        assert state["available"] is False and "uv sync --extra assistant" in state["hint"]
        sid = (await c.post(f"{BASE}/sessions", json={"agent_id": AGENT})).json()["session"]
        r = await c.post(f"{BASE}/sessions/{sid}/turns", json={"text": "hello"})
        assert r.status_code == 503 and "uv sync --extra assistant" in r.json()["detail"]


async def test_without_a_key_the_status_names_it(tmp_path, monkeypatch):
    service = AssistantService(AssistantConfig(sessions_dir=tmp_path, model="openai:gpt-5.4"))
    monkeypatch.setattr(assistant_api, "available", lambda: True)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    state = assistant_api._status(service)
    assert not state["available"] and "OPENAI_API_KEY" in state["hint"]


# ---- the skills library and the prompt ------------------------------------------------------------------

SKILLS = sorted(AssistantConfig().skills_dir.glob("*/SKILL.md"))


def front_matter(path):
    text = path.read_text()
    assert text.startswith("---\n"), path
    head, _, body = text[4:].partition("\n---\n")
    return yaml.safe_load(head), body


def test_there_are_skills_for_duet():
    names = {p.parent.name for p in SKILLS}
    assert len(names) >= 14
    assert {"turning-a-prompt-into-a-flow", "channels-and-components", "testing-and-simulation",
            "writing-test-cases", "running-the-test-suite", "websites-and-app-events"} <= names


@pytest.mark.parametrize("path", SKILLS, ids=lambda p: p.parent.name)
def test_each_skill_has_front_matter_naming_it(path):
    meta, body = front_matter(path)
    assert meta["name"] == path.parent.name
    assert 40 <= len(meta["description"]) <= 1024
    assert body.strip().startswith("# ")


def test_skills_name_only_tools_the_assistant_has():
    known = set(Toolbox.TOOLS)
    for path in SKILLS:
        for word in ("list_calls", "read_call"):
            assert word not in path.read_text(), (path, word)
    assert {"simulate", "read_simulation", "list_simulations", "propose", "check"} <= known


def test_the_system_prompt_has_its_placeholders():
    text = (AssistantConfig().skills_dir.parent / "prompts" / "system.md").read_text()
    assert "{placeholder_url}" in text and "{models}" in text and "{name}" in text


async def test_pilot_previews_a_steps_components_and_points_at_it(tmp_path, flow_agents_in_memory):
    store = flow_agents_in_memory
    s = Sessions(tmp_path).new("bright_smile_dental_mm", store.get("bright_smile_dental_mm"), is_new=False)
    box = Toolbox(s, store, AssistantConfig())
    text = await box.preview_components("offer_time")
    assert "buttons" in text and "note: Its choices come from {{available_slots}}" in text
    assert "no components" in await box.preview_components("greet")


async def test_a_question_to_the_person_reaches_the_page_with_short_answers_to_tap(tmp_path, flow_agents_in_memory):
    store = flow_agents_in_memory
    s = Sessions(tmp_path).new(AGENT, store.get(AGENT), is_new=False)
    box = Toolbox(s, store, AssistantConfig(ask_options=2, ask_option_chars=10))
    result = await box.ask_person(" How should I handle prices? ", ["Upload a price list", "  ", 7, "Skip", "Later"])
    event = next(e for e in s.events if e["type"] == "question")
    assert event["text"] == "How should I handle prices?"
    assert event["options"] == ["Upload a p", "Skip"]   # blanks and non-text dropped, cut to size, capped in number
    assert "end your turn" in result.lower()
    assert "ask_person" in Toolbox.ANYWHERE   # it works on the Pilot home too, before any agent exists


def test_a_detail_that_is_asked_for_and_goes_nowhere_is_found():
    from duet.flows.assistant.lint import lint
    step = {"id": "ask", "type": "conversation", "collects": ["size", "pet_hair"], "else_edge": {"to": "book"}}
    book = {"id": "book", "type": "function", "tool": "book", "args": {"size": "{{size}}", "extras": "Noted for the job."},
            "else_edge": {"to": "bye"}}
    agent = {"nodes": [step, book, {"id": "bye", "type": "end"}], "tools": [], "variables": [], "tests": [{"id": "t"}]}
    found = [f for f in lint(agent) if f.startswith("Detail ")]
    assert len(found) == 1 and found[0].startswith("Detail pet_hair is asked for") and "{{pet_hair}}" in found[0]
    book["args"]["extras"] = "Pet hair removal: {{pet_hair}}"
    assert not [f for f in lint(agent) if f.startswith("Detail ")]
