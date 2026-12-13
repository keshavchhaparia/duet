"""The assistant's test-suite and website tools (assistant/suite_tools.py): it can write, generate and run test
sets, set the never-allowed list, read runs and their conversations, and embed the agent on a website."""

import json

import pytest

from duet.flows.assistant.config import AssistantConfig
from duet.flows.assistant.session import Sessions
from duet.flows.assistant.tools import Toolbox
from duet.flows.suite import library
from tests.test_flows_suite import AGENT, FakeJudges, agents, make_suite  # noqa: F401 (agents is a fixture)

CASE = {"id": "ana_books", "title": "Ana books a cleaning", "caller": "You are Ana. Book a cleaning.",
        "facts": {"name": "Ana"}, "expect": {"outcome": "booked"}, "criteria": {"success": ["books a cleaning"]}}


@pytest.fixture
def box(tmp_path, agents):  # noqa: F811
    library.use_suite(make_suite(agents, judges=FakeJudges(cases={"happy": [
        {"title": "Book", "caller": "You are Ana. Book a cleaning.", "facts": {"name": "Ana"},
         "expect": {"outcome": "booked"}, "criteria": {"success": ["books"]}}]})))
    s = Sessions(tmp_path).new(AGENT, agents.get(AGENT), is_new=False)
    yield Toolbox(s, agents, AssistantConfig(run_wait_s=30, run_poll_s=0.05))
    library.use_suite(None)


def out(text: str):
    return json.loads(text)


def test_the_suite_and_website_tools_are_model_tools():
    assert {"generate_tests", "save_test_set", "start_test_run", "read_test_run", "add_website"} <= set(Toolbox.TOOLS)
    for name in Toolbox.TOOLS:
        assert getattr(Toolbox, name).__doc__, f"{name} needs a docstring: it is what the model reads"


async def test_it_writes_a_set_then_adds_to_it_and_reads_its_coverage(box):
    saved = out(await box.save_test_set([CASE], name="By hand"))
    assert saved["saved"] == 1 and saved["version"] == 1
    again = out(await box.save_test_set([{**CASE, "id": "ana_again"}], set_id=saved["set_id"]))
    assert again["saved"] == 2 and again["version"] == 2, "added to the set's cases, as a new version"
    read = out(await box.read_test_set(saved["set_id"]))
    assert [c["id"] for c in read["cases"]] == ["ana_books", "ana_again"] and read["coverage"]
    listed = out(await box.list_test_sets())
    assert saved["set_id"] in [s["id"] for s in listed["sets"]]
    bad = out(await box.save_test_set([{**CASE, "id": "x", "expect": {"outcome": "nowhere"}}], name="Bad"))
    assert "nowhere" in bad["error"], "code's problems come back to fix"


async def test_it_generates_cases_and_keeps_the_valid_ones(box):
    made = out(await box.generate_tests(kinds=["happy"], name="Happy paths"))
    assert made["saved"] >= 1 and made["set_id"]
    assert box.session.events[-1]["type"] == "tests_saved", "the builder reloads its Tests drawer"


async def test_it_runs_a_set_and_reads_the_results_and_a_conversation(box):
    set_id = out(await box.save_test_set([CASE], name="Run me"))["set_id"]
    assert out(await box.set_never_allowed(["invents a price", " "]))["never_allowed"] == ["invents a price"]
    started = out(await box.start_test_run(set_ids=[set_id], modes=["chat"]))
    run = out(await box.read_test_run(started["run_id"]))
    assert run["status"] == "done" and run["done"] == started["total"]
    convo = out(await box.read_test_conversation(started["run_id"], 0))
    assert "<untrusted" in convo["transcript"], "a simulated conversation is data, not instructions"


async def test_it_embeds_the_agent_on_a_website_it_was_given(box):
    assert "http" in out(await box.add_website("Docs", ["docs.example.com"]))["error"]
    site = out(await box.add_website("Docs", ["https://docs.example.com"]))
    assert site["origins"] == ["https://docs.example.com"] and site["key"] in site["script_tag"]
    assert [s["key"] for s in out(await box.list_websites())] == [site["key"]]


async def test_a_new_agent_has_no_suite_until_it_is_saved(tmp_path, agents):  # noqa: F811
    s = Sessions(tmp_path).new("brand_new", {}, is_new=True)
    box = Toolbox(s, agents, AssistantConfig())
    assert "not saved yet" in await box.start_test_run()
    assert "not saved yet" in await box.add_website("Docs", ["https://docs.example.com"])


async def test_a_test_run_saves_the_proposed_changes_first_so_it_tests_them(tmp_path, agents):  # noqa: F811
    """A fix-and-rerun loop in one turn: before, the run tested the version before the turn's edits."""
    from duet.flows.assistant.service import AssistantService
    library.use_suite(make_suite(agents))
    try:
        service = AssistantService(AssistantConfig(sessions_dir=tmp_path, run_wait_s=30, run_poll_s=0.05))
        s = Sessions(tmp_path).new(AGENT, agents.get(AGENT), is_new=False)
        box = Toolbox(s, agents, service.config, save=lambda: service.apply(agents, s))
        set_id = out(await box.save_test_set([CASE], name="Run me"))["set_id"]
        before = len(agents.versions(AGENT))

        broken = {"op": "upsert", "kind": "node", "why": "x", "item": {"id": "orphan", "type": "conversation", "name": "O"}}
        await box.propose([broken])
        refused = out(await box.start_test_run(set_ids=[set_id], modes=["chat"]))
        assert "do not pass check" in refused["error"] and len(agents.versions(AGENT)) == before
        await box.withdraw([0])

        note = {"op": "upsert", "kind": "variable", "why": "remember it",
                "item": {"id": "wants_reminder", "description": "whether they want a reminder", "type": "boolean"}}
        await box.propose([note])
        started = out(await box.start_test_run(set_ids=[set_id], modes=["chat"]))
        assert started["tests_version"] and len(agents.versions(AGENT)) == before + 1 and s.ops == []
        assert any(v["id"] == "wants_reminder" for v in agents.get(AGENT)["variables"])
        assert out(await box.read_test_run(started["run_id"]))["status"] == "done"
    finally:
        library.use_suite(None)
