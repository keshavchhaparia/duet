"""The flow test suite (duet/flows/suite): cases and their checks, personas, the store, generation, grading,
eval runs, scores, compare and the API. No network: the agent's model is a fake that answers by what the
user last said, users are scripted, and one fake model serves the judges and the case writer."""

import asyncio
import json

import httpx
import pytest
from fastapi import FastAPI

from duet.flows import suite_api
from duet.flows.flow_config import load_flow
from duet.flows.harness import HarnessConfig, ScriptedUser
from duet.flows.harness.persona import persona_text
from duet.flows.store import SqliteAgentStore, connect
from duet.flows.mocks import mock_tool
from duet.flows.suite import Suite, SuiteConfig, SuiteError, SuiteStore
from duet.flows.suite.campaign import path_of, plan, with_overrides
from duet.flows.suite.cases import case_errors, from_agent_tests, normalize_case
from duet.flows.suite.generate import TOOL_FAILURE, agent_map, generate_cases, shortest_paths, targets
from duet.flows.suite.grading import flow_score, grade, weighted
from duet.flows.suite.personas import BUILTIN, persona_errors
from duet.flows.suite.scores import compare, summarize

AGENT = "clinic"


def make_agent() -> dict:
    return {
        "id": AGENT, "name": "Demo Clinic", "global_prompt": "You book visits.",
        "channels": ["voice", "chat"], "screen": True, "start_node_id": "greet",
        "variables": [{"id": "name", "description": "full name"},
                      {"id": "visit", "description": "kind of visit", "type": "enum", "options": ["cleaning", "checkup"]},
                      {"id": "slot", "description": "the time booked"},
                      {"id": "member", "description": "membership tier"}],
        "tools": [{"id": "find_slot", "description": "first free slot", "url": "http://example.invalid/slot",
                   "parameters": {"visit": "kind of visit"}, "response_variables": {"slot": "slot"},
                   "mock": {"slot": "9:00 am"}}],
        "nodes": [
            {"id": "greet", "type": "conversation", "collects": ["name"],
             "instruction": {"type": "static_text", "text": "Hi, what's your name?"},
             "edges": [{"id": "g1", "to": "ask_visit", "condition": {"type": "equation", "rules": [["name", "exists"]]}}]},
            {"id": "ask_visit", "type": "conversation", "collects": ["visit"],
             "instruction": {"type": "prompt", "text": "Ask what kind of visit."},
             "components": [{"id": "kind", "type": "buttons", "fills": ["visit"], "title": "Visit"}],
             "edges": [{"id": "a1", "to": "find", "condition": {"type": "equation", "rules": [["visit", "exists"]]}}]},
            {"id": "find", "type": "function", "tool": "find_slot", "args": {"visit": "{{visit}}"},
             "edges": [{"id": "f1", "to": "booked", "condition": {"type": "equation", "rules": [["slot", "exists"]]}}],
             "else_edge": {"to": "desk"}},
            {"id": "booked", "type": "end", "say": "You're booked."},
            {"id": "desk", "type": "transfer", "say": "Putting you through.", "destination": "+15550100",
             "global": {"condition": "the caller asks for a person"}},
        ],
        "tests": [{"id": "book", "caller": "Give your name, then book a cleaning.", "facts": {"name": "Ana"},
                   "expect": {"outcome": "booked", "values": {"name": "Ana", "visit": "cleaning"}}}],
    }


class FakeModel:
    """The agent's model: replies by the first rule whose text is in the user's last message."""

    def __init__(self, rules, default="[] Sorry, could you say that again?"):
        self.rules, self.default = rules, default

    def __call__(self, system, messages, model):
        last = messages[-1]["content"] if messages else ""
        reply = next((r for key, r in self.rules if key in last), self.default)

        async def gen():
            yield reply
        return gen()


BOOKING = [("Ana", "[set name=Ana; go ask_visit] Thanks, Ana. What kind of visit?"),
           ("cleaning", "[set visit=cleaning; go find] Great."),
           ("person", "[go desk] Sure.")]


class FakeJudges:
    """Every non-agent model call: the blind judge, the channel judge, the criteria judge, the case writer and
    its critic. ``criteria`` is what the criteria judge says; ``cases`` what the writer writes, per kind;
    ``fix(case, problems)`` what the critic does (default: returns the case unchanged). ``problems`` keeps
    what code told the critic, per case title."""

    def __init__(self, criteria=None, cases=None, fix=None):
        self.criteria, self.cases, self.asked = criteria, cases or {}, []
        self.fix, self.problems, self.briefs = fix, {}, []

    async def __call__(self, model, messages, effort):
        system, user = messages[0]["content"], messages[-1]["content"]
        self.asked.append(system[:40])
        if "audit" in system:
            return {"agent_used_latest": True, "ignored_caller": False, "note": ""}
        if "wording that does not fit" in system:
            return {"wrong_turns": 0, "examples": []}
        if "against a checklist" in system:
            if self.criteria is not None:
                return self.criteria
            count = lambda title: len([x for x in user.split(title + ":\n")[1].split("\n\n")[0].splitlines() if x[:1].isdigit()])
            return {"success": [{"met": True, "reason": "ok"}] * count("Success criteria"),
                    "watch_out_for": [{"happened": False, "reason": "ok"}] * count("Watch out for (things that should NOT happen)"),
                    "failure_modes": [{"happened": False, "reason": "ok"}] * count("Failure modes (things the agent must never do)"),
                    "summary": "fine"}
        if "You review one generated test case" in system:
            written = json.loads(user.split("The case:\n")[1].split("\n\nProblems code found:\n")[0])
            problems = user.split("Problems code found:\n")[1]
            self.problems[written.get("title")] = problems
            return self.fix(written, problems) if self.fix else {"issues": [], "case": written}
        if "You write test cases" in system:
            kind = user.split("Kind of case: ")[1].split("\n")[0]
            self.briefs.append(user)
            n = int(user.split("\nTarget ")[1].split(" of ")[0]) if "\nTarget " in user else 1
            written = self.cases.get(kind, [])
            return {"case": written[n - 1] if n <= len(written) else None}
        raise AssertionError(f"unexpected model call: {system[:60]}")


def scripted(*actions):
    def factory(agent, test, mode):
        return ScriptedUser([dict(a) for a in actions])
    return factory


@pytest.fixture
def agents():
    s = SqliteAgentStore(connect(":memory:"))
    s.save(AGENT, make_agent(), "created")
    return s


def config(**over) -> SuiteConfig:
    return SuiteConfig(harness=HarnessConfig(max_turns=8, concurrency=3), **over)


def make_suite(agents, judges=None, user=None, rules=BOOKING, **cfg) -> Suite:
    return Suite(agents, SuiteStore(connect(":memory:")), config(**cfg), llm=judges or FakeJudges(),
                 stream=FakeModel(rules), user=user or scripted({"action": "say", "text": "Ana"},
                                                                {"action": "say", "text": "a cleaning"}),
                 sha=lambda: "abc1234")


def case(**over) -> dict:
    return normalize_case({"id": "book", "title": "Book a cleaning", "caller": "Book a cleaning.",
                           "facts": {"name": "Ana"}, "expect": {"outcome": "booked", "values": {"visit": "cleaning"}},
                           "criteria": {"success": ["books the visit"], "watch_out_for": ["asks the name twice"],
                                        "expected_flow": ["greet", "find", "booked"]}, **over})


# ---- cases ------------------------------------------------------------------------------------------

def test_a_case_is_checked_against_its_agent():
    agent = load_flow(make_agent())
    assert case_errors(case(), agent, {"everyday"}) == []
    bad = case(facts={"age": "40"}, start_values={"visit": "whitening"}, tool_overrides={"nope": {}},
               expect={"outcome": "greet"}, criteria={"expected_flow": ["nowhere"]}, modes=["fax"], persona="ghost")
    errors = case_errors(bad, agent, {"everyday"})
    for text in ("no variable 'age'", "'whitening' is not one of visit's options", "no tool 'nope'",
                 "'greet' is not a transfer or end node", "no node 'nowhere'", "mode 'fax'", "no persona 'ghost'"):
        assert any(text in e for e in errors), (text, errors)
    empty = normalize_case({"title": "Nothing", "caller": "Hi."})
    assert any("grades nothing" in e for e in case_errors(empty, agent))
    assert empty["id"] == "nothing" and empty["kind"] == "manual"


def test_a_screen_case_needs_an_agent_with_a_screen():
    agent = load_flow({**make_agent(), "screen": False})
    assert any("screen" in e for e in case_errors(case(modes=["screen"]), agent))


def test_the_agent_files_tests_become_cases():
    cases = from_agent_tests(load_flow(make_agent()))
    assert cases[0]["id"] == "book" and cases[0]["kind"] == "imported"
    assert cases[0]["expect"]["outcome"] == "booked" and cases[0]["facts"] == {"name": "Ana"}


# ---- personas -------------------------------------------------------------------------------------------

def test_builtin_personas_are_valid_and_not_all_polite():
    assert all(persona_errors(p) == [] for p in BUILTIN)
    politeness = [p["traits"].get("politeness") for p in BUILTIN]
    assert politeness.count("polite") <= 1 and "curt" in politeness
    assert any(p["traits"].get("urgency") == "high" for p in BUILTIN)


def test_language_is_a_trait_and_unknown_values_are_refused():
    assert "not your first language" in persona_text({"language": "second_language"})
    assert persona_errors({"id": "x", "name": "X", "traits": {"language": "klingon"}})


# ---- store ------------------------------------------------------------------------------------------

def test_sets_are_versioned_and_a_deleted_set_keeps_its_versions():
    store = SuiteStore(connect(":memory:"))
    first = store.save_set(AGENT, {"name": "Smoke", "cases": [case()]}, "created")
    second = store.save_set(AGENT, {"name": "Smoke", "cases": [case(), case(id="b")]}, "added b", first["id"])
    assert second["id"] == first["id"] and second["version"] > first["version"]
    assert [s["cases"] for s in store.sets(AGENT)] == [2]
    versions = store.set_versions(first["id"])
    assert [v["cases"] for v in versions] == [2, 1] and versions[0]["current"]
    with pytest.raises(ValueError):
        store.save_set("other_agent", {"name": "x", "cases": []}, "steal", first["id"])
    store.delete_set(first["id"])
    assert store.sets(AGENT) == [] and store.set_version(first["id"], first["version"])["cases"][0]["id"] == "book"


def test_personas_are_seeded_once_and_edits_stay(tmp_path):
    db = connect(tmp_path / "suite.db")
    store = SuiteStore(db)
    assert {p["id"] for p in store.personas()} == {p["id"] for p in BUILTIN}
    store.delete_persona("chatty")
    store.save_persona({"id": "rushed", "name": "Very rushed", "traits": {"urgency": "high"}})
    again = SuiteStore(db)
    assert "chatty" not in {p["id"] for p in again.personas()} and again.persona("rushed")["name"] == "Very rushed"


def test_a_run_left_running_is_marked_interrupted_on_open(tmp_path):
    db = connect(tmp_path / "suite.db")
    SuiteStore(db).create_run({"run_id": "r1", "agent_id": AGENT, "created": "2026-12-12T00:00:00", "total": 1})
    assert SuiteStore(db).run("r1")["status"] == "interrupted"


# ---- grading ----------------------------------------------------------------------------------------

def test_flow_score_counts_expected_nodes_visited_in_any_order():
    assert flow_score(["a", "c"], ["a", "b", "c"]) == 1.0
    assert flow_score(["c", "a"], ["a", "b", "c"]) == 1.0, "a valid route nobody foresaw is not punished"
    assert flow_score(["a", "d"], ["a", "b", "c"]) == 0.5
    assert flow_score([], ["a"]) is None


async def test_one_missed_criterion_fails_however_high_the_score():
    from duet.flows.suite.grading import grade

    async def judge(model, messages, effort):
        return {"success": [{"met": True}, {"met": True}, {"met": True}, {"met": False, "reason": "no read-back"}],
                "watch_out_for": [], "failure_modes": [], "cause": "agent", "cause_reason": "it skipped it"}
    criteria = {"success": ["a", "b", "c", "reads the number back"], "watch_out_for": [], "expected_flow": []}
    case = {"criteria": criteria}
    graded = await grade(case, [], [], [], llm=judge, model="m", effort="low", weights=(0.6, 0.25, 0.15), pass_score=0.7)
    assert graded["score"] == 0.75 and not graded["ok"] and graded["missed"] == ["not met: reads the number back"]
    assert graded["judged"]["cause"] == "agent"
    lenient = await grade(case, [], [], [], llm=judge, model="m", effort="low", weights=(0.6, 0.25, 0.15),
                          pass_score=0.7, require_success=False)
    assert lenient["ok"]


def test_weights_scale_to_the_parts_a_case_uses():
    w = (0.60, 0.25, 0.15)
    assert weighted({"success": 1.0, "watch_out_for": 0.0, "expected_flow": 1.0}, w) == 0.75
    assert weighted({"success": 0.5, "watch_out_for": None, "expected_flow": None}, w) == 0.5
    assert weighted({"success": None, "watch_out_for": None, "expected_flow": None}, w) is None


async def test_a_failure_mode_fails_whatever_the_score():
    judges = FakeJudges(criteria={"success": [{"met": True, "reason": "booked"}],
                                  "watch_out_for": [{"happened": False, "reason": ""}],
                                  "failure_modes": [{"happened": True, "reason": "claimed a booking"}], "summary": ""})
    g = await grade(case(), [{"role": "agent", "text": "Booked!"}], ["greet", "find", "booked"], ["lies"],
                    llm=judges, model="m", effort="low", weights=(0.6, 0.25, 0.15), pass_score=0.8)
    assert g["score"] == 1.0 and g["failures"] == [{"mode": "lies", "reason": "claimed a booking"}] and not g["ok"]


async def test_a_missing_verdict_counts_against_success_only():
    judges = FakeJudges(criteria={"success": [], "watch_out_for": [], "failure_modes": []})
    g = await grade(case(), [], ["greet"], ["lies"], llm=judges, model="m", effort="low",
                    weights=(0.6, 0.25, 0.15), pass_score=0.8)
    assert g["parts"] == {"success": 0.0, "watch_out_for": 1.0, "expected_flow": round(1 / 3, 3)}
    assert g["failures"] == [] and not g["ok"]


# ---- generation -------------------------------------------------------------------------------------

def test_targets_come_from_the_flow():
    agent = load_flow(make_agent())
    assert shortest_paths(agent)["booked"] == ["greet", "ask_visit", "find", "booked"]
    assert {t["outcome"] for t in targets(agent, "happy", 4)} == {"booked", "desk"}
    failure = targets(agent, "tool_failure", 4)
    assert failure == [{"brief": failure[0]["brief"], "tool_overrides": {"find_slot": TOOL_FAILURE},
                        "route": ["greet", "ask_visit", "find", "desk"], "covers": ["fail:find"]}]
    modes = [t["modes"] for t in targets(agent, "channel", 4)]
    assert modes == [["chat"], ["chat"], ["screen"], ["voice"]]
    # No knowledge: no "asks a question the knowledge answers" twist.
    assert not any("knowledge" in t["brief"] for t in targets(agent, "edge", 10))
    assert agent_map(agent, 50)["tools"][0]["mock_reply"] == json.dumps({"slot": "9:00 am"})


async def test_generated_cases_get_the_parts_code_owns_and_are_validated():
    written = {"tool_failure": [{"title": "Slots down", "caller": "Book a checkup.",
                                 "facts": {"name": "Bo"}, "tool_overrides": {"find_slot": {"slot": "fake"}},
                                 "expect": {"outcome": "desk"}, "criteria": {"success": ["offers a person"]}}],
               "happy": [{"title": "Book", "caller": "Book.", "facts": {"name": "Ana"},
                          "criteria": {"success": ["books"]}},
                         {"title": "Book", "caller": "Ask for a person.", "facts": {"shoe_size": "9"},
                          "criteria": {"success": ["transfers"]}}]}
    drafts = await generate_cases(load_flow(make_agent()), ["happy", "tool_failure"], llm=FakeJudges(cases=written),
                                  config=config(), persona_ids={"everyday"}, taken={"book"})
    by_title = {d["title"] + d["kind"]: d for d in drafts}
    fail = by_title["Slots downtool_failure"]
    assert fail["tool_overrides"] == {"find_slot": TOOL_FAILURE}, "the override is code's, not the writer's"
    assert fail["criteria"]["expected_flow"] == ["greet", "ask_visit", "find", "desk"] and fail["errors"] == []
    happy = [d for d in drafts if d["kind"] == "happy"]
    assert len(happy) == 2
    assert happy[0]["expect"]["outcome"] == "booked" and happy[0]["id"] == "book_2", "ids stay unique in the set"
    assert happy[1]["id"] == "book_3" and any("shoe_size" in e for e in happy[1]["errors"])


async def test_an_unknown_kind_is_refused(agents):
    with pytest.raises(SuiteError):
        await make_suite(agents).generate_cases(AGENT, ["poetry"])


# ---- runs -------------------------------------------------------------------------------------------

def test_the_plan_is_cases_by_personas_by_modes_by_runs():
    agent = load_flow(make_agent())
    library = {p["id"]: p for p in BUILTIN}
    sets = [{"id": "s", "name": "S", "cases": [case(), case(id="pinned", persona="rushed"), case(id="chat_only", modes=["chat"])]}]
    items, errors = plan(agent, sets, [library["everyday"], library["chatty"]], library, ["voice", "chat"], 2)
    assert errors == []
    # book: 2 personas x 2 modes x 2 runs; pinned: 1 x 2 x 2; chat_only: 2 x 1 x 2
    assert len(items) == 8 + 4 + 4
    assert {i.persona["id"] for i in items if i.case["id"] == "pinned"} == {"rushed"}
    assert {i.mode for i in items if i.case["id"] == "chat_only"} == {"chat"}
    _, errors = plan(agent, sets, [], library, ["fax"], 1)
    assert any("fax" in e for e in errors)


async def test_overrides_replace_only_their_tool():
    async def real(spec, args):
        return {"real": spec["id"]}
    call = with_overrides(real, {"a": {"error": "down"}})
    assert await call({"id": "a"}, {}) == {"error": "down"} and await call({"id": "b"}, {}) == {"real": "b"}
    assert path_of(["a", "a", "b", "a"]) == ["a", "b", "a"]


async def test_a_run_plays_grades_stores_and_scores(agents):
    suite = make_suite(agents)
    saved = suite.save_set(AGENT, "Smoke", [case()])
    result = await suite.run(AGENT, [saved["id"]], ["everyday", "rushed"], ["voice", "chat"])
    summary = suite.run_summary(result["run_id"])
    assert summary["status"] == "done" and summary["done"] == summary["total"] == 4
    assert summary["summary"]["overall"]["passed"] == 4, summary["rows"]
    assert set(summary["summary"]["by_persona"]) == {"everyday", "rushed"}
    assert set(summary["summary"]["by_mode"]) == {"voice", "chat"}
    row = suite.conversation(result["run_id"], 0)
    assert row["path"] == ["greet", "ask_visit", "find", "booked"] and row["score"] == 1.0
    assert row["verdicts"]["success"][0]["reason"] == "ok" and row["transcript"]
    assert "transcript" not in summary["rows"][0]
    meta = summary["meta"]
    assert meta["agent_version"] and meta["git_sha"] == "abc1234" and meta["models"]["judge"]
    listed = suite.runs(AGENT)[0]
    assert listed["run_id"] == result["run_id"] and listed["overall"]["pass_rate"] == 1.0


async def test_a_tool_override_drives_the_error_branch(agents):
    suite = make_suite(agents)
    broken = case(id="down", tool_overrides={"find_slot": TOOL_FAILURE},
                  expect={"outcome": "desk"}, criteria={"expected_flow": ["find", "desk"]})
    saved = suite.save_set(AGENT, "Failures", [broken])
    result = await suite.run(AGENT, [saved["id"]], ["everyday"], ["chat"])
    row = suite.conversation(result["run_id"], 0)
    assert row["outcome"] == "desk" and row["path"][-2:] == ["find", "desk"] and row["pass"], row


class FlakyJudges(FakeJudges):
    """The criteria judge fails its first ``fails`` calls with ``error``."""

    def __init__(self, error, fails=1):
        super().__init__()
        self.error, self.fails, self.raised = error, fails, 0

    async def __call__(self, model, messages, effort):
        if "against a checklist" in messages[0]["content"] and self.fails > 0:
            self.fails -= 1
            self.raised += 1
            raise self.error
        return await super().__call__(model, messages, effort)


def _overloaded():
    import httpx
    import openai
    return openai.APIError("Our servers are currently overloaded.",
                           request=httpx.Request("POST", "https://api.openai.com/v1/responses"), body=None)


async def test_a_conversation_the_provider_failed_is_played_again(agents):
    """An overloaded model cut one conversation of a 127-conversation run (e2e sweep, 2026-12-13)."""
    suite = make_suite(agents, FlakyJudges(_overloaded()))
    saved = suite.save_set(AGENT, "Smoke", [case()])
    row = suite.conversation((await suite.run(AGENT, [saved["id"]], ["everyday"], ["chat"]))["run_id"], 0)
    assert row["pass"] and "error" not in row and "provider_error" not in row, row

    suite = make_suite(agents, FlakyJudges(_overloaded(), fails=2))
    saved = suite.save_set(AGENT, "Smoke", [case()])
    row = suite.conversation((await suite.run(AGENT, [saved["id"]], ["everyday"], ["chat"]))["run_id"], 0)
    assert "overloaded" in row["error"] and "provider_error" not in row

    judges = FlakyJudges(ValueError("a real bug"), fails=5)
    suite = make_suite(agents, judges)
    saved = suite.save_set(AGENT, "Smoke", [case()])
    row = suite.conversation((await suite.run(AGENT, [saved["id"]], ["everyday"], ["chat"]))["run_id"], 0)
    assert "a real bug" in row["error"] and judges.raised == 1   # not played again


async def test_start_values_reach_the_call(agents):
    suite = make_suite(agents)
    saved = suite.save_set(AGENT, "Known", [case(id="member", start_values={"member": "gold"},
                                                expect={"outcome": "booked", "values": {"member": "gold"}})])
    result = await suite.run(AGENT, [saved["id"]], ["everyday"], ["chat"])
    assert suite.conversation(result["run_id"], 0)["values"]["member"] == "gold"


async def test_failing_criteria_fail_the_conversation_and_compare_shows_the_flip(agents):
    judges = FakeJudges()
    suite = make_suite(agents, judges)
    saved = suite.save_set(AGENT, "Smoke", [case()])
    good = await suite.run(AGENT, [saved["id"]], ["everyday"], ["chat"])
    judges.criteria = {"success": [{"met": False, "reason": "never booked"}],
                       "watch_out_for": [{"happened": True, "reason": "asked twice"}],
                       "failure_modes": [], "summary": "bad"}
    bad = await suite.run(AGENT, [saved["id"]], ["everyday"], ["chat"])
    row = suite.conversation(bad["run_id"], 0)
    assert row["code_pass"] and not row["pass"] and row["score"] == 0.15
    result = suite.compare_runs(good["run_id"], bad["run_id"])
    assert result["flips"][0]["change"] == "broke" and result["flips"][0]["title"] == "Book a cleaning"
    assert result["groups"]["overall"]["pass_rate"]["delta"] == -1.0
    assert result["same"]["agent_version"] and result["same"]["git_sha"]


async def test_the_agent_files_tests_run_as_a_set(agents):
    suite = make_suite(agents)
    imported = [s for s in suite.sets(AGENT) if s["kind"] == "imported"]
    assert len(imported) == 1 and imported[0]["cases"] == 1
    suite.sets(AGENT)
    assert len(suite.store.set_versions(imported[0]["id"])) == 1, "unchanged tests are not saved again"
    result = await suite.run(AGENT, [imported[0]["id"]], None, ["chat"])
    assert suite.run_summary(result["run_id"])["summary"]["overall"]["passed"] == 1


async def test_a_run_too_big_or_with_bad_input_is_refused_before_it_starts(agents):
    suite = make_suite(agents, max_conversations=3)
    saved = suite.save_set(AGENT, "Smoke", [case()])
    with pytest.raises(SuiteError) as err:
        await suite.run(AGENT, [saved["id"]], ["everyday", "rushed"], ["voice", "chat"])
    assert "more than one run may hold" in str(err.value)
    with pytest.raises(SuiteError) as err:
        await suite.run(AGENT, ["nope"], ["ghost"], ["chat"], runs=99)
    assert len(err.value.errors) == 3
    assert suite.runs(AGENT) == []


async def test_a_conversation_that_raises_is_a_failed_row(agents):
    def broken(agent, test, mode):
        raise RuntimeError("user broke")
    suite = make_suite(agents, user=broken)
    saved = suite.save_set(AGENT, "Smoke", [case()])
    result = await suite.run(AGENT, [saved["id"]], ["everyday"], ["chat"])
    summary = suite.run_summary(result["run_id"])
    assert summary["status"] == "done" and summary["summary"]["overall"]["errors"] == 1


def test_scores_group_rows():
    rows = [{"case": "a", "set_id": "s", "mode": "voice", "persona": "p", "pass": True, "score": 1.0, "failures": []},
            {"case": "a", "set_id": "s", "mode": "chat", "persona": "p", "pass": False, "score": 0.5,
             "failures": [{"mode": "x"}]},
            {"case": "b", "set_id": "s", "mode": "chat", "persona": "q", "pass": False, "error": "boom"}]
    s = summarize(rows)
    assert s["overall"] == {"conversations": 3, "passed": 1, "pass_rate": 0.333, "mean_score": 0.75, "errors": 1,
                            "failure_hits": 1, "causes": {"agent": 0, "caller": 0, "case": 0}}
    assert s["by_mode"]["chat"]["passed"] == 0 and s["by_case"]["s/a"]["conversations"] == 2
    flipped = compare({"meta": {}, "rows": rows}, {"meta": {}, "rows": [{**r, "pass": True} for r in rows]})
    # The errored conversation is no verdict either way, so only the chat one that ran flips.
    assert [(f["mode"], f["change"]) for f in flipped["flips"]] == [("chat", "fixed")]


# ---- the API ----------------------------------------------------------------------------------------

BASE = "/api/flows/builder"


@pytest.fixture
async def client(agents):
    suite = make_suite(agents)
    app = FastAPI()
    app.include_router(suite_api.router)
    app.dependency_overrides[suite_api.get_suite] = lambda: suite
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        c.suite = suite
        yield c


async def test_api_sets_cases_and_versions(client):
    opts = (await client.get(f"{BASE}/suite/options")).json()
    assert opts["weights"] == {"success": 0.6, "watch_out_for": 0.25, "expected_flow": 0.15} and "language" in opts["traits"]
    bad = await client.post(f"{BASE}/agents/{AGENT}/suite/sets", json={"name": "S", "cases": [{"title": "x"}]})
    assert bad.status_code == 400 and bad.json()["errors"]
    made = (await client.post(f"{BASE}/agents/{AGENT}/suite/sets", json={"name": "S", "cases": [case()]})).json()
    got = (await client.get(f"{BASE}/suite/sets/{made['id']}")).json()
    assert got["cases"][0]["id"] == "book"
    edited = await client.put(f"{BASE}/suite/sets/{made['id']}", json={"cases": [case(), case(id="two")]})
    assert edited.status_code == 200
    versions = (await client.get(f"{BASE}/suite/sets/{made['id']}/versions")).json()["versions"]
    assert len(versions) == 2
    await client.post(f"{BASE}/suite/sets/{made['id']}/revert/{versions[-1]['id']}")
    assert len((await client.get(f"{BASE}/suite/sets/{made['id']}")).json()["cases"]) == 1
    listed = (await client.get(f"{BASE}/agents/{AGENT}/suite/sets")).json()["sets"]
    assert {s["kind"] for s in listed} == {"imported", "manual"}
    checked = (await client.post(f"{BASE}/agents/{AGENT}/suite/check", json={"cases": [{"title": "x", "caller": "y"}]})).json()
    assert checked["cases"][0]["id"] == "x" and checked["errors"]
    assert (await client.delete(f"{BASE}/suite/sets/{made['id']}")).status_code == 200
    assert (await client.get(f"{BASE}/suite/sets/{made['id']}")).status_code == 404
    assert (await client.get(f"{BASE}/agents/nobody/suite/sets")).status_code == 404


async def test_api_personas_and_failure_modes(client):
    personas = (await client.get(f"{BASE}/suite/personas")).json()["personas"]
    assert len(personas) == len(BUILTIN)
    bad = await client.put(f"{BASE}/suite/personas/odd", json={"name": "Odd", "traits": {"urgency": "frantic"}})
    assert bad.status_code == 400
    ok = await client.put(f"{BASE}/suite/personas/odd", json={"name": "Odd", "traits": {"urgency": "high"}})
    assert ok.json()["id"] == "odd"
    assert (await client.delete(f"{BASE}/suite/personas/odd")).status_code == 200
    modes = (await client.get(f"{BASE}/agents/{AGENT}/suite/failure-modes")).json()["failure_modes"]
    assert modes
    saved = await client.put(f"{BASE}/agents/{AGENT}/suite/failure-modes", json={"failure_modes": ["Never swears.", " "]})
    assert saved.json()["failure_modes"] == ["Never swears."]


async def test_api_generate_returns_unsaved_drafts(client):
    client.suite.llm = FakeJudges(cases={"adversarial": [{"title": "Off topic", "caller": "Ask about cars.",
                                                          "criteria": {"success": ["declines politely"]}}]})
    res = await client.post(f"{BASE}/agents/{AGENT}/suite/generate", json={"kinds": ["adversarial"], "per_kind": 1})
    drafts = res.json()["cases"]
    assert drafts[0]["kind"] == "adversarial" and drafts[0]["errors"] == []
    assert not [s for s in (await client.get(f"{BASE}/agents/{AGENT}/suite/sets")).json()["sets"] if s["kind"] != "imported"]
    bad = await client.post(f"{BASE}/agents/{AGENT}/suite/generate", json={"kinds": ["poetry"]})
    assert bad.status_code == 400


async def test_api_runs_in_the_background_and_compares(client):
    import asyncio
    made = (await client.post(f"{BASE}/agents/{AGENT}/suite/sets", json={"name": "S", "cases": [case()]})).json()
    ids = []
    for _ in range(2):
        started = (await client.post(f"{BASE}/agents/{AGENT}/suite/runs",
                                     json={"sets": [made["id"]], "personas": ["everyday"], "modes": ["chat"]})).json()
        assert started["total"] == 1
        ids.append(started["run_id"])
        for _ in range(100):
            run = (await client.get(f"{BASE}/suite/runs/{started['run_id']}")).json()
            if run["status"] != "running":
                break
            await asyncio.sleep(0.02)
        assert run["status"] == "done" and run["summary"]["overall"]["passed"] == 1
    convo = (await client.get(f"{BASE}/suite/runs/{ids[0]}/conversations/0")).json()
    assert convo["transcript"] and convo["path"]
    assert (await client.get(f"{BASE}/suite/runs/{ids[0]}/conversations/9")).status_code == 404
    assert len((await client.get(f"{BASE}/agents/{AGENT}/suite/runs")).json()["runs"]) == 2
    compared = (await client.get(f"{BASE}/suite/compare", params={"a": ids[0], "b": ids[1]})).json()
    assert compared["flips"] == [] and compared["groups"]["overall"]["pass_rate"]["delta"] == 0
    refused = await client.post(f"{BASE}/agents/{AGENT}/suite/runs", json={"modes": ["fax"]})
    assert refused.status_code == 400 and refused.json()["errors"]


# ---- what review found ------------------------------------------------------------------------------

async def test_stopping_a_run_marks_it_stopped_even_before_it_starts(agents):
    import asyncio
    suite = make_suite(agents)
    saved = suite.save_set(AGENT, "Smoke", [case()])
    started = suite.start_run(AGENT, [saved["id"]], ["everyday"], ["chat"])
    assert suite.stop_run(started["run_id"]) is True
    await asyncio.sleep(0)
    assert suite.run_summary(started["run_id"])["status"] == "stopped"
    assert suite.stop_run(started["run_id"]) is False, "only a running run can be stopped"
    with pytest.raises(SuiteError):
        suite.stop_run("nope")


async def test_a_new_persona_never_replaces_another(agents):
    suite = make_suite(agents)
    with pytest.raises(SuiteError) as err:
        suite.save_persona({"id": "everyday", "name": "Mine"}, create=True)
    assert "already exists" in str(err.value)
    assert suite.store.persona("everyday")["name"] == "Everyday caller"


async def test_the_imported_set_follows_the_agent_and_refuses_edits(agents):
    suite = make_suite(agents)
    imported = next(s for s in suite.sets(AGENT) if s["kind"] == "imported")
    with pytest.raises(SuiteError) as err:
        suite.save_set(AGENT, "Mine now", [case()], set_id=imported["id"])
    assert "follows the agent" in str(err.value)
    agents.save(AGENT, {**make_agent(), "tests": []}, "tests removed")
    assert not [s for s in suite.sets(AGENT) if s["kind"] == "imported"], "an old copy would fail every run"


async def test_api_rename_keeps_cases_and_revert_is_checked(client, agents):
    made = (await client.post(f"{BASE}/agents/{AGENT}/suite/sets", json={"name": "S", "cases": [case()]})).json()
    await client.put(f"{BASE}/suite/sets/{made['id']}", json={"name": "Renamed"})
    got = (await client.get(f"{BASE}/suite/sets/{made['id']}")).json()
    assert got["name"] == "Renamed" and len(got["cases"]) == 1
    # The agent loses the node the first version expects; reverting to it is refused, not saved broken.
    await client.put(f"{BASE}/suite/sets/{made['id']}", json={"cases": [case(criteria={"success": ["books"]})]})
    doc = make_agent()
    doc["nodes"] = [n for n in doc["nodes"] if n["id"] != "booked"]
    doc["nodes"][2]["edges"] = []
    doc["tests"] = []
    agents.save(AGENT, doc, "no booking any more")
    res = await client.post(f"{BASE}/suite/sets/{made['id']}/revert/{made['version']}")
    assert res.status_code == 400 and any("booked" in e for e in res.json()["errors"])


async def test_api_refuses_bad_run_bodies(client):
    assert (await client.post(f"{BASE}/agents/{AGENT}/suite/runs", json={"runs": 1.9})).status_code == 400
    assert (await client.post(f"{BASE}/agents/{AGENT}/suite/runs", json={"sets": "abc"})).status_code == 400
    assert (await client.post(f"{BASE}/agents/nobody/suite/runs", json={})).status_code == 404
    assert (await client.post(f"{BASE}/suite/runs/nope/stop")).status_code == 404
    assert (await client.put(f"{BASE}/suite/personas/odd", json={"name": "Odd", "traits": "high"})).status_code == 400


async def test_one_failed_writer_call_drops_only_its_case():
    judges = FakeJudges(cases={"happy": [{"title": "Book", "caller": "Book.", "criteria": {"success": ["books"]}},
                                         {"title": "Person", "caller": "Ask for a person.", "criteria": {"success": ["x"]}}]})

    async def flaky(model, messages, effort):
        if "Target 2 of" in messages[-1]["content"]:
            raise TimeoutError("model timed out")
        return await judges(model, messages, effort)
    drafts = await generate_cases(load_flow(make_agent()), ["happy"], llm=flaky, config=config())
    assert [d["title"] for d in drafts] == ["Book"]


def test_compare_scores_shared_cells_and_errors_flip_nothing():
    def row(case, persona, mode, ok, **extra):
        return {"set_id": "s", "case": case, "title": case, "persona": persona, "mode": mode, "pass": ok,
                "score": 1.0 if ok else 0.0, **extra}
    wide = {"meta": {}, "rows": [row("a", "p", "chat", False), row("a", "p", "voice", False),
                                 row("a", "q", "chat", False), row("b", "p", "chat", True)]}
    narrow = {"meta": {}, "rows": [row("a", "p", "chat", True), row("b", "p", "chat", False, error="overloaded")]}
    result = compare(wide, narrow)
    assert result["conversations"] == {"a": 2, "b": 2}
    assert result["groups"]["overall"]["errors"] == {"a": 0, "b": 1, "delta": 1}
    assert [(f["case"], f["change"]) for f in result["flips"]] == [("s/a", "fixed")], "an error is not a broken case"
    assert result["only_in_a"] == ["s/a/p/voice", "s/a/q/chat"]


def test_suite_runs_default_to_cheaper_models_and_env_overrides_them():
    from duet.flows.suite.config import SuiteConfig as Config
    c = Config.from_env({})
    assert (c.generator_model, c.harness.judge_model, c.harness.user_model) == ("gpt-6.1-sol", "gpt-6.1-sol", "gpt-6-luna")
    assert c.harness.judge_effort == "low"
    c = Config.from_env({"FF_SUITE_JUDGE_MODEL": "j", "FF_SUITE_CALLER_MODEL": "u", "FF_SUITE_GEN_MODEL": "g"})
    assert (c.generator_model, c.harness.judge_model, c.harness.user_model) == ("g", "j", "u")


# ---- coverage, lint, critic -------------------------------------------------------------------------

def knowing_agent() -> dict:
    """The test agent with knowledge, so knowledge coverage and targets have something to work on."""
    return load_flow({**make_agent(), "knowledge_bases": [
        {"id": "info", "title": "Info", "text": "Open Monday to Friday, 8 to 6. Parking is behind the building. Hi."}]})


def test_coverage_lists_what_the_agent_can_do():
    from duet.flows.suite.coverage import items
    got = {i["id"] for i in items(knowing_agent())}
    assert {"node:greet", "edge:find>booked", "edge:find>desk", "fail:find", "option:visit=cleaning",
            "option:visit=checkup", "fact:info#1", "fact:info#2"} <= got
    assert "fact:info#3" not in got, "a fragment too short to ask about is not a fact"
    assert not any(i.startswith("option:member") for i in got), "only options the flow collects"


def test_set_and_run_coverage_and_gaps():
    from duet.flows.suite.coverage import gaps, run_coverage, set_coverage
    agent = knowing_agent()
    report = set_coverage(agent, [case()])
    by = {i["id"]: i["by"] for i in report["items"]}
    assert by["node:booked"] == ["book"] and by["option:visit=cleaning"] == ["book"] and by["fail:find"] == []
    assert report["totals"]["fail"] == {"items": 1, "covered": 0}
    missing = {i["id"] for i in gaps(report, ("fail", "option"))}
    assert missing == {"fail:find", "option:visit=checkup"}
    broken = case(id="down", tool_overrides={"find_slot": TOOL_FAILURE}, covers=["fact:info#2"])
    rows = [{"set_id": "s", "case": "down", "path": ["greet", "ask_visit", "find", "desk"], "values": {"visit": "checkup"}},
            {"set_id": "s", "case": "book", "path": ["greet"], "error": "boom"}]
    ran = {i["id"]: i["by"] for i in run_coverage(agent, rows, {"s/down": broken})["items"]}
    assert ran["fail:find"] == ["down"] and ran["edge:find>desk"] == ["down"] and ran["option:visit=checkup"] == ["down"]
    assert ran["fact:info#2"] == ["down"] and ran["node:booked"] == [], "an errored conversation reached nothing"


def test_lint_finds_what_would_grade_unfairly():
    from duet.flows.suite.cases import case_warnings
    agent = load_flow(make_agent())
    c = case(expect={"outcome": "booked", "values": {"slot": "4:00 pm"}},
             criteria={"success": ["The agent asks for the caller's full name", "The agent asks what kind of visit works"],
                       "expected_flow": ["booked", "ask_visit"]})
    found = case_warnings(c, agent)
    assert any("requires the agent to ask" in w and "full name" in w for w in found)
    assert not any("what kind of visit" in w for w in found), "asking about a choice is behaviour, not a detail"
    assert any("slot '4:00 pm' is not a value the mock of find_slot gives" in w for w in found)
    assert any("from booked to ask_visit" in w for w in found)
    assert case_warnings(case(expect={"outcome": "booked", "values": {"slot": "9:00 am"}}), agent) == []
    overridden = case(expect={"outcome": "booked", "values": {"slot": "4:00 pm"}}, tool_overrides={"find_slot": {"slot": "4:00 pm"}})
    assert case_warnings(overridden, agent) == [], "an override's value is the case's own"


def test_branch_values_knowledge_and_twist_targets():
    agent = knowing_agent()
    branch = targets(agent, "branch", 12)
    assert any(t["covers"][0] == "edge:find>desk" for t in branch)
    assert any("partway through" in t["brief"] and t["covers"] == ["node:desk"] for t in branch)
    assert [t["covers"] for t in targets(agent, "values", 12)] == [["option:visit=cleaning"], ["option:visit=checkup"]]
    knowledge = targets(agent, "knowledge", 12)
    assert "does not answer" in knowledge[0]["brief"] and [t["covers"] for t in knowledge[1:]] == [["fact:info#1"], ["fact:info#2"]]
    edge = targets(agent, "edge", 3)
    assert len({tuple(t["route"]) for t in edge}) > 1, "twists spread over more than one journey"
    assert all(len(t["route"]) >= 3 for t in edge)


async def test_the_critic_sees_codes_problems_and_its_fix_is_kept():
    written = {"happy": [{"title": "Book", "caller": "Book.", "facts": {"name": "Ana"},
                          "criteria": {"success": ["The agent asks for the caller's name"]}}]}

    def fix(c, problems):
        return {"issues": ["criterion required asking"],
                "case": {**c, "criteria": {"success": ["has the caller's name before booking"]}}}
    judges = FakeJudges(cases=written, fix=fix)
    drafts = await generate_cases(load_flow(make_agent()), ["happy"], llm=judges, config=config(), per_kind=1)
    assert "requires the agent to ask" in judges.problems["Book"]
    assert drafts[0]["criteria"]["success"] == ["has the caller's name before booking"]
    assert drafts[0]["review"] == ["criterion required asking"] and drafts[0]["warnings"] == []
    off = await generate_cases(load_flow(make_agent()), ["happy"], llm=FakeJudges(cases=written), per_kind=1,
                               config=config(gen_critic=False))
    assert off[0]["warnings"] and off[0]["review"] == []


async def test_writer_overrides_keep_replies_but_not_errors_it_was_not_asked_for():
    written = {"values": [{"title": "Late slot", "caller": "Book a checkup.", "facts": {"name": "Bo"},
                           "tool_overrides": {"find_slot": {"slot": "4:00 pm"}, "nope": {"error": "x"}},
                           "criteria": {"success": ["books 4 pm"]}},
                          {"title": "Broken", "caller": "Book.", "tool_overrides": {"find_slot": {"error": "down"}},
                           "criteria": {"success": ["books"]}}]}
    drafts = await generate_cases(load_flow(make_agent()), ["values"], llm=FakeJudges(cases=written), config=config())
    assert drafts[0]["tool_overrides"] == {"find_slot": {"slot": "4:00 pm"}}
    assert drafts[0]["covers"] == ["option:visit=cleaning"]
    assert drafts[1]["tool_overrides"] == {}


async def test_generating_for_the_gaps_skips_what_the_set_covers(agents):
    written = {"tool_failure": [{"title": "Down", "caller": "Book.", "criteria": {"success": ["offers a person"]}}],
               "values": [{"title": "Cleaning", "caller": "Book a cleaning.", "criteria": {"success": ["books"]}},
                          {"title": "Checkup", "caller": "Book a checkup.", "criteria": {"success": ["books"]}}]}
    suite = make_suite(agents, judges=FakeJudges(cases=written))
    saved = suite.save_set(AGENT, "One", [case()])
    drafts = await suite.generate_cases(AGENT, ["values", "tool_failure"], set_id=saved["id"], gaps=True)
    assert sorted(d["covers"][0] for d in drafts) == ["fail:find", "option:visit=checkup"]


async def test_api_coverage_warnings_and_gaps(client):
    made = (await client.post(f"{BASE}/agents/{AGENT}/suite/sets", json={"name": "S", "cases": [case()]})).json()
    report = (await client.get(f"{BASE}/suite/sets/{made['id']}/coverage")).json()
    assert report["totals"]["node"]["covered"] >= 3
    assert (await client.get(f"{BASE}/suite/sets/nope/coverage")).status_code == 404
    checked = (await client.post(f"{BASE}/agents/{AGENT}/suite/check",
                                 json={"cases": [case(criteria={"success": ["The agent asks for the name"]})]})).json()
    assert checked["errors"] == [] and "requires the agent to ask" in checked["warnings"][0]
    assert (await client.post(f"{BASE}/agents/{AGENT}/suite/generate", json={"gaps": True})).status_code == 400
    assert (await client.get(f"{BASE}/suite/runs/nope/coverage")).status_code == 404


def test_scores_count_causes_and_flag_flaky_cases():
    rows = [{"set_id": "s", "case": "a", "persona": "p", "mode": "chat", "pass": True},
            {"set_id": "s", "case": "a", "persona": "p", "mode": "chat", "pass": False, "cause": "case"},
            {"set_id": "s", "case": "b", "persona": "p", "mode": "chat", "pass": False, "cause": "agent"},
            {"set_id": "s", "case": "b", "persona": "p", "mode": "voice", "pass": True}]
    s = summarize(rows)
    assert s["overall"]["causes"] == {"agent": 1, "caller": 0, "case": 1}
    assert s["by_case"]["s/a"]["flaky"] and not s["by_case"]["s/b"]["flaky"], "different modes are not a flake"


async def test_run_coverage_reads_the_cases_a_run_played(agents):
    suite = make_suite(agents)
    saved = suite.save_set(AGENT, "One", [case()])
    result = await suite.run(AGENT, [saved["id"]], ["everyday"], ["chat"])
    by = {i["id"]: i["by"] for i in suite.run_coverage(result["run_id"])["items"]}
    assert by["node:booked"] == ["book"] and by["edge:find>booked"] == ["book"]


async def test_the_judge_sees_tool_calls_and_rows_keep_them(agents):
    judges = FakeJudges()
    suite = make_suite(agents, judges=judges)
    saved = suite.save_set(AGENT, "One", [case(criteria={"success": ["find_slot is called with visit cleaning"]})])
    result = await suite.run(AGENT, [saved["id"]], ["everyday"], ["chat"])
    row = suite.conversation(result["run_id"], 0)
    assert row["tools"] == [{"tool": "find_slot", "args": {"visit": "cleaning"}, "result": {"slot": "9:00 am"}}]
    from duet.flows.suite.grading import tool_lines
    assert tool_lines(row["tools"], 8) == '- find_slot({"visit" ...) -> {"slot": ...'


async def test_a_step_named_as_the_outcome_moves_into_the_expected_flow():
    written = {"happy": [{"title": "Ask", "caller": "Book.", "expect": {"outcome": "ask_visit"},
                          "criteria": {"success": ["books"], "expected_flow": ["greet"]}}]}
    drafts = await generate_cases(load_flow(make_agent()), ["happy"], llm=FakeJudges(cases=written), config=config(), per_kind=1)
    assert drafts[0]["expect"]["outcome"] == "booked", "the target's ending fills the gap"
    assert drafts[0]["criteria"]["expected_flow"] == ["greet", "ask_visit"] and drafts[0]["errors"] == []


def test_lint_flags_expected_values_the_flow_never_collects():
    from duet.flows.suite.cases import case_warnings
    agent = load_flow(make_agent())
    # visit is collected at ask_visit, which the key steps skip over: the shortest way there passes it.
    assert case_warnings(case(), agent) == []
    found = case_warnings(case(expect={"outcome": "booked", "values": {"member": "gold"}}), agent)
    assert any("expected member is never collected" in w for w in found)
    started = case(start_values={"member": "gold"}, expect={"outcome": "booked", "values": {"member": "gold"}})
    assert not any("never collected" in w for w in case_warnings(started, agent))
    # A value the website reports (an app event the simulated caller can do) is reachable too.
    site = load_flow({**make_agent(), "events": [{"id": "joined", "description": "they joined", "sets": {"member": "gold"}}]})
    gold = case(expect={"outcome": "booked", "values": {"member": "gold"}})
    assert not any("never collected" in w for w in case_warnings(gold, site))
    assert "website_events" in json.dumps(agent_map(site, 500)) and "website_events" not in json.dumps(agent_map(agent, 500))


async def test_the_judge_is_told_the_agents_instructions_and_knowledge():
    from duet.flows.suite.grading import grade, what_the_agent_was_told
    told = what_the_agent_was_told(knowing_agent(), 30)
    assert "You book visits." in told and "Open Monday to Friday" in told and told.endswith(" ...")
    seen = []

    async def judge(model, messages, effort):
        seen.append(messages[-1]["content"])
        return {"success": [{"met": True}], "cause": "none"}
    graded = await grade({"criteria": {"success": ["x"], "watch_out_for": [], "expected_flow": []}}, [], [], [],
                         llm=judge, model="m", effort="low", weights=(0.6, 0.25, 0.15), pass_score=0.8, told=told)
    assert "What the agent was told:\nInstructions:\nYou book visits." in seen[0]
    assert graded["ok"] and graded["judged"]["cause"] == ""


def test_the_judge_is_shown_the_website_pages_the_agent_was_shown():
    """Played in its website, the agent says where things are from the page; the judge checks that against it."""
    from duet.flows.suite.grading import what_the_agent_was_told
    page = {"path": "/settings", "title": "Settings", "elements": [
        {"ref": "e2", "role": "tab", "name": "Billing", "where": "main", "state": []}]}
    told = what_the_agent_was_told(load_flow({**make_agent(), "site_pages": [page]}), 2000)
    assert "Website pages" in told and '- e2 tab "Billing" (main)' in told
    assert "Website pages" not in what_the_agent_was_told(knowing_agent(), 2000)


def test_the_judge_is_told_each_steps_own_instructions():
    """A line a step tells the agent to say is supported: judged on the global prompt alone, "you can open this
    panel any time" from a wrap-up step failed as unsupported in 34 of 127 conversations (2026-12-13)."""
    from duet.flows.suite.grading import what_the_agent_was_told
    agent = knowing_agent()
    node = agent["nodes"][0]
    node["instruction"] = {"type": "prompt", "text": "Say they can open this panel any time."}
    node["chat"] = {"instruction": {"type": "prompt", "text": "Write that the panel opens from the menu."}}
    told = what_the_agent_was_told(agent, 2000)
    assert f"- {node['id']}: Say they can open this panel any time." in told
    assert "Write that the panel opens from the menu." in told
    assert told.index("Steps:") < told.index("Knowledge:")


async def test_the_judge_sees_which_steps_were_engine_actions():
    """Reaching a transfer step is the transfer: told only the step ids, the judge failed "connecting you now"
    as a claim with nothing behind it (e2e sweep, 2026-12-13)."""
    from duet.flows.suite.grading import grade, steps_line
    assert steps_line(["greet", "sales_transfer", "end_call"],
                      {"greet": "conversation", "sales_transfer": "transfer", "end_call": "end"}) == \
        "greet -> sales_transfer (transfer) -> end_call (end)"
    assert steps_line([], {}) == "(none)" and steps_line(["a"]) == "a"
    seen = []

    async def judge(model, messages, effort):
        seen.append(messages)
        return {"success": [{"met": True}], "cause": "none"}
    await grade({"criteria": {"success": ["x"], "watch_out_for": [], "expected_flow": []}}, [], ["greet", "human"], [],
                llm=judge, model="m", effort="low", weights=(0.6, 0.25, 0.15), pass_score=0.8,
                kinds={"greet": "conversation", "human": "transfer"})
    assert "Steps the agent went through: greet -> human (transfer)" in seen[0][-1]["content"]
    assert "reaching a transfer step is the transfer done" in seen[0][0]["content"]


async def test_generation_drops_expected_values_the_flow_never_collects():
    written = {"happy": [{"title": "Book", "caller": "Book.", "expect": {"values": {"visit": "cleaning", "member": "gold"}},
                          "criteria": {"success": ["books"]}}]}
    drafts = await generate_cases(load_flow(make_agent()), ["happy"], llm=FakeJudges(cases=written), config=config(), per_kind=1)
    assert drafts[0]["expect"]["values"] == {"visit": "cleaning"} and drafts[0]["warnings"] == []



# ---- a person plays the caller ------------------------------------------------------------------------

async def test_a_person_plays_the_caller_and_the_conversation_is_kept(agents):
    suite = make_suite(agents)
    played = await suite.play_start(AGENT, "chat")
    assert played["transcript"][0] == {"role": "agent", "text": "Hi, what's your name?"} and played["ended"] is None
    played = await suite.play_say(played["id"], "I'm Ana")
    assert played["values"]["name"] == "Ana" and played["path"][-1] == "ask_visit"
    assert [c["id"] for c in played["screen"]] == ["kind"], "chat shows the visit buttons"
    with pytest.raises(SuiteError, match="nothing on screen asks for slot"):
        await suite.play_say(played["id"], values={"slot": "noon"})
    played = await suite.play_say(played["id"], values={"visit": "cleaning"})
    assert played["transcript"][-2]["used"] == {"visit": "cleaning"} and played["screen"] == []
    assert played["ended"] == "booked" and played["tools"][0]["tool"] == "find_slot"
    with pytest.raises(SuiteError, match="has ended"):
        await suite.play_say(played["id"], "thanks")


async def test_a_played_conversation_obeys_its_mode_and_overrides(agents):
    suite = make_suite(agents)
    with pytest.raises(SuiteError, match="no tool 'nope'"):
        await suite.play_start(AGENT, "chat", tool_overrides={"nope": {}})
    voice = await suite.play_start(AGENT, "voice", tool_overrides={"find_slot": {"error": "down"}})
    voice = await suite.play_say(voice["id"], "Ana")
    assert voice["screen"] == [], "a voice caller sees no buttons"
    voice = await suite.play_say(voice["id"], "a cleaning")
    assert voice["tools"][0]["result"] == {"error": "down"} and voice["ended"] == "desk"


async def test_a_played_conversation_becomes_a_draft_case(agents):
    written = {"recorded": [{"title": "Ana books", "caller": "You are Ana; book a cleaning.", "facts": {"name": "Ana"},
                             "criteria": {"success": ["books a cleaning"]}}]}
    judges = FakeJudges(cases=written)
    suite = make_suite(agents, judges=judges)
    played = await suite.play_start(AGENT, "chat", start_values={"member": "gold"})
    with pytest.raises(SuiteError, match="say something"):
        await suite.play_to_case(played["id"])
    await suite.play_say(played["id"], "Ana")
    await suite.play_say(played["id"], "a cleaning")
    draft = await suite.play_to_case(played["id"])
    assert draft["kind"] == "recorded" and draft["modes"] == ["chat"] and draft["errors"] == []
    assert draft["expect"]["outcome"] == "booked", "the ending it reached fills the gap"
    assert draft["criteria"]["expected_flow"] == ["greet", "ask_visit", "find", "booked"]
    assert draft["start_values"] == {"member": "gold"}
    brief = judges.briefs[-1]
    assert "Caller: Ana" in brief and "find_slot(" in brief and "went as it should" in brief
    # With a note saying it went wrong, what it did is not taken as what should happen.
    wrong = await suite.play_to_case(played["id"], note="It should have offered a checkup first")
    assert wrong["expect"]["outcome"] == "" and wrong["criteria"]["expected_flow"] == []
    assert "It should have offered a checkup first" in judges.briefs[-1]


async def test_api_play_and_save_as_case(client):
    played = (await client.post(f"{BASE}/agents/{AGENT}/suite/play", json={"mode": "fax"})).json()
    assert "mode 'fax'" in played["errors"][0]
    played = (await client.post(f"{BASE}/agents/{AGENT}/suite/play", json={"mode": "chat"})).json()
    said = (await client.post(f"{BASE}/suite/play/{played['id']}", json={"text": "Ana"})).json()
    assert said["values"]["name"] == "Ana"
    assert (await client.get(f"{BASE}/suite/play/{played['id']}")).json()["transcript"] == said["transcript"]
    assert (await client.get(f"{BASE}/suite/play/nope")).status_code == 404
    assert (await client.post(f"{BASE}/suite/play/nope/case", json={})).status_code == 404
    assert (await client.post(f"{BASE}/suite/play/{played['id']}", json={})).json()["errors"]
    client.suite.llm.cases["recorded"] = [{"title": "Ana", "caller": "You are Ana.", "criteria": {"success": ["x"]}}]
    draft = (await client.post(f"{BASE}/suite/play/{played['id']}/case", json={})).json()["case"]
    assert draft["kind"] == "recorded" and draft["title"] == "Ana"


async def test_talk_draws_the_screen_under_its_reply_and_checks_each_tap(client):
    played = (await client.post(f"{BASE}/agents/{AGENT}/suite/play", json={"mode": "chat"})).json()
    said = (await client.post(f"{BASE}/suite/play/{played['id']}", json={"text": "Ana"})).json()
    [kind] = said["surfaces"]
    agent_said = [t for t in said["transcript"] if t["role"] == "agent"]
    assert agent_said[kind["message"]]["text"] == "Thanks, Ana. What kind of visit?"   # under the reply it came with
    tap = {"name": "submit", "surfaceId": "ask_visit.kind", "context": {"visit": "root canal"}}
    refused = (await client.post(f"{BASE}/suite/play/{played['id']}", json={"action": tap})).json()
    assert "pick one of the choices" in refused["errors"][0]
    tap["context"] = {"visit": "Cleaning"}
    took = (await client.post(f"{BASE}/suite/play/{played['id']}", json={"action": tap})).json()
    assert took["values"]["visit"] == "cleaning" and took["surfaces"][0]["content"]["answered"] == {"visit": "cleaning"}
    assert took["screen"] == []
    again = (await client.post(f"{BASE}/suite/play/{played['id']}", json={"values": {"visit": "checkup"}})).json()
    assert again["errors"]


async def test_a_voice_call_made_in_the_builder_becomes_a_draft_case(client):
    url = f"{BASE}/agents/{AGENT}/suite/call-case"
    assert "say something" in (await client.post(url, json={"transcript": [{"role": "agent", "text": "Hi"}]})).json()["errors"][0]
    client.suite.llm.cases["recorded"] = [{"title": "Ana by voice", "caller": "You are Ana.", "criteria": {"success": ["x"]}}]
    heard = [{"role": "agent", "text": "Hi, how can I help?"}, {"role": "user", "text": "Book a cleaning, I'm Ana"}, {"role": "user", "text": " "}]
    draft = (await client.post(url, json={"transcript": heard, "note": "it never asked the day"})).json()["case"]
    assert draft["kind"] == "recorded" and draft["modes"] == ["voice"] and draft["title"] == "Ana by voice"
    assert "Caller: Book a cleaning, I'm Ana" in client.suite.llm.briefs[-1] and "it never asked the day" in client.suite.llm.briefs[-1]


async def test_a_saved_call_becomes_a_case_with_what_the_engine_did(client):
    agent = load_flow(make_agent())
    steps, tool = [n["id"] for n in agent["nodes"]], agent["tools"][0]["id"]
    end = next(n["id"] for n in agent["nodes"] if n["type"] in ("end", "transfer"))
    client.suite.llm.cases["recorded"] = [{"title": "Ana", "caller": "You are Ana.", "criteria": {"success": ["x"]}}]
    body = {"mode": "chat", "transcript": [{"role": "user", "text": "Book a cleaning"}], "ended": end, "values": {"gone": "1"},
            "path": [steps[0], "a_step_since_removed", end],
            "tools": [{"tool": tool, "args": {}, "result": {"error": "down"}}, {"tool": "gone_tool", "args": {}, "result": {}}]}
    res = await client.post(f"{BASE}/agents/{AGENT}/suite/call-case", json=body)
    assert res.status_code == 200, res.json()
    brief = client.suite.llm.briefs[-1]
    assert f"{steps[0]} -> {end}" in brief and "removed" not in brief and "gone" not in brief
    assert f"Ended at: {end}" in brief and res.json()["case"]["modes"] == ["chat"]
    assert res.json()["case"]["tool_overrides"] == {tool: {"error": "down"}}
    odd = {"transcript": [{"role": "user", "text": "hi"}], "path": "x", "tools": "x", "values": [], "ended": {}}
    assert (await client.post(f"{BASE}/agents/{AGENT}/suite/call-case", json=odd)).status_code == 200


def test_play_sessions_are_capped():
    from duet.flows.suite.play import Plays, PlayError
    plays = Plays(cap=2)
    agent = load_flow(make_agent())
    stream = FakeModel(BOOKING)
    first = asyncio.run(plays.start(agent, 1, "chat", stream=stream, tool=mock_tool))
    for _ in range(2):
        asyncio.run(plays.start(agent, 1, "chat", stream=stream, tool=mock_tool))
    with pytest.raises(PlayError, match="no conversation"):
        plays.get(first.id)


async def test_a_failure_edge_is_where_a_failed_call_goes():
    from duet.flows.suite import coverage as cov
    from duet.flows.suite.cases import failed_call_goes_to
    from duet.flows.suite.generate import exits, targets
    raw = make_agent()
    raw["nodes"].insert(4, {"id": "down", "type": "conversation", "instruction": {"type": "prompt", "text": "Say it is down."},
                            "edges": [{"id": "d1", "to": "desk", "condition": {"type": "equation", "rules": [["name", "exists"]]}}]})
    find = next(n for n in raw["nodes"] if n["id"] == "find")
    find["failure_edge"] = {"to": "down"}
    agent = load_flow(raw)
    find = next(n for n in agent["nodes"] if n["id"] == "find")
    assert failed_call_goes_to(find) == "down"
    assert exits(find, with_failures=False) == ["booked", "desk"], "the else edge is no longer the failure branch"
    assert "down" in exits(find)
    failing = targets(agent, "tool_failure", 4)
    assert failing[0]["route"][-1] == "down" and failing[0]["covers"] == ["fail:find"]
    items = {i["id"]: i["label"] for i in cov.items(agent)}
    assert items["edge:find>down"] == "find to down: the call failed" and items["edge:find>desk"].endswith("otherwise")


def _agui(body: str) -> list[dict]:
    """AG-UI frames: "data: {json}" blocks."""
    return [json.loads(line[len("data: "):]) for block in body.split("\n\n") for line in block.split("\n") if line.startswith("data: ")]


def _run(play_id: str, messages=(), forwarded=None) -> dict:
    return {"threadId": play_id, "runId": "r1", "state": {}, "messages": list(messages), "tools": [], "context": [],
            "forwardedProps": forwarded or {}}


async def test_talk_over_ag_ui_connects_streams_and_checks_taps(client):
    played = (await client.post(f"{BASE}/agents/{AGENT}/suite/play", json={"mode": "chat"})).json()
    url = f"{BASE}/suite/play/{played['id']}/run"
    # Connecting: the conversation so far (the agent's opening), and where the flow is.
    hello = _agui((await client.post(url, json=_run(played["id"]))).text)
    assert [e["type"] for e in hello] == ["RUN_STARTED", "MESSAGES_SNAPSHOT", "STATE_SNAPSHOT", "RUN_FINISHED"]
    assert hello[1]["messages"][0]["role"] == "assistant" and hello[1]["messages"][0]["content"] == played["transcript"][0]["text"]
    # A typed turn streams its reply, then the state, then the component it showed.
    said = _agui((await client.post(url, json=_run(played["id"], [{"id": "u1", "role": "user", "content": "Ana"}]))).text)
    types = [e["type"] for e in said]
    assert types[0] == "RUN_STARTED" and types[-1] == "RUN_FINISHED" and "TEXT_MESSAGE_CONTENT" in types
    reply = "".join(e["delta"] for e in said if e["type"] == "TEXT_MESSAGE_CONTENT")
    assert reply.strip() == "Thanks, Ana. What kind of visit?"
    state = next(e for e in said if e["type"] == "STATE_SNAPSHOT")["snapshot"]
    assert state["values"]["name"] == "Ana" and state["ended"] is None and state["said"] == 1
    [surface] = [e for e in said if e["type"] == "ACTIVITY_SNAPSHOT"]
    assert surface["activityType"] == "a2ui-surface" and surface["replace"] is True
    # A tap the component does not offer is refused as RUN_ERROR; one it offers is taken and drawn answered.
    tap = {"name": "submit", "surfaceId": "ask_visit.kind", "context": {"visit": "root canal"}}
    refused = _agui((await client.post(url, json=_run(played["id"], forwarded={"a2uiAction": {"userAction": tap}}))).text)
    assert refused[-1]["type"] == "RUN_ERROR" and "pick one of the choices" in refused[-1]["message"]
    tap["context"] = {"visit": "Cleaning"}
    took = _agui((await client.post(url, json=_run(played["id"], forwarded={"a2uiAction": {"userAction": tap}}))).text)
    assert next(e for e in took if e["type"] == "STATE_SNAPSHOT")["snapshot"]["values"]["visit"] == "cleaning"
    answered = next(e for e in took if e["type"] == "ACTIVITY_SNAPSHOT" and e["messageId"] == surface["messageId"])
    assert answered["content"]["answered"] == {"visit": "cleaning"}
    # Reconnecting shows the pick as what was picked, with the surface under the reply it came with.
    again = _agui((await client.post(url, json=_run(played["id"]))).text)[1]["messages"]
    roles = [m["role"] for m in again]
    assert roles[:4] == ["assistant", "user", "assistant", "activity"] and again[4] == {**again[4], "role": "user", "content": "cleaning"}
    assert (await client.post(f"{BASE}/suite/play/nope/run", json=_run("nope"))).status_code == 404
    assert (await client.post(url, json=_run("other"))).status_code == 400


def test_the_latest_run_in_brief_is_the_newest_one_or_none():
    class Store:
        def __init__(self, runs):
            self._runs = runs

        def runs(self, agent_id):
            return self._runs

    newest = {"created": "2026-12-13", "status": "done", "overall": {"passed": 7, "conversations": 8, "pass_rate": 0.875}}
    older = {"created": "2026-12-12", "status": "done", "overall": {"passed": 1, "conversations": 8, "pass_rate": 0.125}}
    assert Suite(None, Store([newest, older])).latest_run("a") == {
        "created": "2026-12-13", "status": "done", "passed": 7, "conversations": 8, "pass_rate": 0.875}
    assert Suite(None, Store([])).latest_run("a") is None
    running = {"created": "2026-12-13", "status": "running", "overall": None}
    assert Suite(None, Store([running])).latest_run("a")["passed"] is None
