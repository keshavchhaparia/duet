"""Score one brief of the Pilot study: uv run python experiments/pilot-study/score.py B1 [state dir]

Reads what drive.py recorded (runs/<brief>/events.jsonl, run.json) and the study database, then:

1. finds the agent Pilot created, its first saved version and its final version, and checks the final one
   (validator errors, lint findings, steps);
2. counts Pilot's work from its events: saved versions, questions, test runs, simulations, fix rounds, errors;
3. reads Pilot's own test runs (the agent's suite runs in the study database): first and last pass rate;
4. imports heldout/<brief>.json into a separate database (state/heldout.db, never seen by Pilot), mapping the
   brief's tool names to the agent's tool ids (rule: same id; else same once case and punctuation are
   ignored; else the one agent tool whose id contains the name, or is contained in it; else dropped, and logged);
5. runs it on the first and the final version: every case x personas everyday and rushed x every channel the
   agent runs in x 2 runs, with the suite's own judge and code checks, and the suite's standard failure modes
   plus the brief's never rules (heldout/failure_modes.json);
6. writes runs/<brief>/score.json, and runs/<brief>/spotcheck.md with 5 random held-out conversations of the
   final version (seeded, so the pick does not depend on the results) for a person to check against the judge.

With --fill it runs a second analysis: each held-out reply that reports no error first gets the fields it lacks
from the agent's own default reply (``fill_reply``), and it writes runs/<brief>/score_filled.json and no spot-check.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

import meter  # noqa: E402
from drive import caps, study_cost  # noqa: E402
from duet.flows import store as agent_store  # noqa: E402
from duet.flows.assistant.lint import lint  # noqa: E402
from duet.flows.builder_api import errors_of  # noqa: E402
from duet.flows.flow_config import load_flow  # noqa: E402
from duet.flows.harness.llm import openai_json  # noqa: E402
from duet.flows.harness.runner import mode_errors  # noqa: E402
from duet.flows.harness.store import git_sha  # noqa: E402
from duet.flows.mocks import mock_spec, mock_tool  # noqa: E402
from duet.flows.suite.campaign import plan, run_campaign, run_meta  # noqa: E402
from duet.flows.suite.cases import normalize_case  # noqa: E402
from duet.flows.suite.config import SuiteConfig  # noqa: E402
from duet.flows.suite.grading import DEFAULT_FAILURE_MODES  # noqa: E402
from duet.flows.suite.store import SuiteStore  # noqa: E402

PERSONAS = ["everyday", "rushed"]
RUNS = 2
CHANNELS = ("voice", "chat")
SPOTCHECK = 5
SEED = 20261213
TEST_TOOLS = ("start_test_run",)
SIM_TOOLS = ("simulate",)
CHANGE_EVENTS = ("draft", "applied")


def norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def map_tools(names: set[str], tool_ids: list[str]) -> dict[str, str | None]:
    """Each held-out tool name to the agent's tool id, by the rule in the module docstring (None: dropped)."""
    out = {}
    for name in names:
        exact = [t for t in tool_ids if t == name] or [t for t in tool_ids if norm(t) == norm(name)]
        contains = [t for t in tool_ids if norm(name) in norm(t) or norm(t) in norm(name)]
        out[name] = exact[0] if exact else contains[0] if len(contains) == 1 else None
    return out


def source_fields(tool: dict) -> set[str]:
    """The reply fields the agent's tool reads into variables (the first part of each path)."""
    return {re.split(r"[.\[]", str(p))[0] for p in (tool.get("response_variables") or {}).values()}


def fill_reply(reply, tool: dict):
    """The second analysis's one rule: a held-out reply that reports no error gets the fields it lacks from the
    agent's own default reply for that tool. The case's own fields always win, and error replies are left as
    they are, so a failure case stays a failure. Held-out replies were written before Pilot named its tools'
    fields, so without this a reply can lack the very field the agent reads (spotcheck_review.md)."""
    spec = mock_spec(tool)
    default = spec.get("default") if isinstance(spec, dict) and "default" in spec else spec
    if not (isinstance(reply, dict) and "error" not in reply and isinstance(default, dict)):
        return reply
    return {**default, **reply}


def adapt(cases: list[dict], agent: dict, fill: bool = False) -> tuple[list[dict], dict]:
    """The held-out cases with tool overrides keyed by the agent's tool ids, and what was mapped, dropped, and
    how many of the fields each mapped tool reads its reply has (a reply missing them reads as empty). With
    ``fill``, each reply is completed by ``fill_reply`` first, and the fit is measured after."""
    tools = {t["id"]: t for t in agent["tools"]}
    names = {k for c in cases for k in c["tool_overrides"]}
    mapping = map_tools(names, list(tools))
    fit = []
    out = []
    for c in cases:
        over = {}
        for name, reply in c["tool_overrides"].items():
            tid = mapping[name]
            if tid is None:
                continue
            if fill:
                reply = fill_reply(reply, tools[tid])
            over[tid] = reply
            if isinstance(reply, dict) and "error" not in reply:
                want = source_fields(tools[tid])
                fit.append({"case": c["id"], "tool": tid, "fields_read": sorted(want),
                            "present": sorted(want & set(reply)), "share": round(len(want & set(reply)) / len(want), 2) if want else None})
        out.append({**c, "tool_overrides": over})
    return out, {"mapping": mapping, "override_fit": fit}


def pilot_work(events: list[dict]) -> dict:
    """Counts from Pilot's event stream."""
    tools = [e for e in events if e["type"] == "tool"]
    applied = [e for e in events if e["type"] == "applied"]
    # A fix round: a test run (suite run or simulation) after a change made since the previous test run.
    rounds, changed, tested = 0, False, False
    for e in events:
        if e["type"] in CHANGE_EVENTS:
            changed = True
        if e["type"] == "tool" and e["name"] in TEST_TOOLS + SIM_TOOLS:
            if tested and changed:
                rounds += 1
            tested, changed = True, False
    return {"versions_saved": len(applied), "first_version": applied[0]["version"] if applied else None,
            "last_version": applied[-1]["version"] if applied else None,
            "agent_id": next((e["agent_id"] for e in applied), None),
            "questions": sum(e["type"] == "question" for e in events),
            "suite_runs_started": sum(e["name"] in TEST_TOOLS for e in tools),
            "simulate_calls": sum(e["name"] in SIM_TOOLS for e in tools),
            "fix_rounds": rounds, "tool_calls": len(tools),
            "errors": [e.get("text", "") for e in events if e["type"] == "error"],
            "not_applied": sum(e["type"] == "not_applied" for e in events),
            "started": events[0]["at"] if events else None, "ended": events[-1]["at"] if events else None,
            "final_answer": next((e.get("final", "") for e in reversed(events) if e["type"] == "done"), "")}


def final_text(events: list[dict]) -> str:
    """Pilot's last message, verbatim: the text of its last turn after its last tool call."""
    last_user = max((i for i, e in enumerate(events) if e["type"] == "user"), default=-1)
    turn = events[last_user + 1:]
    last_tool = max((i for i, e in enumerate(turn) if e["type"] in ("tool", "tool_result")), default=-1)
    return "".join(e.get("delta", "") for e in turn[last_tool + 1:] if e["type"] == "text").strip()


def own_tests(suite: SuiteStore, agent_id: str) -> dict:
    runs = sorted(suite.runs(agent_id), key=lambda r: r["created"])
    rates = [{"created": r["created"], "status": r["status"], **{k: (r.get("overall") or {}).get(k)
             for k in ("conversations", "passed", "pass_rate")}} for r in runs]
    done = [r for r in rates if r["conversations"]]
    cases = sum(s["cases"] for s in suite.sets(agent_id))   # sets() gives a count per set
    return {"runs": rates, "cases": cases, "first": done[0] if done else None, "last": done[-1] if done else None}


async def run_version(doc: dict, version: int, label: str, test_set: dict, suite: SuiteStore, failure_modes: list[str],
                      config: SuiteConfig) -> dict:
    loaded = load_flow(doc)
    modes = [m for m in CHANNELS if not mode_errors(loaded, [m])]
    library = {p["id"]: p for p in suite.personas()}
    items, errors = plan(loaded, [test_set], [library[p] for p in PERSONAS], library, modes, RUNS)
    if errors:
        return {"version": version, "errors": errors}
    meta = run_meta(loaded, version, [test_set], PERSONAS, modes, RUNS, len(items), config, f"pilot-study {label}",
                    git_sha())
    suite.create_run(meta)
    summary = await run_campaign(loaded, items, meta, failure_modes, store=suite, config=config, llm=openai_json,
                                 stream=None, tool=mock_tool)
    return {"version": version, "run_id": meta["run_id"], "modes": modes, "models": meta["models"],
            "conversations": len(items), "overall": summary["overall"],
            "by_case": {k.split("/", 1)[1]: {f: v.get(f) for f in ("pass_rate", "mean_score", "failure_hits", "flaky", "kind",
                                                                  "conversations", "passed", "causes")}
                        for k, v in summary["by_case"].items()},
            "by_mode": {k: v["pass_rate"] for k, v in summary["by_mode"].items()},
            "by_persona": {k: v["pass_rate"] for k, v in summary["by_persona"].items()}}


def spotcheck(suite: SuiteStore, run_id: str, out: Path) -> None:
    rows = suite.rows(run_id)
    pick = sorted(random.Random(SEED).sample(range(len(rows)), min(SPOTCHECK, len(rows))))
    parts = [f"# Spot-check: run {run_id}\n\n{len(pick)} held-out conversations picked at random (seed {SEED}). For each, "
             "read the transcript and record whether you agree with the judge.\n"]
    for i in pick:
        r = suite.row(run_id, rows[i]["seq"]) if "seq" in rows[i] else rows[i]
        lines = [f"- **{t.get('role', t.get('who', ''))}:** {t.get('text', t.get('content', ''))}" for t in r.get("transcript") or []]
        parts.append(f"## {r['case']} ({r['persona']}, {r['mode']}, run {r['run']})\n\nJudge: **{'pass' if r.get('pass') else 'fail'}**, "
                     f"score {r.get('score')}, cause {r.get('cause', '')}, failure modes hit: {r.get('failures') or 'none'}\n\n"
                     f"Judge's reasons: {json.dumps(r.get('verdicts') or r.get('judge') or {}, ensure_ascii=False)[:1500]}\n\n"
                     + "\n".join(lines) + "\n\nAgree with the judge: _\n")
    out.write_text("\n".join(parts))


async def main(brief_id: str, state: Path, fill: bool = False) -> None:
    meter.install(state)   # the held-out runs count toward the study's cost too
    out = HERE / "runs" / brief_id
    events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
    run = json.loads((out / "run.json").read_text())
    work = pilot_work(events)
    work["final_answer"] = final_text(events)
    result = {"brief": brief_id, "scored": datetime.now().isoformat(timespec="seconds"), "drive": run, "pilot": work}
    agents = agent_store.SqliteAgentStore(agent_store.connect(state / "flows.db"))
    agent_id = work["agent_id"]
    if not agent_id:
        result["valid"] = False
        result["note"] = "Pilot saved no agent."
        (out / "score.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        return
    versions = agents.versions(agent_id)
    final_v = next(v["id"] for v in versions if v["current"])
    first_doc, final_doc = agents.version(agent_id, work["first_version"]), agents.version(agent_id, final_v)
    (HERE / "agents").mkdir(exist_ok=True)
    (HERE / "agents" / f"{brief_id}-{agent_id}.json").write_text(json.dumps(final_doc, indent=2, ensure_ascii=False))
    result["agent"] = {"id": agent_id, "first_version": work["first_version"], "final_version": final_v,
                       "versions_total": len(versions), "steps": len(final_doc.get("nodes") or []),
                       "channels": final_doc.get("channels"), "validator_errors": errors_of(final_doc),
                       "lint": lint(load_flow(final_doc))}
    result["valid"] = not result["agent"]["validator_errors"]
    result["pilot_own_tests"] = own_tests(SuiteStore(agent_store.connect(state / "flows.db")), agent_id)

    config = SuiteConfig.from_env()
    suite = SuiteStore(agent_store.connect(state / "heldout.db"))
    held = json.loads((HERE / "heldout" / f"{brief_id}.json").read_text())
    never = json.loads((HERE / "heldout" / "failure_modes.json").read_text())[brief_id]
    failure_modes = list(DEFAULT_FAILURE_MODES) + never
    cases = [normalize_case(c) for c in held["cases"]]
    scored = {}
    for label, version, doc in (("first", work["first_version"], first_doc), ("final", final_v, final_doc)):
        spent, cap = study_cost(state), caps()["study_dollars"]
        if spent >= cap:   # the same study cap the drivers keep; a brief left unscored is reported as such
            scored[label] = {"version": version, "errors": [f"not run: study cost ${spent:.2f} reached the ${cap} cap"]}
            continue
        adapted, fit = adapt(cases, load_flow(doc), fill)
        saved = suite.save_set(agent_id, {"name": f"Held-out {brief_id} ({label} version{', filled replies' if fill else ''})", "kind": "manual",
                                          "description": "Pilot study held-out cases", "cases": adapted},
                               f"pilot study {label}")
        test_set = suite.get_set(saved["id"])   # save_set returns only {id, version}; plan needs the cases
        scored[label] = {**await run_version(doc, version, label, test_set, suite, failure_modes, config), "tools": fit}
    result["heldout"] = scored
    result["filled_replies"] = fill
    if scored["final"].get("run_id") and not fill:   # the spot-check reads the primary analysis only
        spotcheck(suite, scored["final"]["run_id"], out / "spotcheck.md")
    (out / ("score_filled.json" if fill else "score.json")).write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps({k: result[k] for k in ("brief", "valid")} | {
        "first": scored["first"].get("overall", scored["first"].get("errors")),
        "final": scored["final"].get("overall", scored["final"].get("errors"))}))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--fill"]
    asyncio.run(main(args[0], Path(args[1]) if len(args) > 1 else HERE / "state", "--fill" in sys.argv))
