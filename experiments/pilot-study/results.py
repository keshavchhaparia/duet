"""Build results.json for the Pilot study from what the drivers and the scorer wrote:
uv run python experiments/pilot-study/results.py

Every number in the README and the vault note comes from this file, so the report cannot drift from the runs.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from drive import caps  # noqa: E402

BRIEFS = ["B1", "B2", "B3", "B4", "B5"]


def heldout(score: dict) -> dict:
    """First against final on the held-out cases: passes, mean score, never-rule hits, and per case."""
    out = {}
    for label in ("first", "final"):
        h = score["heldout"][label]
        o = h.get("overall") or {}
        out[label] = {"version": h.get("version"), "conversations": o.get("conversations"), "passed": o.get("passed"),
                      "pass_rate": o.get("pass_rate"), "mean_score": o.get("mean_score"),
                      "never_rule_hits": o.get("failure_hits"), "by_mode": h.get("by_mode"),
                      "by_persona": h.get("by_persona"), "errors": h.get("errors")}
    out["by_case"] = {c: {label: {k: score["heldout"][label]["by_case"][c][k] for k in ("passed", "conversations")}
                          for label in ("first", "final")}
                      for c in score["heldout"]["final"].get("by_case", {})}
    return out


def fully_fitting(score: dict) -> dict:
    """The primary run restricted to cases whose every tool reply carries all the fields the agent reads.
    The rule looks only at the replies' fields, never at results."""
    out = {}
    for label in ("first", "final"):
        h = score["heldout"][label]
        bad = {f["case"] for f in h["tools"]["override_fit"] if f["share"] is not None and f["share"] < 1}
        cases = [c for c in h["by_case"] if c not in bad]
        out[label] = {"cases": len(cases), "passed": sum(h["by_case"][c]["passed"] for c in cases),
                      "conversations": sum(h["by_case"][c]["conversations"] for c in cases)}
    return out


def second_analysis() -> dict:
    """The rescore with filled tool replies, kept for the record and not used: its rule was flawed."""
    ran = {}
    for b in BRIEFS:
        path = HERE / "runs" / b / "score_filled.json"
        if path.exists():
            h = heldout(json.loads(path.read_text()))
            ran[b] = {k: {"passed": h[k]["passed"], "conversations": h[k]["conversations"]} for k in ("first", "final")}
    return {"rule": "each held-out tool reply that reports no error gets the fields it lacks from the agent's own "
                    "default mock reply (score.py fill_reply, --fill)",
            "why_not_used": "some default mock replies are failure-shaped (B1 check_slots available=false, B1 book "
                            "booked=false, B4 create_return status=item_not_found_in_order, B4 lookup_order "
                            "found=false), so filling reversed what the case meant. B4 then looped in the engine "
                            "(fixed in Duet 237f95c) and was stopped. B5 was never run.",
            "ran": ran}


def usage_cost(state: Path) -> dict:
    prices = json.loads((HERE / "prices.json").read_text())["per_million"]
    by_model = defaultdict(float)
    for line in (state / "usage.jsonl").read_text().splitlines():
        u = json.loads(line)
        p = next((v for k, v in sorted(prices.items(), key=lambda kv: -len(kv[0])) if u["model"].startswith(k)),
                 prices["default"])
        by_model[u["model"]] += ((u["input"] - u["cached"]) * p["input"] + u["cached"] * p["cached"]
                                 + u["output"] * p["output"]) / 1e6
    priced = [m for m in by_model if any(m.startswith(k) for k in prices if k != "default")]
    return {"total": round(sum(by_model.values()), 2),
            "by_model": {m: round(v, 2) for m, v in sorted(by_model.items(), key=lambda kv: -kv[1])},
            "priced_at_default": sorted(set(by_model) - set(priced))}


def totals(briefs: dict, key: str) -> dict:
    out = {}
    for label in ("first", "final"):
        rows = [b[key][label] for b in briefs.values() if b.get(key)]
        out[label] = {"passed": sum(r["passed"] or 0 for r in rows), "conversations": sum(r["conversations"] or 0 for r in rows)}
        if key != "fully_fitting":
            out[label]["never_rule_hits"] = sum(r["never_rule_hits"] or 0 for r in rows)
    return out


def main() -> None:
    briefs = {}
    for b in BRIEFS:
        score = json.loads((HERE / "runs" / b / "score.json").read_text())
        own = score.get("pilot_own_tests") or {}
        briefs[b] = {
            "agent": score.get("agent"),
            "pilot": {k: score["pilot"].get(k) for k in ("versions_saved", "questions", "suite_runs_started",
                                                         "simulate_calls", "fix_rounds", "tool_calls", "errors",
                                                         "started", "ended")},
            "drive": {k: score["drive"].get(k) for k in ("started", "finished", "ended", "questions", "turns")},
            "pilot_own_tests": {"first": own.get("first"), "last": own.get("last"),
                                "runs": [f"{r['passed']}/{r['conversations']}" for r in own.get("runs", []) if r.get("conversations")]},
            "heldout": heldout(score),
            "fully_fitting": fully_fitting(score),
        }
    result = {
        "study": "Pilot study, attempt 2 (Duet 7345461): Pilot gpt-5.4, agents gpt-4.1, callers gpt-5.4-mini, judge gpt-6.1-sol",
        "briefs": briefs,
        "totals": {"heldout": totals(briefs, "heldout"), "fully_fitting": totals(briefs, "fully_fitting"),
                   },
        "spotcheck": {"conversations": 25, "agree": 5, "verdict_right_reason_partly_wrong": 4,
                      "decided_by_tool_reply_mismatch": 12, "judge_too_strict": 2, "case_design": 2,
                      "detail": "spotcheck_review.md"},
        "cost": {**usage_cost(HERE / "state"), "cap": caps()["study_dollars"],
                 "attempt_1": 30.71, "unmetered": "the 1-case scorer rehearsal and about 4 minutes of an interrupted B4 scoring run"},
        "second_analysis_not_used": second_analysis(),
        "attempt_1": {"stopped": "2026-12-13 by the owner", "why": "Pilot could not see uploaded documents, and a new agent was saved only when the turn ended",
                      "logs": "runs/attempt1/", "scored": False},
    }
    (HERE / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    t = result["totals"]
    print(json.dumps({k: t[k] for k in t}, indent=1), result["cost"]["total"])


if __name__ == "__main__":
    main()
