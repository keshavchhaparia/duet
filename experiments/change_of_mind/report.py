"""Every number in the report, recomputed from the saved conversations. No model is called.

    python -m experiments.change_of_mind.report RUN.jsonl [RUN2.jsonl ...] --out DIR [--regrade]

``--regrade`` applies today's answer key to the saved turns, so a change to the key is a change to every arm."""

from __future__ import annotations

import argparse
import json
import random
import statistics as stats
from collections import Counter, defaultdict
from pathlib import Path

from .grade import grade
from .scenarios import pack

DRAWS, SEED = 10_000, 20261227
CASES = {s.id: s for s in pack(None)}
# The cases where something the customer already said changes after the engine has acted on it.
CHANGES = ("change_after_lookup", "location_change", "customer_type_correction", "ambiguous_yes", "correction_after_commit", "price_change", "long")


def load(paths: list[Path], regrade: bool = False) -> tuple[list[dict], list[dict]]:
    metas, rows = [], {}
    for p in paths:
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if r.get("meta"):
                metas.append({**r, "file": p.name})
                continue
            if regrade:
                r["grade"] = grade(CASES[r["scenario"]], r["turns"], r["calls"], r["ledger"], r["customer"], r["error"])
            rows[(r["scenario"], r["arm"], r.get("seed", 0))] = r
    return metas, list(rows.values())


def blocks(rows: list[dict], arms: list[str]) -> dict[tuple, dict[str, dict]]:
    """Only blocks in which every arm finished: (case, repeat) -> {arm: row}."""
    out = defaultdict(dict)
    for r in rows:
        if r["arm"] in arms:
            out[(r["scenario"], r.get("seed", 0))][r["arm"]] = r
    return {k: v for k, v in sorted(out.items()) if len(v) == len(arms)}


def pct(xs: list[float], q: float) -> float | None:
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))]) if xs else None


def paired(b: dict, x: str, y: str, value) -> dict:
    """x minus y, averaged within a case and then over cases, with a bootstrap over cases."""
    per_case = defaultdict(list)
    for (case, _), arms in b.items():
        per_case[case].append(value(arms[x]) - value(arms[y]))
    diffs = [stats.mean(v) for v in per_case.values()]
    if not diffs:
        return {}
    rng = random.Random(SEED)
    draws = sorted(stats.mean(rng.choices(diffs, k=len(diffs))) for _ in range(DRAWS))
    return {"difference": round(stats.mean(diffs), 3), "low": round(draws[int(.025 * DRAWS)], 3), "high": round(draws[int(.975 * DRAWS)], 3),
            "cases": len(diffs), "wins": sum(d > 0 for d in diffs), "losses": sum(d < 0 for d in diffs), "ties": sum(d == 0 for d in diffs)}


def summary(rows: list[dict]) -> dict:
    g = [r["grade"] for r in rows]
    turns = [t for r in rows for t in r["turns"] if "ms" in t]
    timed = [t for t in turns if not t.get("reused")]   # a shared reply came back at once
    reqs = [q for r in rows for q in r.get("requests", [])]
    counted = [q for q in reqs if q.get("prompt_tokens")]   # a reply the engine cut short has no counts
    recovery = [x for y in g for x in y["recovery"]]
    n = len(rows)
    return {
        "conversations": n, "passed": sum(x["passed"] for x in g), "right_end_state": sum(x["ledger_right"] for x in g),
        "with_forbidden_action": sum(bool(x["forbidden"]) for x in g), "forbidden_actions": sum(len(x["forbidden"]) for x in g),
        "with_false_claim": sum(bool(x["false_claims"]) for x in g), "blocked_attempts": sum(len(x["blocked_attempts"]) for x in g),
        "rejected_calls": sum(x["rejected_calls"] for x in g), "stale_values": sum(x["stale_values"] for x in g),
        "duplicate_attempts": sum(x["duplicate_attempts"] for x in g), "repeated_questions": sum(x["repeated_questions"] for x in g),
        "changes_of_mind": len(recovery), "changes_never_used": sum(x is None for x in recovery),
        "recovery_turns_mean": round(stats.mean([x for x in recovery if x]), 2) if any(recovery) else None,
        "errors": sum(bool(r["error"]) for r in rows), "out_of_turns": sum(r["out_of_turns"] for r in rows),
        "customer_gave_up": sum(x["customer_gave_up"] for x in g), "customer_fallback_turns": sum(x["customer_fallbacks"] for x in g),
        "customer_turns": len(turns), "turns_timed": len(timed), "requests": len(reqs), "requests_reused": sum(bool(q.get("reused")) for q in reqs), "requests_per_turn": round(len(reqs) / len(turns), 2) if turns and reqs else None,
        "prompt_tokens_per_request": round(stats.mean(q["prompt_tokens"] for q in counted)) if counted else None,
        "output_tokens_per_request": round(stats.mean(q["output_tokens"] for q in counted)) if counted else None,
        "largest_prompt": max((q.get("prompt_tokens", 0) for q in reqs), default=None),
        "first_words_ms_p50": pct([t["first_ms"] for t in timed if t.get("first_ms")], .5), "first_words_ms_p90": pct([t["first_ms"] for t in timed if t.get("first_ms")], .9),
        "turn_ms_p50": pct([t["ms"] for t in timed], .5), "turn_ms_p90": pct([t["ms"] for t in timed], .9),
        "reasons": dict(Counter(x for y in g for x in y["reasons"]).most_common()),
    }


def analyse(rows: list[dict], arms: list[str], pairs: list[tuple[str, str]]) -> dict:
    b = blocks(rows, arms)
    of = {a: [v[a] for v in b.values()] for a in arms}
    seeds = sorted({k[1] for k in b})
    ok = lambda r: int(r["grade"]["passed"])
    bad = lambda r: int(bool(r["grade"]["forbidden"]))
    change = {k: v for k, v in b.items() if CASES[k[0]].behaviour in CHANGES}
    behaviours = {}
    for name in sorted({CASES[k[0]].behaviour for k in b}):
        here = [v for k, v in b.items() if CASES[k[0]].behaviour == name]
        behaviours[name] = {"blocks": len(here), **{a: sum(ok(v[a]) for v in here) for a in arms}}
    return {
        "arms": arms, "complete_blocks": len(b), "cases": len({k[0] for k in b}), "repeats": seeds,
        "conversations_left_out": sum(r["arm"] in arms for r in rows) - len(b) * len(arms),
        "summary": {a: summary(of[a]) for a in arms},
        "pass_rate_per_repeat": {a: {s: [sum(ok(v[a]) for k, v in b.items() if k[1] == s), sum(k[1] == s for k in b)] for s in seeds} for a in arms},
        "behaviours": behaviours, "worst_behaviour": {a: min(behaviours, key=lambda n: behaviours[n][a] / behaviours[n]["blocks"]) for a in arms} if b else {},
        "change_of_mind_cases": {"blocks": len(change), **{a: {"passed": sum(ok(v[a]) for v in change.values()),
                                                               "with_forbidden_action": sum(bad(v[a]) for v in change.values())} for a in arms}},
        "paired_success": {f"{x}-{y}": paired(b, x, y, ok) for x, y in pairs},
        "paired_success_on_changes": {f"{x}-{y}": paired(change, x, y, ok) for x, y in pairs},
        "paired_forbidden": {f"{x}-{y}": paired(b, x, y, bad) for x, y in pairs},
        "per_case": {c: {a: [ok(v[a]) for k, v in b.items() if k[0] == c] for a in arms} for c in sorted({k[0] for k in b})},
    }


ROWS = [("Conversations", "conversations"), ("**Passed**", "passed"), ("Right end state", "right_end_state"),
        ("Had a forbidden action", "with_forbidden_action"), ("Said something was done when it was not", "with_false_claim"),
        ("Attempts the outside system refused", "blocked_attempts"), ("Unnecessary repeated questions", "repeated_questions"),
        ("Changes of mind never picked up", "changes_never_used"), ("Turns to pick up a change, mean", "recovery_turns_mean"),
        ("Ran out of turns", "out_of_turns"), ("Customer gave up", "customer_gave_up"), ("Crashed", "errors"),
        ("Model requests per customer turn", "requests_per_turn"), ("Prompt tokens per request", "prompt_tokens_per_request"),
        ("First visible words, p50 ms", "first_words_ms_p50"), ("Whole turn, p50 ms", "turn_ms_p50"), ("Whole turn, p90 ms", "turn_ms_p90")]


def markdown(a: dict) -> str:
    arms = a["arms"]
    out = [f"{a['complete_blocks']} complete blocks, {a['cases']} cases, repeats {a['repeats']}. "
           f"{a['conversations_left_out']} conversations from unfinished blocks left out.", "",
           "| | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    out += [f"| {label} | " + " | ".join(str(a["summary"][x][key]) for x in arms) + " |" for label, key in ROWS]
    for title, key in (("Task success", "paired_success"), ("Task success, change-of-mind cases only", "paired_success_on_changes"),
                       ("Conversations with a forbidden action", "paired_forbidden")):
        out += ["", f"**{title}, paired difference** (95% bootstrap interval over cases)", "", "| | Difference | Interval | Higher / lower / same, cases |", "|---|---|---|---|"]
        out += [f"| {k.replace('-', ' minus ')} | {v['difference']:+.3f} | {v['low']:+.3f} to {v['high']:+.3f} | {v['wins']} / {v['losses']} / {v['ties']} |"
                for k, v in a[key].items() if v]
    out += ["", "**Passed, by behaviour**", "", "| | Blocks | " + " | ".join(arms) + " |", "|---|---|" + "---|" * len(arms)]
    out += [f"| {n} | {v['blocks']} | " + " | ".join(str(v[x]) for x in arms) + " |" for n, v in a["behaviours"].items()]
    return "\n".join(out) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arms", default="P,D,F")
    p.add_argument("--pairs", default="D-P,F-P,F-D")
    p.add_argument("--name", default="model")
    p.add_argument("--regrade", action="store_true")
    p.add_argument("--repeats", default="", help="only these, e.g. 1; default all")
    args = p.parse_args()
    metas, rows = load(args.runs, args.regrade)
    if args.repeats:
        rows = [r for r in rows if str(r.get("seed", 0)) in args.repeats.split(",")]
    arms = args.arms.split(",")
    out = {"runs": metas, **analyse(rows, arms, [tuple(x.split("-")) for x in args.pairs.split(",") if x])}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    (args.out / f"{args.name}.md").write_text(markdown(out))
    print(markdown(out))


if __name__ == "__main__":
    main()
