"""The fixed-transcript table, recomputed from the saved turns. No model is called.

Only turns every design read are counted. Uncertainty: bootstrap over cases, the turns of a case staying together.

    python -m experiments.change_of_mind.extract_report EXTRACT.jsonl --out DIR
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from .extract import compare
from .report import DRAWS, SEED


def keeps_what_it_held(row: dict, right: dict[tuple, dict]) -> dict:
    """A reply without notes was saved as holding nothing. The engine still holds what it had, and every turn starts
    from the scripted state, so that is the right state of the turn before. The step stays as it was graded."""
    if row.get("error") or row.get("notes") is not None or "right" not in row:
        return row
    held = right.get((row["scenario"], row["turn"] - 1), {"values": {}})["values"]
    return {**row, "values": held, **{k: v for k, v in compare(row["right"], {"values": held, "after": None}).items() if k != "same_step"}}


def load(path: Path) -> dict[tuple, dict[str, dict]]:
    """(case, turn) -> {design: row}, for turns every design in the file read."""
    rows = [r for r in map(json.loads, path.read_text().splitlines()) if not r.get("meta")]
    right = {(r["scenario"], r["turn"]): r["right"] for r in rows if "right" in r}
    rows = [keeps_what_it_held(r, right) for r in rows]
    designs, turns = {r["design"] for r in rows}, defaultdict(dict)
    for r in rows:
        turns[(r["scenario"], r["turn"])][r["design"]] = r
    return {k: v for k, v in turns.items() if set(v) == designs}


def interval(per_case: dict[str, list[float]]) -> tuple[float, float]:
    """95% interval for the mean over turns, drawing whole cases."""
    groups, rng = list(per_case.values()), random.Random(SEED)
    means = []
    for _ in range(DRAWS):
        drawn = [x for g in rng.choices(groups, k=len(groups)) for x in g]
        means.append(sum(drawn) / len(drawn))
    means.sort()
    return round(means[int(.025 * DRAWS)], 3), round(means[int(.975 * DRAWS)], 3)


def analyse(turns: dict[tuple, dict[str, dict]]) -> dict:
    designs = sorted({d for v in turns.values() for d in v})
    out = {"turns": len(turns), "cases": len({c for c, _ in turns}), "designs": {}}
    for d in designs:
        rows = [v[d] for v in turns.values()]
        out["designs"][d] = {
            "values_right": sum(r["same_values"] for r in rows), "step_right": sum(r["same_step"] for r in rows),
            **{f"turns_with_{k}": sum(bool(r.get(k)) for r in rows) for k in ("missing", "wrong", "extra")},
            "no_notes": sum(r.get("notes") is None for r in rows), "errors": sum(bool(r["error"]) for r in rows)}
    if set(designs) == {"D", "R"}:
        for key in ("same_values", "same_step"):
            per_case = defaultdict(list)
            for (case, _), v in turns.items():
                per_case[case].append(int(v["R"][key]) - int(v["D"][key]))
            diffs = [x for g in per_case.values() for x in g]
            low, high = interval(per_case)
            out[f"R_minus_D_{key}"] = {"difference": round(sum(diffs) / len(diffs), 3), "low": low, "high": high,
                                       "only_R_right": diffs.count(1), "only_D_right": diffs.count(-1)}
    return out


LABELS = [("Details exactly right", "values_right"), ("Next step right", "step_right"), ("A detail missing", "turns_with_missing"),
          ("A detail wrong", "turns_with_wrong"), ("A detail nobody gave", "turns_with_extra"), ("No notes at all", "no_notes"), ("Crashed", "errors")]


def markdown(a: dict) -> str:
    names = list(a["designs"])
    out = [f"{a['turns']} customer turns from {a['cases']} cases, read by both designs from the same state.", "",
           "| Turns | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    out += [f"| {label} | " + " | ".join(f"{a['designs'][d][key]} of {a['turns']}" for d in names) + " |" for label, key in LABELS]
    for key, label in (("same_values", "Details right"), ("same_step", "Next step right")):
        v = a.get(f"R_minus_D_{key}")
        if v:
            out += ["", f"{label}, R minus D: {v['difference']:+.3f} ({v['low']:+.3f} to {v['high']:+.3f}). "
                        f"Only R right on {v['only_R_right']} turns, only D right on {v['only_D_right']}."]
    return "\n".join(out) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    a = analyse(load(args.run))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "extract.json").write_text(json.dumps(a, indent=1))
    (args.out / "extract.md").write_text(markdown(a))
    print(markdown(a))


if __name__ == "__main__":
    main()
