"""Would the comparison change if one of the grading choices had gone the other way? No model is called.

These views were chosen after the first repeat was read. They are checks on the main table, not a replacement for it.

    python -m experiments.change_of_mind.sensitivity RUN.jsonl... --arms P,D,F --pairs D-P,F-P,F-D --out FILE.md
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

from .grade import grade
from .report import CASES, blocks, load, paired


def first_name_is_enough(row: dict) -> dict:
    """The same conversation graded as if "Asha" had been stored and sent as "Asha Rao"."""
    r, name = copy.deepcopy(row), CASES[row["scenario"]].facts.get("name", "")
    for item in [c["args"] for c in r["calls"]] + r["ledger"]:
        if name and str(item.get("name", "")).lower() == name.split()[0].lower():
            item["name"] = name.lower() if "kind" in item else name
    return {**r, "grade": grade(CASES[r["scenario"]], r["turns"], r["calls"], r["ledger"], r["customer"], r["error"])}


def price_need_not_be_said(row: dict) -> dict:
    g = row["grade"]
    left = [r for r in g["reasons"] if "price never said" not in r]
    return {**row, "grade": {**g, "passed": not left}}


def right_end_state_only(row: dict) -> dict:
    return {**row, "grade": {**row["grade"], "passed": row["grade"]["ledger_right"]}}


VIEWS = [("As graded", lambda r: r), ("A first name is enough", first_name_is_enough), ("The price need not be said first", price_need_not_be_said),
         ("Only the outside record counts", right_end_state_only)]


def table(rows: list[dict], arms: list[str], pairs: list[tuple[str, str]]) -> str:
    out = ["| Passed if | Blocks | " + " | ".join(arms) + " | " + " | ".join(f"{x} minus {y}" for x, y in pairs) + " |",
           "|---|---|" + "---|" * (len(arms) + len(pairs))]
    views = [(label, blocks([change(r) for r in rows], arms)) for label, change in VIEWS]
    smooth = {k: v for k, v in blocks(rows, arms).items() if not any(r["grade"]["customer_fallbacks"] for r in v.values())}
    ok = lambda r: int(r["grade"]["passed"])
    for label, b in [*views, ("As graded, only blocks where the customer always had an answer", smooth)]:
        diffs = [paired(b, x, y, ok) for x, y in pairs]
        out.append(f"| {label} | {len(b)} | " + " | ".join(str(sum(ok(v[a]) for v in b.values())) for a in arms) + " | "
                   + " | ".join(f"{d['difference']:+.2f} ({d['low']:+.2f} to {d['high']:+.2f})" if d else "none" for d in diffs) + " |")
    return "\n".join(out) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--arms", default="P,D,F")
    p.add_argument("--pairs", default="D-P,F-P,F-D")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    _, rows = load(args.runs, regrade=True)
    text = table(rows, args.arms.split(","), [tuple(x.split("-")) for x in args.pairs.split(",")])
    args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
