"""Writes the debugger as one offline HTML file from saved conversations.

    python -m experiments.change_of_mind.demo.build --scripted before.jsonl after.jsonl [--model run.jsonl] --out demo/index.html
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

from .scenes import SHOP, STAGES, scene

HERE = Path(__file__).parent
FONTS = (("Newsreader", "200 800", "newsreader.woff2"), ("DM Mono", "400", "dm-mono-400.woff2"))

# Which saved conversation each case shows: (id, title, one line, arm, scenario, compare with this arm where it went wrong).
SCRIPTED_CASES = (
    ("monday", "Friday, then Monday", "The day changes after the calendar was checked.", "F", "appt-13", None),
    ("tuesday", "The new day is full", "Tuesday at 3 is not open, so nothing may be booked yet.", "F", "appt-14", None),
    ("question", "A question in the middle", "The customer asks about price before saying yes.", "F", "appt-11", None),
    ("timeout", "The system goes quiet", "The booking is sent and no answer comes back.", "F", "appt-19", None),
    ("yes-before", "“Yes, but Monday”, before the fix", "A yes to Friday was used for Monday.", "D", "appt-17", "F"),
    ("yes-after", "“Yes, but Monday”, after the fix", "The yes goes when the day it was for goes.", "F", "appt-17", None),
)


def load(path: Path) -> dict:
    """{(arm, scenario, seed): row}; scripted rows have no seed."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return {(r["arm"], r["scenario"], r.get("seed", 0)): r for r in rows if "scenario" in r}


def should_have(wrong: list[dict], right: list[dict], bad_turns: list[int]) -> None:
    """Puts what the corrected run did in the same turn beside the step that went wrong."""
    for turn in bad_turns:
        steps = [s for s in wrong if s["turn"] == turn]
        steps[-1 if steps[-1]["who"] != "agent" else -2]["should"] = [s["say"] if s["who"] == "agent" else s["text"] for s in right if s["turn"] == turn]


def in_words(reasons: list[str]) -> list[str]:
    """The answer key's short names ("book_appointment: no yes to this") as a visitor would say them."""
    words = {"no yes to this": "the customer never said yes to this", "wrong result": "the outside record is wrong"}
    return list(dict.fromkeys(words.get(r.split(": ")[-1], r.split(": ")[-1]) for r in reasons))


def case(cid: str, title: str, line: str, row: dict, source: str, right: dict | None = None) -> dict:
    steps = scene(row)
    if right:
        should_have(steps, scene(right), sorted({f["turn"] for f in row["grade"]["forbidden"]}))
    return {"id": cid, "title": title, "line": line, "source": source, "stages": [n for n, _ in STAGES[row["workflow"]]],
            "shop": SHOP[row["workflow"]], "scenario": row["scenario"], "passed": row["grade"]["passed"], "reasons": in_words(row["grade"]["reasons"]), "steps": steps}


def page(cases: list[dict]) -> str:
    fonts = "\n".join(f"@font-face{{font-family:'{family}';font-weight:{weight};font-display:swap;src:url(data:font/woff2;base64,"
                      f"{base64.b64encode((HERE / 'fonts' / name).read_bytes()).decode()}) format('woff2')}}" for family, weight, name in FONTS)
    data = json.dumps(cases, ensure_ascii=False).replace("</", "<\\/")
    return (HERE / "page.html").read_text().replace("/*FONTS*/", fonts).replace("/*CASES*/", data)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scripted", nargs=2, required=True, metavar=("BEFORE", "AFTER"))
    p.add_argument("--model", default="", help="a saved model run")
    p.add_argument("--model-cases", default="", help="JSON list of [id, title, line, arm, scenario, seed, arm to show beside a mistake or null]")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    before, after = (load(Path(f)) for f in args.scripted)
    rows = {**before, **after}
    cases = [case(cid, title, line, rows[arm, sid, 0], "scripted", rows[right, sid, 0] if right else None)
             for cid, title, line, arm, sid, right in SCRIPTED_CASES]
    if args.model:
        runs = load(Path(args.model))
        cases += [case(cid, title, line, runs[arm, sid, seed], "model", runs[right, sid, seed] if right else None)
                  for cid, title, line, arm, sid, seed, right in json.loads(Path(args.model_cases).read_text())]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(page(cases))
    print(f"{args.out}: {len(cases)} cases")


if __name__ == "__main__":
    main()
