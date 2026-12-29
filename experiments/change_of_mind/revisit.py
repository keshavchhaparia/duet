"""Which saved conversations would today's customer have played differently?

After a repair to the customer, a saved conversation still counts only if the customer, given the same agent words,
says and means exactly the same. The rest are set aside, whole blocks at a time, and played again.

    python -m experiments.change_of_mind.revisit RUN.jsonl --keep KEPT.jsonl --aside ASIDE.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .scenarios import pack

CASES = {s.id: s for s in pack(None)}


def same(row: dict) -> bool:
    person, booked = CASES[row["scenario"]].person(), False
    for t in row["turns"]:
        said = person.next(t["agent_before"], committed=booked)
        if said is None or (said.text, said.gives, sorted(said.acts)) != (t["said"], t["gives"], t["acts"]):
            return False
        booked = bool(t["ledger"])
    return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--keep", type=Path, required=True)
    p.add_argument("--aside", type=Path, required=True)
    args = p.parse_args()
    rows = [json.loads(line) for line in args.run.read_text().splitlines()]
    played = [r for r in rows if "scenario" in r]
    changed = {(r["scenario"], r["seed"]) for r in played if not same(r)}
    kept = [r for r in rows if "scenario" not in r or (r["scenario"], r["seed"]) not in changed]
    aside = [r for r in played if (r["scenario"], r["seed"]) in changed]
    for path, part in ((args.keep, kept), (args.aside, aside)):
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part))
    print(f"{len(played)} conversations: {len(aside)} set aside from {len(changed)} blocks: {', '.join(sorted(c for c, _ in changed))}")


if __name__ == "__main__":
    main()
