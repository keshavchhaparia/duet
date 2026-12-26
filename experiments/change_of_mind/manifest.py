"""What was run, read back from the saved files: commits, model, settings, seeds, counts, hashes. No model is called.

    python -m experiments.change_of_mind.manifest FILE.jsonl... --machine "words about the machine" --out run_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def describe(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    metas, played = [r for r in rows if r.get("meta")], [r for r in rows if not r.get("meta")]
    arm = "design" if any("design" in r for r in played) else "arm"
    return {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "sessions": metas,
            "commits": sorted({r["commit"] for r in rows if r.get("commit")}),
            "rows": {k: dict(v) for k, v in {"by_arm": Counter(r[arm] for r in played),
                                             "by_seed": Counter(str(r.get("seed", "")) for r in played)}.items()},
            "cases": len({r["scenario"] for r in played}), "crashed": sum(bool(r.get("error")) for r in played)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--machine", default="")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(json.dumps({"machine": args.machine, "files": [describe(f) for f in args.files]}, indent=1, ensure_ascii=False))
    print(f"{len(args.files)} files described in {args.out}")


if __name__ == "__main__":
    main()
