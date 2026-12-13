"""duet-v2 against duet-v3 on the demo's own turns: which finds helpful hits more often?

The synthetic eval favours duet-v3 (hit@3 0.862 vs 0.849), but on live Tillwave calls it wrote
no query for confident turns and dropped key words ("every receipt comes out blank" -> "card
payments progress"). This settles it where the demo runs: every live turn gate-v2 would search
(experiments/gate/data/live.jsonl), each rewriter's query built as prefetch builds it
(rewrite+turn, an empty rewrite falls back to the turn), real hits from a running Duet, and the
relevance judge on every hit. Each rewriter is also scored alone (the rewrite as the whole query), to
see whether appending the caller's words still helps once the rewrite is good. Judged hits are reused
between runs (same turn, same passage).

    SEARCH_URL=... SEARCH_AUTH=user:pass [REWRITER_FOCUS=...] uv run python experiments/retrieval/rewriter_live.py [rewriter|name=folder ...]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]

from relevance_cutoff import DATA, TOP_K  # noqa: E402
from relevance_live import judge  # noqa: E402
from duet.knowledge.planner import DEFAULT_GATE_THRESHOLD  # noqa: E402  the production gate and bar, for every rewriter

REWRITERS = ("duet-v2", "duet-v3")
MODES = ("+turn", "alone")


def queries(planner, messages) -> dict[str, str] | None:
    """The query per mode, as prefetch builds it; None when the gate would not search."""
    plan = planner.gate(messages)
    if not plan.need_kb:
        return None
    rewritten = planner.rewrite(plan) or plan.raw
    with_turn = rewritten if plan.raw.lower() in rewritten.lower() else f"{rewritten} {plan.raw}"
    return {"+turn": with_turn, "alone": rewritten}


class TeacherV4:
    """The duet-v4 teacher's first-choice summary (an LLM call per turn): the ceiling for the student."""
    name = "teacher-v4"

    def __init__(self):
        sys.path.insert(0, str(ROOT / "experiments" / "rewriter"))
        from dotenv import load_dotenv
        from openai import OpenAI
        from duet.knowledge.planner import QueryPlanner
        from v4 import TEACHER, TEACHER_PROMPT_V4, parse_candidates
        load_dotenv(ROOT / ".env")
        self.client, self.parse, self.model, self.prompt = OpenAI(), parse_candidates, TEACHER, TEACHER_PROMPT_V4
        self.gate_only = QueryPlanner(ROOT / "models", threshold=DEFAULT_GATE_THRESHOLD)

    def gate(self, messages):
        return self.gate_only.gate(messages)

    def rewrite(self, plan):
        from query_eval import transcript
        res = self.client.responses.create(model=self.model[0], instructions=self.prompt, max_output_tokens=2000,
                                           reasoning={"effort": self.model[1]}, input=transcript(plan.turns))
        return (self.parse(res.output_text) or [""])[0]


def main(specs=REWRITERS) -> None:
    """specs: rewriter names, or name=folder for an export not in models/ (as eval_v3.py takes them). REWRITER_FOCUS
    is the agent's search instruction, seen only by rewriters trained to read one."""
    from duet.knowledge.planner import QueryPlanner
    sys.path.insert(0, str(ROOT / "experiments" / "rewriter"))
    from eval_v3 import register
    rewriters = tuple(s if s == TeacherV4.name else register(s) for s in specs)
    focus = os.getenv("REWRITER_FOCUS", "")
    planners = {r: TeacherV4() if r == TeacherV4.name else
                QueryPlanner(ROOT / "models", threshold=DEFAULT_GATE_THRESHOLD, rewriter=r, focus=focus) for r in rewriters}
    cases = [json.loads(line) for line in (HERE.parent / "gate" / "data" / "live.jsonl").open()]
    out = DATA / "rewriter_live.jsonl"
    judged = {(r["case"], r["text"]): r["helps"] for r in map(json.loads, out.open()) if "helps" in r} if out.exists() else {}
    auth = tuple(os.environ["SEARCH_AUTH"].split(":", 1))
    rows = []
    with httpx.Client(auth=auth, timeout=30) as http:
        for case in cases:
            for name, planner in planners.items():
                qs = queries(planner, case["messages"])
                for mode, q in (qs or {}).items():
                    for rank, h in enumerate(http.get(os.environ["SEARCH_URL"], params={"q": q, "k": TOP_K}).json()["hits"]):
                        row = {"id": f"{case['id']}/{name}/{mode}/{rank}", "case": case["id"], "rewriter": name,
                               "mode": mode, "messages": case["messages"][-6:], "query": q, "rank": rank, "text": h["text"]}
                        if (case["id"], h["text"]) in judged:
                            row["helps"] = judged[(case["id"], h["text"])]
                        rows.append(row)
    judge([r for r in rows if "helps" not in r])
    keep = [r for r in map(json.loads, out.open()) if r["rewriter"] not in rewriters] if out.exists() else []
    out.write_text("".join(json.dumps(r) + "\n" for r in keep + rows))
    report = json.loads((DATA / "rewriter_live_report.json").read_text()) if (DATA / "rewriter_live_report.json").exists() else {}
    for name in rewriters:
        for mode in MODES:
            turns = {}
            for r in rows:
                if r["rewriter"] == name and r["mode"] == mode and "helps" in r:
                    turns.setdefault(r["case"], []).append(r["helps"])
            words = [len(r["query"].split()) for r in rows if r["rewriter"] == name and r["mode"] == mode and r["rank"] == 0]
            report[f"{name} {mode}"] = {
                "turns": len(turns),
                "turns_with_a_helpful_hit": round(sum(any(v) for v in turns.values()) / len(turns), 3),
                "helpful_top_hit": round(sum(v[0] for v in turns.values()) / len(turns), 3),
                "helpful_hits_per_turn": round(sum(sum(v) for v in turns.values()) / len(turns), 2),
                "words_per_query": round(sum(words) / len(words), 1)}
    report = {k: v for k, v in report.items() if " " in k}  # drop the first run's one-mode entries
    (DATA / "rewriter_live_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or REWRITERS)
