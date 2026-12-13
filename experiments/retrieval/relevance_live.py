"""The relevance model on the demo's own KB: live Tillwave turns, real Quarry hits, judged.

relevance_model.py is trained and cross-validated on five synthetic KBs. The demo page runs on a
different one (the Tillwave terminal guide, PDF-derived chunks), so this checks the score and the
page's cutoff where they are seen. Turns come from experiments/gate/data/live.jsonl; each query is
built as prefetch builds it (rewrite+turn); hits come from a running Duet's Studio search.

    SEARCH_URL=https://<host>/api/studio/kbs/<kb id>/search SEARCH_AUTH=user:pass \
        uv run python experiments/retrieval/relevance_live.py      # -> data/relevance_live.jsonl + report
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import httpx
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]

from relevance_cutoff import CONCURRENCY, DATA, JUDGE, JUDGE_PROMPT, TOP_K, separation  # noqa: E402

OUT = DATA / "relevance_live.jsonl"


def build() -> list[dict]:
    from duet.knowledge.planner import QueryPlanner
    planner = QueryPlanner(ROOT / "models", threshold=0.0)
    auth = tuple(os.environ["SEARCH_AUTH"].split(":", 1))
    rows = []
    with httpx.Client(auth=auth, timeout=30) as http:
        for case in map(json.loads, (HERE.parent / "gate" / "data" / "live.jsonl").open()):
            plan = planner.gate(case["messages"])
            rewritten = planner.rewrite(plan) or ""
            query = rewritten if plan.raw.lower() in rewritten.lower() else f"{rewritten} {plan.raw}".strip()
            hits = http.get(os.environ["SEARCH_URL"], params={"q": query, "k": TOP_K}).json()["hits"]
            for rank, h in enumerate(hits):
                rows.append({"id": f"{case['id']}/{rank}", "messages": case["messages"][-6:], "query": query,
                             "rank": rank, "text": h["text"]})
    return rows


def judge(rows: list[dict]) -> None:
    from dotenv import load_dotenv
    from openai import AsyncOpenAI
    from query_eval import transcript
    load_dotenv(ROOT / ".env")
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(CONCURRENCY)

    async def one(r):
        async with sem:
            for _ in range(3):
                try:
                    res = await client.responses.create(
                        model=JUDGE[0], instructions=JUDGE_PROMPT, reasoning={"effort": JUDGE[1]},
                        input=f"{transcript(r['messages'])}\n\nPassage:\n{r['text']}", max_output_tokens=400)
                    word = res.output_text.strip().lower()
                    if word.startswith(("yes", "no")):
                        r["helps"] = word.startswith("yes")
                        return
                except Exception as e:
                    print("retry:", type(e).__name__, str(e)[:100], flush=True)

    async def run():
        await asyncio.gather(*[one(r) for r in rows])

    asyncio.run(run())


def main() -> None:
    from duet.knowledge.relevance import RelevanceScorer
    rows = [json.loads(line) for line in OUT.open()] if OUT.exists() else build()
    todo = [r for r in rows if "helps" not in r]
    if todo:
        judge(todo)
    scorer = RelevanceScorer(ROOT / "models" / "relevance", threads=2)
    for i in range(0, len(rows), TOP_K):
        group = rows[i:i + TOP_K]
        for r, s in zip(group, scorer.score(group[0]["messages"], [r["text"] for r in group])):
            r["relevance"] = s
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))
    rows = [r for r in rows if "helps" in r]
    s, y = np.array([r["relevance"] for r in rows]), np.array([r["helps"] for r in rows])
    turns = {}
    for r in rows:
        turns.setdefault(r["id"].rsplit("/", 1)[0], []).append(r)
    report = {"hits": len(rows), "help": int(y.sum()),
              "auc": round(float((s[y][:, None] > s[~y][None, :]).mean()), 3),
              "best": separation(s, y, np.zeros(len(rows), bool))}
    for cut in (0.1, 0.2, 0.3, 0.4, 0.5):
        shown = s >= cut
        report[f"@{cut}"] = {
            "precision": round(float(y[shown].mean()), 3) if shown.any() else None,
            "recall": round(float(shown[y].mean()), 3),
            "turns_with_a_helpful_hit_showing_one": round(float(np.mean(
                [any(r["relevance"] >= cut for r in t) for t in turns.values() if any(r["helps"] for r in t)])), 3),
            "turns_with_none_helpful_showing_none": round(float(np.mean(
                [all(r["relevance"] < cut for r in t) for t in turns.values() if not any(r["helps"] for r in t)])), 3)}
    (DATA / "relevance_live_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
