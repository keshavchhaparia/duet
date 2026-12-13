"""Teach the relevance model the demo's own KB (the Tillwave terminal guide) from synthetic calls.

Trained on five synthetic markdown KBs, the relevance model reads the Tillwave guide's PDF-derived
chunks poorly (AUC 0.74 on live demo turns, as weak as off-the-shelf rerankers). This writes whole
synthetic calls about the guide's OTHER sections (TOPICS: not the receipts, tamper or refund
stories the demo records, which stay the test set in relevance_live.py), takes every caller turn
gate-v2 would search, fetches its real hits from a running Duet and has the judge label them. The
rows join data/relevance_hits.jsonl as domain "tillwave", used for training only.

    SEARCH_URL=... SEARCH_AUTH=user:pass uv run python experiments/retrieval/relevance_adapt.py calls 160
    SEARCH_URL=... SEARCH_AUTH=user:pass uv run python experiments/retrieval/relevance_adapt.py hits
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import sys
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT), str(HERE.parent / "gate")]

from relevance_cutoff import DATA, HITS, TOP_K  # noqa: E402

CALLS = DATA / "tillwave_calls.jsonl"
DOMAIN = "tillwave"
GATE_THRESHOLD = 0.05  # the live default: only turns the gate would search get hits on the page
AGENT = "Alex, a merchant support agent for Tillwave, which makes the Move/3500 portable card terminal"
TOPICS = [
    "charging the terminal battery and the charging base, how long a charge lasts",
    "replacing the battery or the battery will not hold a charge",
    "taking a contactless payment, or contactless not working for a card or phone",
    "a keyed (card not present) sale typed in by hand",
    "the chip card reader not reading cards, inserting the card the right way",
    "swiping a magnetic stripe card",
    "running the end of day report and what it shows",
    "what the function keys and keyboard keys do",
    "switching the terminal on and off, it will not turn on",
    "the SAM and SIM card slots, installing or swapping a SIM",
    "the micro SD memory card",
    "using the power supply and the micro USB connection",
    "setting up a new terminal out of the box, what is in the box",
    "changing or forgetting the supervisor password",
]


def calls(n: str) -> None:
    from gen_calls import job, write_calls
    rng = random.Random(21)
    jobs = [job(rng, f"tw-{i:04d}", AGENT, rng.choice(TOPICS)) for i in range(int(n))]
    asyncio.run(write_calls(jobs, CALLS))


def hits() -> None:
    from duet.knowledge.planner import QueryPlanner
    from relevance_cutoff import label
    planner = QueryPlanner(ROOT / "models", threshold=GATE_THRESHOLD)
    auth = tuple(os.environ["SEARCH_AUTH"].split(":", 1))
    have = {json.loads(line)["id"] for line in HITS.open()}
    rows = []
    with httpx.Client(auth=auth, timeout=30) as http:
        for call in map(json.loads, CALLS.open()):
            for i, m in enumerate(call["messages"]):
                if m["role"] != "user" or i == 0 or f"{DOMAIN}/{call['id']}-{i}/0" in have:
                    continue
                msgs = call["messages"][:i + 1]
                plan = planner.gate(msgs)
                if not plan.need_kb:
                    continue
                rewritten = planner.rewrite(plan) or ""
                query = rewritten if plan.raw.lower() in rewritten.lower() else f"{rewritten} {plan.raw}".strip()
                for rank, h in enumerate(http.get(os.environ["SEARCH_URL"], params={"q": query, "k": TOP_K}).json()["hits"]):
                    rows.append({"id": f"{DOMAIN}/{call['id']}-{i}/{rank}", "domain": DOMAIN, "need_kb": True,
                                 "shape": "call", "rank": rank, "messages": msgs[-6:], "query": query,
                                 "text": h["text"], "gold": False})
    with HITS.open("a") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"{len(rows)} Tillwave hits added", flush=True)
    label()


if __name__ == "__main__":
    {"calls": calls, "hits": hits}[sys.argv[1]](*sys.argv[2:])
