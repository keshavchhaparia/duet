"""Rewriters by call shape, on businesses no rewriter trained on: does the right article come back?

The 8-domain synthetic eval (eval_v3.py) has few of the shapes the rewriter is weakest on. This scores
every conversation of the held-out dev businesses (common.DEV_BUSINESSES_ALL: v1, v2 and v5 dev sets,
never in any training split) against that business's own generated KB (data/v4/kb, and data/v5/kb whose
product businesses are manual pages in PDF-converter style), by shape: rambling, vague openings,
ASR-garbled, workflow short answers, transfers, details only, follow-ups, ...

Each rewriter runs inside QueryPlanner as on a call (written form, token cap, trim_repeats, keep_numbers),
interleaved per conversation. Query modes as prefetch builds them: `+turn` (rewrite + caller's words) and
`alone`. Score: hit@3 (a chunk of the topic's article in the top 3) and MRR@5, with the fixed retriever of
every rewriter eval (bge-small + BM25). Transfer shapes are reported but their "right article" is only the
topic's page, so read them as a sanity check.

    uv run python experiments/rewriter/eval_shapes.py duet-v4 v5a=data/export/v5a   -> data/eval_shapes.json
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import sys
import time
from collections import defaultdict

import numpy as np

from common import BUSINESSES_V5_MANUAL, DATA, DATA_V2, DATA_V4, DATA_V5, DEV_BUSINESSES_ALL, ROOT
from eval_v3 import register, with_turn
from duet.config import load_settings
from duet.knowledge.planner import Plan, QueryPlanner, conversation
from v4 import ArticleKB

SOURCES = [(DATA / "convos.jsonl", DATA_V4 / "kb"), (DATA_V2 / "convos.jsonl", DATA_V4 / "kb"),
           (DATA_V5 / "convos.jsonl", DATA_V5 / "kb")]
WARMUP = 10


def cases():
    rows = []
    for convos, kb in SOURCES:
        if convos.exists():
            rows += [r | {"kb": kb} for r in map(json.loads, convos.open())
                     if r["business"] in DEV_BUSINESSES_ALL and (kb / r["business"] / f"{r['topic_id']}.md").exists()]
    return rows


def main(specs):
    names = [register(s) for s in specs]
    cfg = load_settings()
    planners = {n: QueryPlanner(ROOT / "models", threshold=cfg.kb_gate_threshold, rewriter=n, threads=2,
                                max_tokens=cfg.kb_rewrite_max_tokens) for n in names}
    rows = cases()
    by_kb = defaultdict(list)
    for r in rows:
        by_kb[(r["kb"], r["business"])].append(r)
    scores = defaultdict(lambda: defaultdict(list))  # shape -> "name mode" -> reciprocal ranks
    lat = {n: [] for n in names}
    samples = []
    warm = 0
    for (kb, business), group in sorted(by_kb.items()):
        index = ArticleKB(kb / business)
        style = "manual" if business in BUSINESSES_V5_MANUAL else "help"
        for r in group:
            turns = conversation(r["messages"])
            qs = {}
            for n in names:
                plan = Plan(need_kb=True, gate_prob=1.0, turns=turns)
                t0 = time.perf_counter()
                qs[n] = planners[n].rewrite(plan)
                if warm >= WARMUP:
                    lat[n].append((time.perf_counter() - t0) * 1000)
            warm += 1
            for n, q in qs.items():
                for mode, query in (("+turn", with_turn(q, turns[-1]["content"])), ("alone", q or turns[-1]["content"])):
                    k = index.rank(query, r["topic_id"])
                    scores[r["shape"]][f"{n} {mode}"].append(1 / k if k else 0.0)
                    scores["ALL"][f"{n} {mode}"].append(1 / k if k else 0.0)
                    if mode == "+turn":
                        scores[f"kb:{style}"][f"{n} {mode}"].append(1 / k if k else 0.0)
            if len(samples) < 400 and r["shape"] in ("rambling", "rambling_asr", "vague_opening", "vague_followup"):
                samples.append({"shape": r["shape"], "caller": turns[-1]["content"], **qs})
        print(business, len(group), flush=True)
    out = {"names": names, "n_turns": len(rows), "by_shape": {}}
    for shape, cols in sorted(scores.items()):
        n = len(next(iter(cols.values())))
        out["by_shape"][shape] = {"n": n, **{c: {"hit@3": round(float(np.mean([v >= 1 / 3 for v in xs])), 3),
                                                  "mrr": round(float(np.mean(xs)), 3)} for c, xs in cols.items()}}
    out["latency_ms"] = {n: {"p50": round(float(np.percentile(v, 50)), 1), "p95": round(float(np.percentile(v, 95)), 1)}
                         for n, v in lat.items()}
    out["samples"] = samples[::8]
    f = DATA / "eval_shapes.json"
    prev = json.loads(f.read_text()) if f.exists() else {}
    prev[" ".join(specs)] = out
    f.write_text(json.dumps(prev, indent=1))
    for shape, v in out["by_shape"].items():
        print(f"{shape:22s} n={v['n']:5d} " + "  ".join(f"{c}: {m['hit@3']:.3f}/{m['mrr']:.3f}"
                                                         for c, m in v.items() if c != "n"))
    print("LATENCY", json.dumps(out["latency_ms"]))


if __name__ == "__main__":
    main(sys.argv[1:] or ["duet-v4"])
