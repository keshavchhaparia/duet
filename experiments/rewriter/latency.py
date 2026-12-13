"""CPU latency of rcd1 vs the student, single conversations, 2 ORT threads, after warm-up.

    uv run python experiments/rewriter/latency.py [n_conversations]

Rewriters are INTERLEAVED per conversation (rcd1, int8, fp32 on the same turn, then the next),
so background load on a shared machine hits all of them alike; the ratio is the reliable number,
absolute milliseconds move with load. Output: data/latency.json.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import random
import sys
import time

from common import DATA, MODEL_DIR
from domains import DOMAINS
from query_eval import kbtrigger, load, pct
from student import StudentRewriter

WARMUP = 20


def main(n):
    cases = [c for d in DOMAINS for c in load(d) if c["need_kb"] and c["gen_need_kb"] and c["gold"]]
    random.Random(3).shuffle(cases)
    cases = cases[:n]
    fns = {"rcd1": kbtrigger().rewrite,
           "student-int8": StudentRewriter(MODEL_DIR, threads=2).rewrite,
           "student-fp32": StudentRewriter(MODEL_DIR / "fp32", threads=2).rewrite}
    for c in cases[:WARMUP]:
        for fn in fns.values():
            fn(c["messages"])
    lat = {k: [] for k in fns}
    for c in cases:
        for k, fn in fns.items():
            t0 = time.perf_counter(); fn(c["messages"]); lat[k].append((time.perf_counter() - t0) * 1000)
    load_avg = os.getloadavg()[0]
    out = {k: {"p50": pct(v, 50), "p95": pct(v, 95), "mean": round(sum(v) / len(v), 1)} for k, v in lat.items()}
    out["n"], out["load_avg_1m"] = len(cases), round(load_avg, 1)
    print(json.dumps(out))
    (DATA / "latency.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 400)
