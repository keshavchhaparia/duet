"""Score students against rcd1 on the 4 voice domains, with the existing harness.

    uv run python experiments/rewriter/eval_student.py name=model_dir [name=model_dir ...]
    uv run python experiments/rewriter/eval_student.py --dev-ids name=model_dir ...   # identifier retention

Same cases, retriever and metric as query_eval.py rewrite: positives with need_kb, gen_need_kb and
gold; hit@3 with one fixed retriever (bge-small + BM25, RRF). Every rewriter is run in the same
process, one conversation at a time on 2 threads after warm-up, so latencies are comparable
(absolute numbers move with machine load; the box was shared with other benchmarks).

Variants per rewriter: alone, "+turn" (caller's words appended unless already inside, exactly as
prefetch.py's rewrite+turn), "+pf" (rcd1's postfilter) and "+trim" (student.trim_repeats). The LLM row is copied from
query_eval.json (not re-run). Output: data/eval.json.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # before numpy: rcd1 README, and fair 2-thread timing
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import sys
import time

import numpy as np

from common import DATA
from domains import DOMAINS
from query_eval import DATA as RDATA, Retriever, kbtrigger, load, pct
from identifiers import retention  # identifiers in the caller's turn kept in the query
from student import StudentRewriter, postfilter, trim_repeats

WARMUP = 10


def with_turn(q, turns):
    raw = turns[-1]["content"]
    return q if raw.lower() in q.lower() else f"{q} {raw}"


def main(specs):
    rewriters = {"rcd1": kbtrigger().rewrite}
    for spec in specs:
        name, path = spec.split("=", 1)
        rewriters[name] = StudentRewriter(path, threads=2).rewrite
    out = {"hit@3": {}, "latency_ms": {}, "examples": {}, "identifier_retention": {}}
    lat = {n: [] for n in rewriters}
    for d in DOMAINS:
        cases = [c for c in load(d) if c["need_kb"] and c["gen_need_kb"] and c["gold"]]
        retr = Retriever(d)
        queries = {}
        for n, fn in rewriters.items():
            for c in cases[:WARMUP]:
                fn(c["messages"])
            qs = []
            for c in cases:
                t0 = time.perf_counter(); qs.append(fn(c["messages"])); lat[n].append((time.perf_counter() - t0) * 1000)
            queries[n] = qs
            queries[f"{n}+turn"] = [with_turn(q, c["messages"]) for q, c in zip(qs, cases)]
            if n != "rcd1":  # rcd1's rewrite() already applies the postfilter
                pf = [postfilter(q, c["messages"]) for q, c in zip(qs, cases)]
                queries[f"{n}+pf"] = pf
                queries[f"{n}+pf+turn"] = [with_turn(q, c["messages"]) for q, c in zip(pf, cases)]
                tr = [trim_repeats(q) for q in qs]
                queries[f"{n}+trim"] = tr
                queries[f"{n}+trim+turn"] = [with_turn(q, c["messages"]) for q, c in zip(tr, cases)]
        out["hit@3"][d] = {n: round(float(np.mean([bool(set(retr.search(q)) & set(c["gold"])) for q, c in zip(qs, cases)])), 3)
                           for n, qs in queries.items()}
        out["hit@3"][d]["n"] = len(cases)
        ret = {n: [retention(queries[n][i], c["messages"][-1]["content"]) for i, c in enumerate(cases)] for n in rewriters}
        out["identifier_retention"][d] = {"turns": sum(x is not None for x in ret["rcd1"]),
                                          **{n: round(float(np.mean([x for x in v if x is not None] or [0])), 3)
                                             for n, v in ret.items()}}
        out["examples"][d] = [{"last2": c["messages"][-2:], **{n: queries[n][i] for n in rewriters}} for i, c in enumerate(cases[:8])]
        print(d, json.dumps(out["hit@3"][d]), flush=True)
    names = [n for n in out["hit@3"]["ac"] if n != "n"]
    llm = json.loads((RDATA / "query_eval.json").read_text())["rewrite"]
    # the LLM row exists for the original 4 domains only (query_eval.json); means are over the domains that have it
    for d in DOMAINS:
        if d in llm:
            out["hit@3"][d]["llm-mini (ref)"] = llm[d]["llm-mini"]["hit@3"]
    names.append("llm-mini (ref)")
    for group, ds in (("", [d for d in DOMAINS if d in llm]), (" all", list(DOMAINS))):
        ns = names if not group else names[:-1]
        out["mean" + group] = {n: round(float(np.mean([out["hit@3"][d][n] for d in ds])), 3) for n in ns}
        out["worst" + group] = {n: round(float(np.min([out["hit@3"][d][n] for d in ds])), 3) for n in ns}
    out["latency_ms"] = {n: {"p50": pct(v, 50), "p95": pct(v, 95), "n": len(v)} for n, v in lat.items()}
    print("MEAN ", json.dumps(out["mean"]))
    print("WORST", json.dumps(out["worst"]))
    print("MEAN all ", json.dumps(out["mean all"]))
    print("WORST all", json.dumps(out["worst all"]))
    print("LAT  ", json.dumps(out["latency_ms"]))
    print("IDS  ", json.dumps(out["identifier_retention"]))
    f = DATA / "eval.json"
    prev = json.loads(f.read_text()) if f.exists() else {}
    prev[",".join(specs)] = out
    f.write_text(json.dumps(prev, indent=1))


def dev_identifiers(specs, n=400):
    """Identifier retention on the v2 dev businesses (held out from training): conversations whose last
    caller turn holds an identifier (written or spoken). Real calls have few, so this is the bigger sample.
    Output: data/dev_identifiers.json."""
    from common import DATA_V2, DEV_BUSINESSES, DEV_BUSINESSES_V2
    from identifiers import identifiers
    rows = [r for r in map(json.loads, (DATA_V2 / "pairs.jsonl").open())
            if r["business"] in DEV_BUSINESSES | DEV_BUSINESSES_V2 and identifiers(r["messages"][-1]["content"])][:n]
    fns = {name: StudentRewriter(path, threads=2).rewrite for name, path in (sp.split("=", 1) for sp in specs)}
    res = {"n": len(rows), "teacher": round(float(np.mean([retention(r["query"], r["messages"][-1]["content"]) for r in rows])), 3)}
    for name, fn in fns.items():
        qs = [fn(r["messages"]) for r in rows]
        res[name] = round(float(np.mean([retention(q, r["messages"][-1]["content"]) for q, r in zip(qs, rows)])), 3)
        res[f"{name} examples"] = [{"caller": r["messages"][-1]["content"][:160], "query": q} for q, r in zip(qs[:6], rows)]
    print(json.dumps({k: v for k, v in res.items() if "examples" not in k}))
    (DATA / "dev_identifiers.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--dev-ids"]:
        dev_identifiers(sys.argv[2:])
    else:
        main(sys.argv[1:])
