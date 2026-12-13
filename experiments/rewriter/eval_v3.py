"""duet-v3 against duet-v2 through the production planner path, on the synthetic voice domains.

    uv run python experiments/rewriter/eval_v3.py duet-v2 duet-v3
    uv run python experiments/rewriter/eval_v3.py duet-v2 runA=data/export/v3-flan   # an unshipped export

Unlike eval_student.py (bare student), each rewriter here runs inside QueryPlanner exactly as a call
does: turns cleaned and written as digits (planner.conversation), the config's token cap
(kb_rewrite_max_tokens), trim_repeats, keep_numbers. Both rewriters are interleaved per conversation
on 2 threads after warm-up, so machine load hits them alike.

Measured, on every domain in domains.DOMAINS:
  * hit@3 on KB turns (need_kb, gen_need_kb, gold) for `rewrite` and `rewrite+turn` exactly as
    prefetch.py builds them. An empty rewrite counts as a miss in `rewrite` mode (prefetch would
    search nothing) and as the caller's words alone in `rewrite+turn`.
  * "no search" rate: empty rewrites on KB turns (should be ~0) and on no-search turns
    (acknowledgements, thanks/closings, hold on, small talk, repeat), in all and in the ones the
    gate lets through at the config threshold (the turns where it matters).
  * query shape: words, share ending on a dangling word, share with a cut-off identifier ("CASE-").
  * spoken filler: share of queries with a filler word, on the KB turns as written and with each
    caller turn wrapped in filler and apologies ("yeah so um sorry, <turn>, you know"), plus hit@3 on
    the wrapped turns. The word list is only a probe here; the model has none.
  * continuation probes: each KB turn whose agent line is a statement, with the caller's turn swapped
    for "Sorry. Go on.", "okay, next", "yeah, I'm with you" and the like (unseen businesses).
  * held-out v3 kinds: conversations of the dev businesses (never trained on) by generated kind, the
    student's empty rate next to the teacher's.
  * rewrite latency p50/p95.
  * 20 before/after samples (seeded) plus the demo-page goodbye.
Retriever fixed as in every earlier table (query_eval.Retriever: bge-small + BM25, RRF).
Output: data/eval_v3.json.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # before numpy: fair 2-thread timing
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import random
import re
import sys
import time

import numpy as np

from common import DATA, DATA_V3, DEV_BUSINESSES, DEV_BUSINESSES_V2, ROOT
from domains import DOMAINS
from query_eval import Retriever, load, pct
from duet.config import load_settings
import duet.knowledge.planner as planner_mod
from duet.knowledge.planner import Plan, QueryPlanner, conversation

WARMUP = 10
NO_SEARCH_SHAPES = {"ack", "info", "social", "hold", "repeat"}  # the eval set's turns that need no lookup
DANGLING = {"and", "or", "for", "including", "the", "a", "an", "of", "to", "with", "whether", "in", "on", "about"}
CUT_ID = re.compile(r"\b[A-Za-z]+-(?:\s|,|$)")  # "CASE-" with its digits gone
FILLER = re.compile(r"\b(yeah|yep|um+|uh+|erm|actually|basically|sorry|you know|i mean|kind of|sort of)\b", re.I)
WRAPS = [("yeah so um sorry, ", ""), ("okay so basically, like, ", ", you know"),
         ("um yeah actually i was gonna ask, ", ", sorry"), ("sorry, yeah, so ", ", yeah")]
CONTINUATIONS = ["Sorry. Go on.", "okay, next", "yeah, I'm with you", "sorry, carry on", "mm-hm, keep going",
                 "right, okay", "sorry I cut you off, continue", "uh huh, and then"]
N_SAMPLES, N_NO_SEARCH_SAMPLES = 20, 5  # before/after samples, of which no-search turns

# The demo-page turn that started this work (agent line reconstructed; the caller's words are as heard).
DEMO = [{"role": "assistant", "content": "I've logged case CASE-20417 for a replacement terminal. Our team will call you "
                                         "within 4 business hours to confirm the serial number. Is there anything else?"},
        {"role": "user", "content": "Yeah, that'd be good. Thanks. I've got the reference, so I'll wait to hear from "
                                    "them. Cheers for sorting it so quickly. Goodbye."}]


def with_turn(q: str, raw: str) -> str:
    """prefetch.py `rewrite+turn`."""
    return q if raw.lower() in q.lower() else f"{q} {raw}".strip()


def shape_stats(queries: list[str]) -> dict:
    made = [q for q in queries if q]
    return {"words_mean": round(float(np.mean([len(q.split()) for q in made])), 1) if made else 0,
            "words_p95": pct([len(q.split()) for q in made], 95),
            "dangling_end": round(sum(q.split()[-1].lower().strip(",.") in DANGLING for q in made) / max(1, len(made)), 3),
            "cut_identifier": round(sum(bool(CUT_ID.search(q)) for q in made) / max(1, len(made)), 3)}


def filler_rate(queries: list[str]) -> float:
    return round(sum(bool(FILLER.search(q)) for q in queries) / max(1, len(queries)), 3)


def held_out_kinds(rewrite, names) -> dict:
    """Empty rate by generated kind on the v3 conversations of the dev businesses (held out from training)."""
    dev_b = DEV_BUSINESSES | DEV_BUSINESSES_V2
    teacher = {r["id"]: r["query"] for r in map(json.loads, (DATA_V3 / "pairs.jsonl").open())}
    rows = [r for r in map(json.loads, (DATA_V3 / "convos.jsonl").open()) if r["business"] in dev_b and r["id"] in teacher]
    by_kind: dict = {}
    for r in rows:
        turns = conversation(r["messages"])
        k = by_kind.setdefault(r["shape"], {"n": 0, "teacher": 0, **{n: 0 for n in names}})
        k["n"] += 1
        k["teacher"] += not teacher[r["id"]]
        for n in names:
            k[n] += not rewrite(n, turns)
    return {kind: {"n": v["n"], **{f"{x} empty": round(v[x] / v["n"], 3) for x in ("teacher", *names)}}
            for kind, v in sorted(by_kind.items())}


def register(spec: str) -> str:
    """'duet-v2' as is; 'name=folder' (an export not in models/) is added to the planner's rewriters for this run."""
    if "=" not in spec:
        return spec
    name, folder = spec.split("=", 1)
    planner_mod.DISTILLED[name] = os.path.relpath((ROOT / "experiments/rewriter" / folder).resolve(), ROOT / "models")
    planner_mod.REWRITERS = (*planner_mod.REWRITERS, name)
    return name


def main(specs: list[str]):
    names = [register(s) for s in specs]
    cfg = load_settings()  # env defaults; .env is not read here
    planners = {n: QueryPlanner(ROOT / "models", threshold=cfg.kb_gate_threshold, rewriter=n, threads=2,
                                max_tokens=cfg.kb_rewrite_max_tokens) for n in names}
    gate = planners[names[0]]

    def rewrite(n, turns):
        return planners[n].rewrite(Plan(need_kb=True, gate_prob=1.0, turns=turns))

    out = {"names": names, "token_cap": cfg.kb_rewrite_max_tokens, "gate_threshold": cfg.kb_gate_threshold,
           "hit@3": {}, "no_search": {}, "shape": {}, "latency_ms": {}, "samples": [], "filler": {}, "continuation": {}}
    wrapped_qs = {n: [] for n in names}
    cont = {n: {c: [] for c in CONTINUATIONS} for n in names}
    lat = {n: [] for n in names}
    every = {n: [] for n in names}
    pool, neg_pool = [], []  # (domain, turns, {name: query}) for the before/after sample
    neg_all = {n: [] for n in names}
    neg_gated = {n: [] for n in names}
    for d in DOMAINS:
        cases = load(d)
        pos = [c for c in cases if c["need_kb"] and c["gen_need_kb"] and c["gold"]]
        neg = [c for c in cases if not c["need_kb"] and c["shape"] in NO_SEARCH_SHAPES]
        retr = Retriever(d)

        def hit(q, c):  # an empty query searches nothing
            return bool(q) and bool(set(retr.search(q)) & set(c["gold"]))

        for c in pos[:WARMUP]:
            for n in names:
                rewrite(n, conversation(c["messages"]))
        qs = {n: [] for n in names}
        for c in pos:
            turns = conversation(c["messages"])
            for n in names:  # interleaved per conversation
                t0 = time.perf_counter()
                qs[n].append(rewrite(n, turns))
                lat[n].append((time.perf_counter() - t0) * 1000)
            pool.append((d, turns, {n: qs[n][-1] for n in names}))
        row = {"n": len(pos)}
        for n in names:
            raws = [conversation(c["messages"])[-1]["content"] for c in pos]
            row[n] = round(float(np.mean([hit(q, c) for q, c in zip(qs[n], pos)])), 3)
            row[f"{n}+turn"] = round(float(np.mean([hit(with_turn(q, r), c) for q, r, c in zip(qs[n], raws, pos)])), 3)
            row[f"{n} empty"] = round(sum(not q for q in qs[n]) / len(pos), 3)
            every[n] += qs[n]
        # the same KB turns wrapped in filler: does the query stay clean, and does retrieval hold?
        wq = {n: [] for n in names}
        for i, c in enumerate(pos):
            turns = conversation(c["messages"])
            pre, post = WRAPS[i % len(WRAPS)]
            turns[-1] = {"role": "user", "content": pre + turns[-1]["content"] + post}
            for n in names:
                wq[n].append((rewrite(n, turns), turns[-1]["content"]))
        for n in names:
            row[f"{n} wrapped"] = round(float(np.mean([hit(q, c) for (q, _), c in zip(wq[n], pos)])), 3)
            row[f"{n} wrapped+turn"] = round(float(np.mean([hit(with_turn(q, r), c) for (q, r), c in zip(wq[n], pos)])), 3)
            wrapped_qs[n] += [q for q, _ in wq[n]]
        # continuation probes after an agent statement (not a question, where "go on" could mean "yes")
        statements = [c for c in pos if len(c["messages"]) >= 2 and not c["messages"][-2]["content"].rstrip().endswith("?")]
        for i, c in enumerate(statements):
            phrase = CONTINUATIONS[i % len(CONTINUATIONS)]
            turns = conversation(c["messages"][:-1] + [{"role": "user", "content": phrase}])
            for n in names:
                cont[n][phrase].append(not rewrite(n, turns))
        out["hit@3"][d] = row
        for c in neg:
            turns = conversation(c["messages"])
            passed = gate.gate(c["messages"]).need_kb
            q = {n: rewrite(n, turns) for n in names}
            for n in names:
                neg_all[n].append(not q[n])
                if passed:
                    neg_gated[n].append(not q[n])
            neg_pool.append((d, turns, q))
        print(d, json.dumps(row), flush=True)

    cols = [k for k in out["hit@3"][next(iter(DOMAINS))] if k != "n"]
    out["mean"] = {k: round(float(np.mean([out["hit@3"][d][k] for d in DOMAINS])), 3) for k in cols}
    out["worst"] = {k: round(float(np.min([out["hit@3"][d][k] for d in DOMAINS])), 3) for k in cols}
    out["no_search"] = {n: {"no_search_turns": len(neg_all[n]), "empty_on_no_search": round(float(np.mean(neg_all[n])), 3),
                            "passed_gate": len(neg_gated[n]),
                            "empty_on_no_search_past_gate": round(float(np.mean(neg_gated[n] or [0])), 3)}
                        for n in names}
    out["shape"] = {n: shape_stats(every[n]) for n in names}
    out["filler"] = {n: {"queries_with_filler": filler_rate(every[n]), "wrapped_queries_with_filler": filler_rate(wrapped_qs[n])}
                     for n in names}
    out["continuation"] = {n: {"empty": round(float(np.mean([x for v in cont[n].values() for x in v])), 3),
                               "n": sum(len(v) for v in cont[n].values()),
                               "by_phrase": {p: round(float(np.mean(v)), 3) for p, v in cont[n].items() if v}}
                           for n in names}
    out["held_out_kinds"] = held_out_kinds(rewrite, names)
    out["latency_ms"] = {n: {"p50": pct(v, 50), "p95": pct(v, 95), "n": len(v)} for n, v in lat.items()}
    rng = random.Random(7)
    picked = rng.sample(pool, N_SAMPLES - N_NO_SEARCH_SAMPLES) + rng.sample(neg_pool, N_NO_SEARCH_SAMPLES)
    demo = ("demo", conversation(DEMO), {n: rewrite(n, conversation(DEMO)) for n in names})
    out["samples"] = [{"domain": d, "agent": next((t["content"] for t in reversed(turns[:-1]) if t["role"] == "assistant"), ""),
                       "caller": turns[-1]["content"], **q} for d, turns, q in [demo, *picked]]
    for k in ("mean", "worst", "no_search", "continuation", "filler", "held_out_kinds", "shape", "latency_ms"):
        print(k.upper(), json.dumps(out[k]))
    f = DATA / "eval_v3.json"
    prev = json.loads(f.read_text()) if f.exists() else {}
    prev[" ".join(specs)] = out
    f.write_text(json.dumps(prev, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or ["duet-v2", "duet-v3"])
