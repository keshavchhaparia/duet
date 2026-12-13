"""Two-part caller turns: which prefetch change gets both halves answered, without hurting normal turns?

Sets (per domain, N_PER_DOMAIN each):
  multi    gen_multipart.py cases (last turn asks two things, each part has its own gold chunk)
  control  the first KB turns of labelled.json, the same cases answer_eval.py scores (single-part turns)

Retrieval query is what Duet sends: duet-v1 rewrite + the caller's turn ("rewrite+turn"). Rewrites are
computed once and cached in data/<domain>/multipart_rewrites.json.

    retrieval  part coverage per strategy (both parts have a gold chunk attached), split rate on control
    answers    gpt-4.1 agent + judge (gold chunks, and fact sheet where there is one) per variant:
               correct / partial / wrong, tool rate, LLM ms

    PYTHONPATH=.:experiments/retrieval .venv/bin/python experiments/retrieval/multipart_eval.py retrieval|answers [domains...]
"""
from __future__ import annotations

import asyncio
import json
import os
import sys

import numpy as np
from dotenv import load_dotenv
from openai import AsyncOpenAI

from domains import DATA, ROOT, data_dir, factsheet
from query_eval import Retriever, load

from duet.knowledge.retriever import fuse

N_PER_DOMAIN = int(os.getenv("MULTIPART_N", "40"))
DOMAINS = ["ac", "isp2", "retail2", "saas2", "dental"]
K = 5


def split_fn():
    from duet.knowledge.prefetch import split_parts
    return split_parts


def cases(domain):
    multi = [c for c in json.loads((data_dir(domain) / "multipart.json").read_text()) if c["keep"]][:N_PER_DOMAIN]
    control = [c for c in load(domain) if c["need_kb"] and c["gen_need_kb"] and c["gold"]][:N_PER_DOMAIN]
    return multi, control


def rewrites(domain, all_cases):
    f = data_dir(domain) / "multipart_rewrites.json"
    cache = json.loads(f.read_text()) if f.exists() else {}
    todo = [c for c in all_cases if c["id"] not in cache]
    if todo:
        from duet.config import load_settings
        from duet.knowledge.planner import Plan, QueryPlanner, conversation
        planner = QueryPlanner(load_settings().kb_models_dir, threshold=0.3, rewriter="duet-v1")
        for c in todo:
            cache[c["id"]] = planner.rewrite(Plan(need_kb=True, gate_prob=1.0, turns=conversation(c["messages"])))
        f.write_text(json.dumps(cache, indent=1))
    return cache


def query(case, rw):
    raw = case["messages"][-1]["content"]
    return rw if raw.lower() in rw.lower() else f"{rw} {raw}"


def round_robin(lists, k):
    out, seen = [], set()
    for rank in range(max(map(len, lists))):
        for lst in lists:
            if rank < len(lst) and lst[rank].chunk_id not in seen:
                seen.add(lst[rank].chunk_id)
                out.append(lst[rank])
    return out[:k]


ONLY_SOURCES = os.getenv("MULTIPART_SOURCES", "raw,rewrite,rw+turn").split(",")


def strategies(retr, by_id):
    """name -> f(case, rewrite) -> attached chunk ids. Each is a candidate for prefetch.py."""
    split = split_fn()
    search = lambda q, k: [by_id[i] for i in retr.search(q, k)]

    def parts_of(case, rw, source):
        text = {"raw": case["messages"][-1]["content"], "rewrite": rw, "rw+turn": query(case, rw)}[source]
        return split(text)

    def multi(source, combine, k_multi=K, with_full=True):
        def f(case, rw):
            full = query(case, rw)
            parts = parts_of(case, rw, source)
            if len(parts) < 2:
                return [c.chunk_id for c in search(full, K)]
            lists = ([search(full, k_multi)] if with_full else []) + [search(p, k_multi) for p in parts]
            return [c.chunk_id for c in combine(lists, k_multi)]
        return f

    out = {"baseline k5": lambda c, rw: retr.search(query(c, rw), K),
           "k8 always": lambda c, rw: retr.search(query(c, rw), 8)}
    for src in ONLY_SOURCES:
        out[f"split {src} rrf(full+parts) k5"] = multi(src, fuse)
        out[f"split {src} rr(full+parts) k5"] = multi(src, round_robin)
        out[f"split {src} rr(parts) k5"] = multi(src, round_robin, with_full=False)
        out[f"split {src} -> k8 (no split search)"] = (
            lambda s: lambda c, rw: retr.search(query(c, rw), 8 if len(parts_of(c, rw, s)) > 1 else K))(src)
        out[f"split {src} rr(full+parts) k8"] = multi(src, round_robin, 8)
    out["split rw+turn rr(full+parts) k6"] = multi("rw+turn", round_robin, 6)
    out["split rw+turn rr(full+parts) k7"] = multi("rw+turn", round_robin, 7)
    out["split rw+turn rrf(full+parts) k8"] = multi("rw+turn", fuse, 8)
    out["split rw+turn rr(parts) k8"] = multi("rw+turn", round_robin, 8, with_full=False)
    return out


def coverage(case, attached):
    a = set(attached)
    if "gold_a" in case:
        return {"both": bool(a & set(case["gold_a"])) and bool(a & set(case["gold_b"])),
                "any": bool(a & set(case["gold"]))}
    return {"any": bool(a & set(case["gold"]))}


def retrieval(domains):
    split = split_fn()
    res = {}
    for d in domains:
        retr = Retriever(d)
        by_id = {c.chunk_id: c for c in retr.chunks}
        multi, control = cases(d)
        rw = rewrites(d, multi + control)
        strats = strategies(retr, by_id)
        row = {"split rate multi (raw)": np.mean([len(split(c["messages"][-1]["content"])) > 1 for c in multi]),
               "split rate control (raw)": np.mean([len(split(c["messages"][-1]["content"])) > 1 for c in control]),
               "split rate multi (rewrite)": np.mean([len(split(rw[c["id"]])) > 1 for c in multi]),
               "split rate control (rewrite)": np.mean([len(split(rw[c["id"]])) > 1 for c in control])}
        for name, f in strats.items():
            m = [coverage(c, f(c, rw[c["id"]])) for c in multi]
            ctl = [coverage(c, f(c, rw[c["id"]])) for c in control]
            row[name] = {"multi both": np.mean([x["both"] for x in m]), "multi any": np.mean([x["any"] for x in m]),
                         "control hit": np.mean([x["any"] for x in ctl]), "n attached": None}
        res[d] = row
        print(d, flush=True)
    names = [n for n in res[domains[0]] if isinstance(res[domains[0]][n], dict)]
    print(f"\n{'strategy':44s} {'multi both':>10s} {'multi any':>10s} {'ctl hit':>8s}   per-domain both")
    for n in names:
        b = np.mean([res[d][n]["multi both"] for d in domains])
        a = np.mean([res[d][n]["multi any"] for d in domains])
        h = np.mean([res[d][n]["control hit"] for d in domains])
        print(f"{n:44s} {b:10.3f} {a:10.3f} {h:8.3f}   " + " ".join(f"{res[d][n]['multi both']:.2f}" for d in domains))
    for key in [k for k in res[domains[0]] if k.startswith("split rate")]:
        print(key, " ".join(f"{d}={res[d][key]:.2f}" for d in domains))
    for d in domains:  # show what the splitter does on the multi set
        multi, control = cases(d)
        rw = rewrites(d, multi + control)
        for c in multi[:3]:
            print(d, "|", c["messages"][-1]["content"][:120], "\n   rw:", rw[c["id"]][:140], "\n   parts:", split(rw[c["id"]]))


# --------------------------------------------------------------------------- answers
HEADERS = {}  # variant header text, filled from prefetch.py so the eval measures the shipped wording


async def answers(domains, variants):
    from answer_eval import answer, judge, system_prompt
    from duet.knowledge import prefetch as pf
    load_dotenv(ROOT / ".env")
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(int(os.getenv("MULTIPART_CONCURRENCY", "10")))
    out_file = DATA / "multipart_answers.json"
    store = json.loads(out_file.read_text()) if out_file.exists() else {}
    for d in domains:
        retr = Retriever(d)
        by_id = {c.chunk_id: c for c in retr.chunks}
        retr.search_chunks = lambda q, r=retr: [c for c in r.chunks if c.chunk_id in set(r.search(q, K))]
        multi, control = cases(d)
        rw = rewrites(d, multi + control)
        strats = strategies(retr, by_id)
        system = system_prompt(d)
        sheet = factsheet(d)
        for vname, (strat, header) in variants.items():
            for set_name, cs in (("multi", multi), ("control", control)):
                key = f"{d}|{vname}|{set_name}"
                if key in store:
                    continue
                attached = [list(strats[strat](c, rw[c["id"]])) for c in cs]
                msgs = [[{"role": m["role"], "content": m["content"]} for m in c["messages"]]
                        + [pf.knowledge_message([by_id[i] for i in a], header=header)] for c, a in zip(cs, attached)]
                rows = await asyncio.gather(*[answer(client, system, m, retr, sem) for m in msgs])
                graded = await asyncio.gather(*[judge(client, c, r[0], by_id, sem, sheet) for c, r in zip(cs, rows)])
                store[key] = [{"id": c["id"], "attached": a, "reply": r[0], "tool": r[1], "llm_ms": round(r[2]),
                               "grade": g, "why": why, **coverage(c, a)}
                              for c, a, r, (g, why) in zip(cs, attached, rows, graded)]
                out_file.write_text(json.dumps(store, indent=1))
                print(key, summary(store[key]), flush=True)
    report(store, domains, variants)


def summary(rows):
    g = [r["grade"] for r in rows]
    return {"correct": round(float(np.mean([x == 2 for x in g])), 3), "partial": round(float(np.mean([x == 1 for x in g])), 3),
            "wrong": round(float(np.mean([x == 0 for x in g])), 3), "tool": round(float(np.mean([r["tool"] for r in rows])), 3),
            "ms_p50": round(float(np.percentile([r["llm_ms"] for r in rows], 50))),
            "ms_p90": round(float(np.percentile([r["llm_ms"] for r in rows], 90))), "n": len(rows)}


def report(store, domains, variants):
    for set_name in ("multi", "control"):
        print(f"\n{set_name}: variant | correct partial wrong tool p50 p90 | per-domain correct")
        for v in variants:
            rows = [r for d in domains for r in store.get(f"{d}|{v}|{set_name}", [])]
            if not rows:
                continue
            s = summary(rows)
            per = " ".join(f"{d}={summary(store[f'{d}|{v}|{set_name}'])['correct']:.2f}" for d in domains
                           if f"{d}|{v}|{set_name}" in store)
            print(f"  {v:28s} | {s['correct']:.3f} {s['partial']:.3f} {s['wrong']:.3f} {s['tool']:.3f} "
                  f"{s['ms_p50']} {s['ms_p90']} | {per}")


if __name__ == "__main__":
    cmd, doms = sys.argv[1], sys.argv[2:] or DOMAINS
    if cmd == "retrieval":
        retrieval(doms)
    else:
        from answer_variants import VARIANTS
        asyncio.run(answers(doms, VARIANTS))
