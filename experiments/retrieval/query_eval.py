"""Query side, measured: which need-KB gate and which query rewrite, within ~100-200 ms.

    PYTHONPATH=. uv run python experiments/retrieval/query_eval.py gate     [domains...]
    PYTHONPATH=. uv run python experiments/retrieval/query_eval.py rewrite  [domains...]

Gate candidates (scored on cases where the judge and generator agree on need_kb):
  always       retrieve every turn (baseline)
  gate         the MiniLM-L6 fine-tuned gate, threshold 0.3
  emb-lr       frozen bge-small embeddings + logistic regression, trained LEAVE-ONE-DOMAIN-OUT:
               never sees the domain it is scored on
  llm-mini     gpt-5.4-mini yes/no, reference only (network latency)

Rewrite candidates (scored on positives with judge gold, hit@3 with one fixed retriever):
  raw, agent+user, last4, rcd1, rcd1+extract, llm-mini (gpt-5.4-mini), llm-luna (gpt-6-luna),
  reference (upper bound)

Results go to data/query_eval.json.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import asyncio
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import AsyncOpenAI

from domains import DATA, DOMAINS, ROOT, kb_dir
from duet.knowledge.chunking import chunk_markdown

MODELS = ROOT / "models"
GATE_THR = 0.3
TOKEN = re.compile(r"[a-z0-9]+")
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# gpt-4.1-nano is retired; these are the small models this key has. Reasoning effort "none" for latency.
LLM_SMALL = "gpt-5.4-mini"
LLM_LUNA = "gpt-6-luna"

LLM_GATE_PROMPT = ("You decide if a support agent must look up the product knowledge base to answer the caller's LAST "
                   "turn. Yes for questions or answers that need product facts, procedures, policies, prices, or "
                   "codes, including 'yes please' to an agent's offer to explain something. No for acknowledgements, "
                   "waiting, giving personal details, small talk, asking for a human, or asking to repeat. "
                   "Reply with one word: yes or no.")
LLM_REWRITE_PROMPT = ("Rewrite the caller's LAST turn as one standalone search query for the product knowledge base, "
                      "resolving pronouns and short answers from the conversation. Keep product names, codes and "
                      "numbers. Output only the query.")


def load(domain):
    return json.loads((DATA / domain / "labelled.json").read_text())


def transcript(messages):
    return "\n".join(f"{'Caller' if m['role'] == 'user' else 'Agent'}: {m['content']}" for m in messages)


def pct(xs, p):
    return round(float(np.percentile(xs, p)), 1) if xs else None


# ------------------------------------------------------------------------- shared models
_kbt = None


def kbtrigger():
    global _kbt
    if _kbt is None:
        sys.path.insert(0, str(MODELS))
        from kbtrigger import KBTrigger
        _kbt = KBTrigger(str(MODELS), threads=2)
    return _kbt


_emb = None


def embedder():
    global _emb
    if _emb is None:
        from fastembed import TextEmbedding
        _emb = TextEmbedding(EMBED_MODEL, threads=2)  # machine is shared with latency runs
    return _emb


def embed(texts):
    return np.array(list(embedder().embed(texts)), dtype=np.float32)


# ------------------------------------------------------------------------- gate
def gate_text(messages):
    """Same view the gate gets: the caller's turn, then up to 3 earlier turns newest first."""
    prev = " | ".join(f"{'agent' if m['role'] == 'assistant' else 'user'}: {m['content']}" for m in messages[-4:-1][::-1])
    return f"{messages[-1]['content']} || {prev}"


def gate_cases(domain):
    return [c for c in load(domain) if c["need_kb"] == c["gen_need_kb"]]


async def eval_gates(domains):
    from sklearn.linear_model import LogisticRegression
    load_dotenv(ROOT / ".env")
    client = AsyncOpenAI()
    all_cases = {d: gate_cases(d) for d in DOMAINS}
    X = {d: embed([gate_text(c["messages"]) for c in cs]) for d, cs in all_cases.items()}
    out = {}
    for d in domains:
        cases = all_cases[d]
        y = np.array([c["need_kb"] for c in cases])
        preds, lat = {}, {}
        # always
        preds["always"], lat["always"] = np.ones(len(cases), bool), [0.0]
        # gate
        kb = kbtrigger()
        p, t = [], []
        for c in cases:
            t0 = time.perf_counter(); need, _ = kb.gate(c["messages"]); t.append((time.perf_counter() - t0) * 1000)
            p.append(need)
        preds["gate"], lat["gate"] = np.array(p), t
        # frozen embeddings + LR, trained on the OTHER domains only
        others = [o for o in DOMAINS if o != d]
        Xtr = np.vstack([X[o] for o in others])
        ytr = np.concatenate([[c["need_kb"] for c in all_cases[o]] for o in others])
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(Xtr, ytr)
        t = []
        for c in cases[:40]:  # latency on single turns: embed + predict
            t0 = time.perf_counter(); clf.predict(embed([gate_text(c["messages"])])); t.append((time.perf_counter() - t0) * 1000)
        prob = clf.predict_proba(X[d])[:, 1]
        preds["emb-lr"], lat["emb-lr"] = prob >= 0.5, t
        preds["emb-lr@0.3"], lat["emb-lr@0.3"] = prob >= 0.3, t
        # llm-nano
        sem = asyncio.Semaphore(16)

        async def nano(c):
            async with sem:
                t0 = time.perf_counter()
                r = await client.responses.create(model=LLM_SMALL, instructions=LLM_GATE_PROMPT, reasoning={"effort": "none"},
                                                  input=transcript(c["messages"]), max_output_tokens=16)
                return r.output_text.strip().lower().startswith("y"), (time.perf_counter() - t0) * 1000
        res = await asyncio.gather(*[nano(c) for c in cases])
        preds["llm-mini"], lat["llm-mini"] = np.array([r[0] for r in res]), [r[1] for r in res]
        out[d] = {}
        for name, pr in preds.items():
            tp, fp = int((pr & y).sum()), int((pr & ~y).sum())
            fn = int((~pr & y).sum())
            prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
            out[d][name] = {"f1": round(2 * prec * rec / max(1e-9, prec + rec), 3), "precision": round(prec, 3),
                            "false_skip": round(fn / max(1, y.sum()), 3), "fp": fp, "n": len(cases),
                            "p50_ms": pct(lat[name], 50), "p95_ms": pct(lat[name], 95)}
        print(d, json.dumps(out[d]), flush=True)
    return out


# ------------------------------------------------------------------------- rewrite
class Retriever:
    """Fixed for this comparison: bge-small (local) + BM25, weighted RRF. Same for every strategy."""

    def __init__(self, domain):
        self.chunks = [c for doc in sorted(kb_dir(domain).glob("*.md"))
                       for c in chunk_markdown(doc.name, doc.read_text(), 200)]
        self.vecs = embed([c.text for c in self.chunks])
        self.vecs /= np.linalg.norm(self.vecs, axis=1, keepdims=True)
        toks = [TOKEN.findall(c.text.lower()) for c in self.chunks]
        self.tf = [Counter(t) for t in toks]
        self.lens = [len(t) for t in toks]
        self.avg = sum(self.lens) / len(self.lens)
        df = Counter(w for t in toks for w in set(t))
        n = len(toks)
        self.idf = {w: math.log(1 + (n - v + 0.5) / (v + 0.5)) for w, v in df.items()}

    def search(self, q, k=3):
        return self._top(self._scores(q), k)

    def search_multi(self, qs, k=3):
        """Multi-query fusion: RRF over each query's own fused ranking. No routing decision needed."""
        return self._top(sum(self._rrf(self._scores(q), 1.0) for q in qs), k)

    def _top(self, fused, k):
        return [self.chunks[i].chunk_id for i in np.argsort(-fused)[:k]]

    @staticmethod
    def _rrf(s, w):
        r = np.empty(len(s)); r[np.argsort(-s)] = np.arange(1, len(s) + 1)
        return w / (60 + r)

    def _scores(self, q):
        qv = embed([q])[0]
        dense = self.vecs @ (qv / np.linalg.norm(qv))
        qs = TOKEN.findall(q.lower())
        bm = np.array([sum(self.idf.get(w, 0) * tf[w] * 2.5 / (tf[w] + 1.5 * (0.25 + 0.75 * ln / self.avg))
                           for w in qs if w in tf) for tf, ln in zip(self.tf, self.lens)])
        return self._rrf(dense, 1.0) + self._rrf(bm, 0.5)


SELF_CONTAINED = {"direct", "switch"}


def train_router(exclude):
    """Is the caller's turn self-contained? Logistic regression on frozen bge-small embeddings,
    trained only on the OTHER domains' KB-needing turns (labels from the conversation shape)."""
    from sklearn.linear_model import LogisticRegression
    X, y = [], []
    for o in DOMAINS:
        if o == exclude or not (DATA / o / "labelled.json").exists():
            continue
        cs = [c for c in load(o) if c["need_kb"] and c["gen_need_kb"]]
        X.append(embed([gate_text(c["messages"]) for c in cs]))
        y += [c["shape"] in SELF_CONTAINED for c in cs]
    return LogisticRegression(max_iter=2000, class_weight="balanced").fit(np.vstack(X), np.array(y))


async def eval_rewrites(domains):
    load_dotenv(ROOT / ".env")
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(16)

    async def llm_rewrite(model, c):
        async with sem:
            t0 = time.perf_counter()
            r = await client.responses.create(model=model, instructions=LLM_REWRITE_PROMPT, reasoning={"effort": "none"},
                                              input=transcript(c["messages"]), max_output_tokens=60)
            return r.output_text.strip(), (time.perf_counter() - t0) * 1000

    out = {}
    for d in domains:
        cases = [c for c in load(d) if c["need_kb"] and c["gen_need_kb"] and c["gold"]]
        retr = Retriever(d)
        kb = kbtrigger()
        queries, lat = {}, {}

        def timed(name, fn):
            qs, t = [], []
            for c in cases:
                t0 = time.perf_counter(); qs.append(fn(c)); t.append((time.perf_counter() - t0) * 1000)
            queries[name], lat[name] = qs, t
        timed("raw", lambda c: c["messages"][-1]["content"])
        timed("agent+user", lambda c: " ".join(m["content"] for m in c["messages"][-2:]))
        timed("last4", lambda c: " ".join(m["content"] for m in c["messages"][-4:]))
        timed("rcd1", lambda c: kb.rewrite(c["messages"]))
        timed("rcd1+extract", lambda c: kb.query(c["messages"]))
        for model, name in ((LLM_SMALL, "llm-mini"), (LLM_LUNA, "llm-luna")):
            res = await asyncio.gather(*[llm_rewrite(model, c) for c in cases])
            queries[name], lat[name] = [r[0] for r in res], [r[1] for r in res]
        queries["reference"], lat["reference"] = [c["reference"] or c["messages"][-1]["content"] for c in cases], [0.0]
        # "should we rewrite?" Self-contained turns (direct question, topic switch) go raw;
        # context-dependent ones (short answer, follow-up, "yes please") get the rewrite.
        router = train_router(exclude=d)
        self_contained = router.predict(embed([gate_text(c["messages"]) for c in cases])).astype(bool)
        retrieved = {n: [retr.search(q) for q in qs] for n, qs in queries.items()}
        retrieved["fuse(raw,rcd1)"] = [retr.search_multi([a, b]) for a, b in zip(queries["raw"], queries["rcd1"])]
        retrieved["fuse(raw,a+u,rcd1)"] = [retr.search_multi(list(t)) for t in zip(queries["raw"], queries["agent+user"], queries["rcd1"])]
        retrieved["route-lr"] = [r if sc else w for r, w, sc in zip(retrieved["raw"], retrieved["rcd1"], self_contained)]
        retrieved["route-oracle"] = [r if c["shape"] in SELF_CONTAINED else w
                                     for r, w, c in zip(retrieved["raw"], retrieved["rcd1"], cases)]
        out[d] = {"router_acc": round(float(np.mean([sc == (c["shape"] in SELF_CONTAINED)
                                                      for sc, c in zip(self_contained, cases)])), 3)}
        by_shape = {}
        for name, ranks in retrieved.items():
            hits = [bool(set(r) & set(c["gold"])) for r, c in zip(ranks, cases)]
            out[d][name] = {"hit@3": round(float(np.mean(hits)), 3), "n": len(cases),
                            "p50_ms": pct(lat.get(name, []), 50), "p95_ms": pct(lat.get(name, []), 95)}
            for c, h in zip(cases, hits):
                by_shape.setdefault(c["shape"], {}).setdefault(name, []).append(h)
        out[d]["by_shape"] = {s: {n: round(float(np.mean(v)), 2) for n, v in m.items()} for s, m in by_shape.items()}
        out[d]["examples"] = [{"convo_last": c["messages"][-2:], "reference": c["reference"],
                               **{n: queries[n][i] for n in ("raw", "rcd1+extract", "llm-mini")}}
                              for i, c in enumerate(cases[:6])]
        print(d, json.dumps({k: v for k, v in out[d].items() if k not in ("examples",)}), flush=True)
    return out


def main():
    mode = sys.argv[1]
    domains = sys.argv[2:] or [d for d in DOMAINS if (DATA / d / "labelled.json").exists()]
    res = asyncio.run(eval_gates(domains) if mode == "gate" else eval_rewrites(domains))
    f = DATA / "query_eval.json"
    allres = json.loads(f.read_text()) if f.exists() else {}
    allres[mode] = {**allres.get(mode, {}), **res}
    f.write_text(json.dumps(allres, indent=1))


if __name__ == "__main__":
    main()
