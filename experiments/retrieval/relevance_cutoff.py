"""Which hits the demo page should call relevant, and by what score.

The page lists the top 3 hits of each lookup. Showing weak ones makes every lookup look equally
sure, so it should list only hits that help answer the caller's turn. This finds a score that
says so, judged against an LLM's per-hit verdicts on labelled synthetic cases (data/<domain>/
labelled.json, the consistent KBs).

    uv run python experiments/retrieval/relevance_cutoff.py queries   # live-style query per case
    uv run python experiments/retrieval/relevance_cutoff.py hits      # top 3 per case, gte-base like Quarry
    uv run python experiments/retrieval/relevance_cutoff.py augment   # + the same hits after a swapped caller turn
    uv run python experiments/retrieval/relevance_cutoff.py label     # LLM: does this hit help? (resumable)
    uv run python experiments/retrieval/relevance_cutoff.py compare   # each candidate score vs the verdicts

Found (2026-12-10): raw cosine is a poor relevance signal on gte-base. Relevant hits sit at
0.82-0.92 and the rest at 0.78-0.89 (AUC 0.77 against gold chunks), so a fixed cutoff such as
"above 0.6" shows everything. See `compare` for what works.
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from domains import DATA, kb_dir  # noqa: E402

DOMAINS = ["ac", "isp2", "retail2", "saas2", "dental"]  # the consistent KBs (see domains.py)
TOP_K = 3              # hits the demo page lists
CHUNK_WORDS = 200      # Quarry's recursive200 index
QUERIES = DATA / "relevance_queries.json"
HITS = DATA / "relevance_hits.jsonl"
CONTEXT_TURNS = 6
CONCURRENCY = 16
JUDGE = ("gpt-5.4-mini", "low")
JUDGE_PROMPT = (
    "A support agent is on a call. Below are the last turns of the call and one passage a search returned from "
    "the product guide for the caller's LAST turn. Does the passage contain information that helps the agent "
    "answer or act on the caller's last turn? A passage on the same product but a different question is no. When "
    "the last turn needs nothing from the guide (thanks, okay, goodbye, details read out), any passage is no.\n"
    "Reply with one word: yes or no.")


def make_queries() -> None:
    """Each case's query exactly as prefetch builds it by default (duet-v2 rewrite, the caller's
    turn appended unless already inside)."""
    from duet.knowledge.planner import QueryPlanner
    planner = QueryPlanner(ROOT / "models", threshold=0.0)  # threshold 0: every case gets a query
    out = {}
    for domain in DOMAINS:
        for case in json.loads((DATA / domain / "labelled.json").read_text()):
            plan = planner.gate(case["messages"])
            rewritten = planner.rewrite(plan)
            query = rewritten if plan.raw.lower() in rewritten.lower() else f"{rewritten} {plan.raw}"
            out[f"{domain}/{case['id']}"] = {"query": query, "gate": plan.gate_prob}
    QUERIES.write_text(json.dumps(out, indent=1))
    print(f"{len(out)} queries -> {QUERIES}")


class GteBase:
    """gte-base as Quarry runs it (float32, mean pooling, normalised), on plain transformers, so
    the cosine matches Quarry's `similarity` without a sentence-transformers install."""

    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained("thenlper/gte-base")
        self.model = AutoModel.from_pretrained("thenlper/gte-base").float().eval()

    def encode(self, texts, batch_size=32):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = self.tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=512,
                               return_tensors="pt")
                h = self.model(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1).float()
                v = (h * m).sum(1) / m.sum(1)
                out.append(self.torch.nn.functional.normalize(v, dim=-1).numpy())
        return np.concatenate(out)


def hits() -> None:
    from duet.knowledge.chunking import chunk_markdown
    model = GteBase()
    queries = json.loads(QUERIES.read_text())
    rows = []
    for domain in DOMAINS:
        chunks = [c for doc in sorted(kb_dir(domain).glob("*.md"))
                  for c in chunk_markdown(doc.name, doc.read_text(), CHUNK_WORDS)]
        cvecs = model.encode([c.text for c in chunks])
        cases = json.loads((DATA / domain / "labelled.json").read_text())
        qvecs = model.encode([queries[f"{domain}/{c['id']}"]["query"] for c in cases])
        for case, qv in zip(cases, qvecs):
            sims = cvecs @ qv
            order = np.argsort(-sims)
            gold = set(case.get("gold") or [])
            for rank, i in enumerate(order[:TOP_K]):
                rows.append({"id": f"{domain}/{case['id']}/{rank}", "domain": domain, "need_kb": case["need_kb"],
                             "shape": case["shape"], "rank": rank, "messages": case["messages"][-CONTEXT_TURNS:],
                             "query": queries[f"{domain}/{case['id']}"]["query"], "text": chunks[i].text,
                             "cos": float(sims[i]), "margin": float(sims[i] - sims[order[5]]),
                             "gold": chunks[i].chunk_id in gold})
    HITS.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} hits -> {HITS}")


def augment() -> None:
    """Every hit was retrieved for its own conversation, so a model can score passages by the
    agent's topic and still agree with the judge. These rows break that: the same hit after the
    caller's turn is swapped for a turn that asks nothing (from the gate's judged calls) or for a
    question on another topic in the same KB. The judge labels them like the rest."""
    import random
    rng = random.Random(9)
    gate = HERE.parents[0] / "gate" / "data" / "judged.jsonl"
    filler = [r["messages"][-1]["content"] for r in map(json.loads, gate.open())
              if r.get("mini") is False and r.get("luna") is False and len(r["messages"][-1]["content"]) < 160]
    rows = [json.loads(line) for line in HITS.open() if '"aug"' not in line]
    kept = [r for r in rows if r["domain"] not in DOMAINS]  # rows from relevance_adapt.py stay as they are
    questions = {d: [r["messages"][-1]["content"] for r in rows if r["domain"] == d and r["need_kb"] and r["rank"] == 0]
                 for d in DOMAINS}
    extra = []
    for r in rows:
        if r["rank"] > 0 or not r["need_kb"] or r["domain"] not in DOMAINS:
            continue
        for kind in ("filler", "other_question"):
            turn = rng.choice(filler if kind == "filler" else questions[r["domain"]])
            if turn == r["messages"][-1]["content"]:
                continue
            msgs = r["messages"][:-1] + [{"role": "user", "content": turn}]
            extra.append(r | {"id": f"{r['id']}/{kind}", "aug": kind, "messages": msgs,
                              "need_kb": kind != "filler"} | ({} if "helps" not in r else {"helps": None}))
    for e in extra:
        e.pop("helps", None)
    rows = [r for r in rows if r["domain"] in DOMAINS]
    HITS.write_text("".join(json.dumps(r) + "\n" for r in rows + extra + kept))
    print(f"{len(rows)} hits + {len(extra)} swapped-turn rows (+{len(kept)} other) -> {HITS}")


def label() -> None:
    from dotenv import load_dotenv
    from openai import AsyncOpenAI
    from query_eval import transcript
    load_dotenv(ROOT / ".env")
    client = AsyncOpenAI()
    rows = [json.loads(line) for line in HITS.open()]
    todo = [r for r in rows if "helps" not in r]
    print(f"{len(todo)} to label", flush=True)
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
        await asyncio.gather(*[one(r) for r in todo])

    asyncio.run(run())
    HITS.write_text("".join(json.dumps(r) + "\n" for r in rows))
    n = [r for r in rows if "helps" in r]
    print(f"{len(n)} labelled, {sum(r['helps'] for r in n)} help")


from duet.knowledge.relevance import relevance_input as turn_text  # noqa: E402  (the shipped input)


def cross_scores(name: str, rows: list[dict], first: str) -> tuple[list[float], float]:
    """A cross-encoder's score for each (query or turn, passage) pair, and its ms per lookup
    (3 pairs in one batch, 2 threads, as the page would run it)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).eval()
    lefts = [r["query"] if first == "query" else turn_text(r["messages"]) for r in rows]
    out, times = [], []
    with torch.no_grad():
        for i in range(0, len(rows), TOP_K):
            enc = tok(lefts[i:i + TOP_K], [r["text"] for r in rows[i:i + TOP_K]], padding=True, truncation=True,
                      max_length=512, return_tensors="pt")
            t0 = time.perf_counter()
            logits = model(**enc).logits
            times.append((time.perf_counter() - t0) * 1000)
            out += (logits[:, -1] if logits.shape[-1] > 1 else logits.view(-1)).tolist()
    return out, float(np.percentile(times, 50))


def separation(scores, labels, no_kb_top) -> dict:
    s, y = np.array(scores), np.array(labels, dtype=bool)
    auc = float((s[y][:, None] > s[~y][None, :]).mean())
    best = None
    for cut in np.quantile(s, np.linspace(0.02, 0.98, 200)):
        tp, fp, fn = ((s >= cut) & y).sum(), ((s >= cut) & ~y).sum(), ((s < cut) & y).sum()
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        if best is None or f1 > best["f1"]:
            best = {"cutoff": round(float(cut), 3), "precision": round(float(p), 3), "recall": round(float(r), 3),
                    "f1": round(float(f1), 3),
                    "no_kb_turns_shown": round(float((s[no_kb_top] >= cut).mean()), 3)}
    return {"auc": round(auc, 3), **best}


def compare() -> None:
    rows = [r for r in map(json.loads, HITS.open()) if "helps" in r]
    labels = [r["helps"] for r in rows]
    no_kb_top = np.array([not r["need_kb"] and r["rank"] == 0 for r in rows])
    report = {"n": len(rows), "helps": int(sum(labels)),
              "cos": separation([r["cos"] for r in rows], labels, no_kb_top),
              "margin": separation([r["margin"] for r in rows], labels, no_kb_top)}
    for short, name in (("msmarco-minilm", "cross-encoder/ms-marco-MiniLM-L6-v2"),
                        ("bge-reranker-base", "BAAI/bge-reranker-base")):
        for first in ("query", "turn"):
            scores, ms = cross_scores(name, rows, first)
            report[f"{short}/{first}"] = separation(scores, labels, no_kb_top) | {"ms_per_lookup": round(ms, 1)}
            print(f"{short}/{first}", report[f"{short}/{first}"], flush=True)
    (DATA / "relevance_compare.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    {"queries": make_queries, "hits": hits, "augment": augment, "label": label, "compare": compare}[sys.argv[1]]()
