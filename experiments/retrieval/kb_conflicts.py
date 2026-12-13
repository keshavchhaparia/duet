"""Does a knowledge base contradict itself? Find facts stated with different values in different documents.

Three passes, all over the API (no local CPU):
  1. extract   one LLM call per document lists its checkable facts (prices, fees, time limits,
               counts, codes and what they mean, model specs, yes/no policy rules, contact details)
               as {subject, value, statement}
  2. pair      each fact is embedded by "subject: statement"; its nearest facts from OTHER
               documents become candidate pairs (pairs with the same value are skipped)
  3. judge     an LLM judges candidate pairs in batches: same fact under the same conditions,
               with incompatible values? Conflicting pairs are merged into conflict groups
               (one group = one fact the KB states inconsistently)

Writes data/conflicts/<name>.json and prints the count and examples.

    PYTHONPATH=.:experiments/retrieval .venv/bin/python experiments/retrieval/kb_conflicts.py <kb_docs_dir> <name>
"""
from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import AsyncOpenAI

from domains import DATA, ROOT

EXTRACT_MODEL = "gpt-5.4-mini"   # reasoning effort none, like the other generation calls
JUDGE_MODEL = "gpt-4.1"
EMBED_MODEL = "text-embedding-3-small"
NEIGHBOURS = 6        # candidate partners per fact, from other documents
MIN_SIM = 0.55        # below this two facts are not about the same thing
BATCH = 20            # pairs per judge call

EXTRACT = """List every checkable fact in this knowledge-base document: prices, fees, discounts, time limits and
deadlines, durations, counts and limits, error/status codes and their meaning, model or plan specs, opening hours,
contact details, and yes/no policy rules (what is allowed, required, included, refundable).
For each give: subject (short noun phrase naming WHAT the fact is about, including any condition such as the plan,
product or case it applies to), value (the specific value), statement (one self-contained sentence).
Return JSON {"facts": [{"subject": "...", "value": "...", "statement": "..."}]}."""

JUDGE = """You check a knowledge base for contradictions. Each numbered item is a pair of facts taken from two different
documents of the same company's knowledge base. Mark a pair as a conflict only if both facts are about the SAME thing
under the SAME conditions (same plan, product, case, customer type) and their values cannot both be true.
Different plans, products, tiers or situations are NOT conflicts. One being more detailed than the other is NOT a conflict.
Return JSON {"verdicts": [{"i": <number>, "conflict": true|false, "why": "short"}]} with one verdict per pair."""


def norm(v: str) -> str:
    return re.sub(r"[^a-z0-9.]", "", v.lower())


async def extract(client, sem, path: Path):
    async with sem:
        r = await client.responses.create(model=EXTRACT_MODEL, instructions=EXTRACT, reasoning={"effort": "none"},
                                          input=f"Document {path.name}:\n\n{path.read_text()}\n\nReturn JSON.",
                                          text={"format": {"type": "json_object"}})
        facts = json.loads(r.output_text).get("facts", [])
        return [{**f, "doc": path.name} for f in facts if f.get("subject") and f.get("value")]


async def embed(client, texts):
    out = []
    for i in range(0, len(texts), 500):
        r = await client.embeddings.create(model=EMBED_MODEL, input=texts[i:i + 500])
        out += [d.embedding for d in r.data]
    v = np.array(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def candidate_pairs(facts, vecs):
    sims = vecs @ vecs.T
    docs = np.array([f["doc"] for f in facts])
    pairs = set()
    for i in range(len(facts)):
        s = np.where(docs == docs[i], -1, sims[i])
        for j in np.argsort(-s)[:NEIGHBOURS]:
            if s[j] >= MIN_SIM and norm(facts[i]["value"]) != norm(facts[j]["value"]):
                pairs.add((min(i, int(j)), max(i, int(j))))
    return sorted(pairs)


async def judge(client, sem, facts, batch):
    listing = "\n".join(f"{n}. A [{facts[i]['doc']}]: {facts[i]['statement']}\n   B [{facts[j]['doc']}]: {facts[j]['statement']}"
                        for n, (i, j) in enumerate(batch))
    async with sem:
        r = await client.chat.completions.create(model=JUDGE_MODEL, temperature=0, response_format={"type": "json_object"},
                                                 messages=[{"role": "system", "content": JUDGE},
                                                           {"role": "user", "content": listing}])
    verdicts = json.loads(r.choices[0].message.content).get("verdicts", [])
    return [(batch[v["i"]], v.get("why", "")) for v in verdicts
            if v.get("conflict") and isinstance(v.get("i"), int) and 0 <= v["i"] < len(batch)]


def groups(conflicts):
    """Union-find over conflicting pairs: each group is one fact stated inconsistently."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for (i, j), _ in conflicts:
        parent[find(i)] = find(j)
    out = {}
    for (i, j), _ in conflicts:
        out.setdefault(find(i), set()).update((i, j))
    return list(out.values())


async def check(docs_dir: Path, client=None):
    """Returns {"facts": n, "pairs_checked": n, "conflicts": [...], "groups": [...]}. Reusable by the generator."""
    client = client or AsyncOpenAI()
    sem = asyncio.Semaphore(8)
    paths = sorted(docs_dir.glob("*.md"))
    facts = [f for fs in await asyncio.gather(*[extract(client, sem, p) for p in paths]) for f in fs]
    vecs = await embed(client, [f"{f['subject']}: {f['statement']}" for f in facts])
    pairs = candidate_pairs(facts, vecs)
    found = [c for cs in await asyncio.gather(*[judge(client, sem, facts, pairs[i:i + BATCH])
                                                 for i in range(0, len(pairs), BATCH)]) for c in cs]
    return {"docs": len(paths), "facts": len(facts), "pairs_checked": len(pairs),
            "conflicts": [{"a": facts[i], "b": facts[j], "why": why} for (i, j), why in found],
            "groups": [[facts[k] for k in sorted(g)] for g in groups(found)]}


async def main(docs_dir: Path, name: str):
    load_dotenv(ROOT / ".env")
    res = await check(docs_dir)
    out = DATA / "conflicts"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(res, indent=1))
    print(f"{name}: {res['docs']} docs, {res['facts']} facts, {res['pairs_checked']} candidate pairs, "
          f"{len(res['conflicts'])} conflicting pairs in {len(res['groups'])} conflict groups")
    for g in res["groups"][:12]:
        print("  - " + " | ".join(f"{f['doc']}: {f['subject']} = {f['value']}" for f in g)[:300])


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]).expanduser(), sys.argv[2]))
