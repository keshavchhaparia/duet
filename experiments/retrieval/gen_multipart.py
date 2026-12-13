"""Two-part caller turns: an eval set for questions whose answer sits in two different chunks.

The main remaining prefetch miss is a caller turn that
asks two things: the attached chunks cover one half and the agent seldom searches for the other.
This builds a focused set to measure fixes on, in the same style as gen_eval.py + label_gold.py:

1. Pairs of chunks (A, B) from different documents, related but distinct: B is drawn from A's
   nearest chunks ranked 3-25 (bge-small), so the two questions are ones a caller would plausibly
   ask together, not two random topics.
2. gpt-4.1 writes a voice-style conversation whose LAST caller turn asks about both, in one of
   MULTI_SHAPES, plus one standalone reference question per part.
3. A separate gpt-4.1 judge labels gold per part from a pooled candidate list (top 8 for each
   part's reference, the last turn, the last 3 turns, both seed chunks). A case is kept only if
   the last turn really asks both (the generator sometimes ends on "okay thanks"), each part has its
   own gold chunk, and no single chunk answers both: otherwise it is not a
   two-part retrieval problem.

Writes data/<domain>/multipart.json.

    PYTHONPATH=.:experiments/retrieval .venv/bin/python experiments/retrieval/gen_multipart.py [--relabel] [domains...]
"""
import asyncio
import json
import random
import sys

import numpy as np
from dotenv import load_dotenv
from openai import AsyncOpenAI

from domains import DOMAINS, ROOT, data_dir
from gen_eval import STYLE
from query_eval import Retriever

MODEL = "gpt-4.1"
SEED = 11
PAIRS_PER_DOMAIN = 60
POOL_K = 8
NEIGHBOUR_RANKS = (3, 25)  # related, but not near-duplicates

MULTI_SHAPES = {
    "and_also": "The caller's last turn asks one question about topic A, then tacks on a second about topic B "
                "('oh and also ...', 'and um what about ...').",
    "compound": "The caller's last turn is one run-on sentence asking about topic A and topic B together, "
                "joined by 'and' (e.g. 'how much is X and how long does Y take').",
    "two_questions": "The caller's last turn says they have a couple of questions and asks about topic A and "
                     "topic B one after the other.",
    "followup_plus": "Topic A was discussed a few turns earlier; the caller's last turn asks a short follow-up on "
                     "it without naming it ('how long does that take'), then asks about topic B.",
}
GEN_FORMAT = """Return JSON: {"messages": [{"role": "assistant"|"user", "content": "..."}], "reference_a": "...", "reference_b": "..."}.
messages: 2 to 8 turns, starting with the agent, ending with the caller ("user").
reference_a / reference_b: standalone search questions, with all specifics, for the info about topic A and topic B
that the caller's last turn asks for."""

LABEL = """You label data for a support voice agent's knowledge retrieval.
The caller's LAST turn asks two things: part A and part B (given as standalone questions).
For EACH part, give the ids of the numbered chunks that contain the information the agent needs for that part.
Empty list if no chunk covers that part.
Also say whether the caller's LAST turn itself (read with the conversation) still asks about both parts. False if it
only asks one, or asks nothing (e.g. thanks or an acknowledgement after the questions were already answered).
Return JSON: {"asks_both": bool, "gold_a": ["id", ...], "gold_b": ["id", ...], "why": "one short sentence"}."""


def pairs(retr, rng, n):
    chunks = retr.chunks
    sims = retr.vecs @ retr.vecs.T
    out, seen = [], set()
    order = rng.sample(range(len(chunks)), len(chunks))
    while len(out) < n:
        for a in order:
            near = [j for j in np.argsort(-sims[a])[NEIGHBOUR_RANKS[0]:NEIGHBOUR_RANKS[1]]
                    if chunks[j].source != chunks[a].source]
            if not near:
                continue
            b = int(rng.choice(near))
            key = tuple(sorted((a, b)))
            if key not in seen:
                seen.add(key)
                out.append((chunks[a], chunks[b]))
            if len(out) == n:
                break
    return out


async def generate(client, style, a, b, shape):
    prompt = (f"Topic A (do not quote it):\n{a.text}\n\nTopic B (do not quote it):\n{b.text}\n\n"
              f"Shape: {MULTI_SHAPES[shape]}\nThe caller's last turn must need information from BOTH topics.\n"
              f"{GEN_FORMAT}\nReturn JSON.")
    for _ in range(3):
        r = await client.responses.create(model=MODEL, instructions=style, input=prompt, temperature=0.9,
                                          text={"format": {"type": "json_object"}})
        try:
            d = json.loads(r.output_text)
            msgs = d["messages"]
            if (msgs and msgs[-1]["role"] == "user" and all(m["role"] in ("user", "assistant") for m in msgs)
                    and d.get("reference_a") and d.get("reference_b")):
                return {"shape": shape, "seed_a": a.chunk_id, "seed_b": b.chunk_id, "messages": msgs,
                        "reference_a": d["reference_a"], "reference_b": d["reference_b"]}
        except (json.JSONDecodeError, KeyError, TypeError):
            pass
    return None


async def label(client, retr, by_id, case):
    msgs = case["messages"]
    queries = [case["reference_a"], case["reference_b"], msgs[-1]["content"], " ".join(m["content"] for m in msgs[-3:])]
    pool = {case["seed_a"], case["seed_b"]}
    for q in queries:
        pool |= set(retr.search(q, POOL_K))
    listing = "\n\n".join(f"[{cid}]\n{by_id[cid].text}" for cid in sorted(pool))
    convo = "\n".join(f"{'Caller' if m['role'] == 'user' else 'Agent'}: {m['content']}" for m in msgs)
    r = await client.responses.create(
        model=MODEL, instructions=LABEL, temperature=0,
        input=(f"Transcript:\n{convo}\n\nPart A: {case['reference_a']}\nPart B: {case['reference_b']}\n\n"
               f"Chunks:\n{listing}\n\nReturn JSON."),
        text={"format": {"type": "json_object"}})
    v = json.loads(r.output_text)
    ga = [g for g in v.get("gold_a", []) if g in by_id]
    gb = [g for g in v.get("gold_b", []) if g in by_id]
    return {**case, "gold_a": ga, "gold_b": gb, "gold": sorted(set(ga) | set(gb)), "judge_why": v.get("why", ""),
            "asks_both": bool(v.get("asks_both")),
            "keep": bool(v.get("asks_both")) and bool(ga) and bool(gb) and not set(ga) & set(gb)}


async def main(domain, client):
    rng = random.Random(SEED)
    retr = Retriever(domain)
    by_id = {c.chunk_id: c for c in retr.chunks}
    style = STYLE.replace("{agent}", DOMAINS[domain][1])
    style = style[:style.index("Return JSON:")] + "Output JSON only."  # this set has its own format
    sem = asyncio.Semaphore(12)
    shapes = list(MULTI_SHAPES)

    async def one(i, a, b):
        async with sem:
            case = await generate(client, style, a, b, shapes[i % len(shapes)])
            return case and await label(client, retr, by_id, case)
    out = data_dir(domain) / "multipart.json"
    if RELABEL:  # keep the generated conversations, label them again
        async def again(c):
            async with sem:
                return await label(client, retr, by_id, c)
        cases = await asyncio.gather(*[again(c) for c in json.loads(out.read_text())])
    else:
        cases = [c for c in await asyncio.gather(*[one(i, a, b) for i, (a, b) in enumerate(pairs(retr, rng, PAIRS_PER_DOMAIN))]) if c]
    for i, c in enumerate(cases):
        c["id"] = f"{domain}-m{i:03d}"
    out.write_text(json.dumps(cases, indent=1))
    kept = [c for c in cases if c["keep"]]
    print(f"{domain}: {len(cases)} generated, {len(kept)} kept "
          f"(not asking both: {sum(not c['asks_both'] for c in cases)}, no gold for a part: {sum(not (c['gold_a'] and c['gold_b']) for c in cases)}, "
          f"one chunk answers both: {sum(bool(set(c['gold_a']) & set(c['gold_b'])) for c in cases)})", flush=True)


async def run(domains):
    load_dotenv(ROOT / ".env")
    client = AsyncOpenAI()
    for d in domains:
        await main(d, client)


RELABEL = "--relabel" in sys.argv

if __name__ == "__main__":
    asyncio.run(run([a for a in sys.argv[1:] if a != "--relabel"] or ["ac", "isp2", "retail2", "saas2", "dental"]))
