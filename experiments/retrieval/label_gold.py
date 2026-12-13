"""Label each case with a separate judge: does the turn need the KB, and which chunks answer it.

Pooled relevance judging: candidates are the union of the top 8 chunks for several
queries (the reference question, the last caller turn, the last 3 turns) plus the
chunk the case was seeded from. The judge sees the conversation and the candidates,
and returns need_kb and the ids of chunks that contain what the agent needs.

Writes data/<domain>/labelled.json. Cases where the judge's need_kb disagrees with the
generator's are kept with the judge's label and counted.

    PYTHONPATH=. uv run python experiments/retrieval/label_gold.py <domain>
"""

import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

from duet.knowledge.retriever import HybridRetriever, OpenAIEmbedder

ROOT = Path(__file__).resolve().parents[2]
from domains import data_dir, kb_dir
JUDGE = "gpt-4.1"
POOL_K = 8

INSTRUCTIONS = """You label data for a support voice agent's knowledge retrieval.
Given a call transcript and numbered knowledge-base chunks, decide:
1. need_kb: true if the agent's best reply to the caller's LAST turn should use product knowledge (procedures, codes, specs, policies, prices, contact details, booking process). False for acknowledgements, waiting, giving personal details with no question, small talk, page/app logistics of the call itself, asking for a human, or asking to repeat.
2. gold: ids of chunks that contain information the agent needs for that reply. Empty if need_kb is false or nothing fits.
Return JSON: {"need_kb": bool, "gold": ["id", ...], "why": "one short sentence"}."""


def last_turns(messages, n):
    return " ".join(m["content"] for m in messages[-n:])


async def main(domain):
    DATA = data_dir(domain)
    KB = kb_dir(domain)
    load_dotenv(ROOT / ".env")
    client = AsyncOpenAI()
    embedder = OpenAIEmbedder(client, "text-embedding-3-small", DATA / "embeddings.json")
    retriever = await HybridRetriever.build(KB, embedder, chunk_words=200, dense_weight=0.5)
    by_id = {c.chunk_id: c for c in retriever._chunks}
    cases = json.loads((DATA / "cases.json").read_text())
    sem = asyncio.Semaphore(10)

    async def label(case):
        async with sem:
            queries = [case["messages"][-1]["content"], last_turns(case["messages"], 3)]
            if case["reference"]:
                queries.append(case["reference"])
            pool = {case["seed_chunk"]} - {None}
            for q in queries:
                pool |= {c.chunk_id for c in await retriever.search(q, POOL_K)}
            listing = "\n\n".join(f"[{cid}]\n{by_id[cid].text}" for cid in sorted(pool))
            convo = "\n".join(f"{'Caller' if m['role'] == 'user' else 'Agent'}: {m['content']}" for m in case["messages"])
            r = await client.responses.create(
                model=JUDGE, instructions=INSTRUCTIONS, temperature=0,
                input=f"Transcript:\n{convo}\n\nChunks:\n{listing}\n\nReturn JSON.",
                text={"format": {"type": "json_object"}})
            v = json.loads(r.output_text)
            gold = [g for g in v.get("gold", []) if g in by_id]
            return {**case, "gen_need_kb": case["need_kb"], "need_kb": bool(v["need_kb"]) and bool(gold),
                    "gold": gold, "judge_why": v.get("why", ""), "pool_size": len(pool)}

    labelled = await asyncio.gather(*[label(c) for c in cases])
    (DATA / "labelled.json").write_text(json.dumps(labelled, indent=1))
    flips = [c for c in labelled if c["need_kb"] != c["gen_need_kb"]]
    pos = [c for c in labelled if c["need_kb"]]
    print(f"{len(labelled)} labelled; need_kb {len(pos)}; judge disagreed with generator on {len(flips)}")
    print(f"mean gold per positive {sum(len(c['gold']) for c in pos) / max(1, len(pos)):.2f}; "
          f"seed chunk in gold {sum(c['seed_chunk'] in c['gold'] for c in pos)}/{len(pos)}")
    for c in flips[:8]:
        print(f"  {c['id']} gen={c['gen_need_kb']} judge={c['need_kb']} [{c['shape']}] "
              f"{c['messages'][-1]['content'][:70]!r} :: {c['judge_why'][:80]}")


if __name__ == "__main__":
    import sys
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "ac"))
