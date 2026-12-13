"""Generate voice-style training conversations for businesses OUTSIDE the eval domains.

    uv run python experiments/rewriter/gen_data.py [topics_per_business]

Why: the student needs many (conversation -> standalone query) pairs, but none may come from
ac/isp/retail/saas or their KBs. No KB is needed here: the LLM only invents plausible support
topics (with the concrete plan names, codes and numbers a KB section would hold) and then
calls about them, in the same five shapes gen_eval.py uses for the eval set.

Two generators (gpt-4.1, which wrote the eval set, and gpt-5.4-mini) alternate by topic, so the
student does not learn one model's transcript style only.

Output: data/topics.json, data/convos.jsonl (one conversation per line; resumable).
"""
from __future__ import annotations

import asyncio
import json
import sys

from dotenv import load_dotenv
from openai import AsyncOpenAI

from common import BUSINESSES, DATA, ROOT
from gen_eval import SHAPES  # same shape definitions as the eval set

GENERATORS = ("gpt-4.1", "gpt-5.4-mini")
TOPICS_PER_BUSINESS = 42
CONCURRENCY = 12

TOPIC_PROMPT = """List {n} distinct customer-support topics for {agent}.
Each topic is what one section of the company's help articles would cover, with the concrete details such a
section holds: invented plan or product names, error codes, fees, time limits, steps, settings.
Mix how-to, troubleshooting, policy, billing, account and product-fact topics.
Return JSON: {{"topics": ["one or two sentences each", ...]}}"""

CONVO_PROMPT = """You write realistic transcripts of phone-style voice calls between a caller and {agent}.
The caller's lines are speech-to-text output: lowercase, little punctuation, fillers (uh, um, like), short.
The agent's lines are short and spoken. Each conversation has 2 to 8 turns, starts with the agent and ends
with the caller. The caller's LAST turn needs information about this topic to be answered:

Topic: {topic}

Write one conversation for each shape below. Vary the length: about half with 2 turns, the rest with 4, 6 or 8 turns
(earlier turns can be about other things: greetings, verifying the account, a different question). Vary names and
wording; the caller never quotes the topic.
{shapes}

Return JSON: {{"conversations": [{{"shape": "<shape>", "messages": [{{"role": "assistant"|"user", "content": "..."}}]}}]}}"""


def _ok(msgs) -> bool:
    return (isinstance(msgs, list) and len(msgs) >= 2 and msgs[-1].get("role") == "user"
            and all(m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str) and m["content"].strip()
                    for m in msgs))


async def _json(client, model, prompt):
    kwargs = {"temperature": 0.9} if model.startswith("gpt-4") else {"reasoning": {"effort": "none"}}
    for _ in range(3):
        try:
            r = await client.responses.create(model=model, input=prompt, text={"format": {"type": "json_object"}}, **kwargs)
            return json.loads(r.output_text)
        except Exception as e:  # bad JSON or a transient API error: retry
            print("retry:", type(e).__name__, str(e)[:120], flush=True)
    return None


async def topics(client, n):
    f = DATA / "topics.json"
    have = json.loads(f.read_text()) if f.exists() else {}
    missing = [b for b in BUSINESSES if b not in have]
    res = await asyncio.gather(*[_json(client, "gpt-4.1", TOPIC_PROMPT.format(n=n, agent=BUSINESSES[b])) for b in missing])
    for b, r in zip(missing, res):
        if r and r.get("topics"):
            have[b] = r["topics"][:n]
    f.write_text(json.dumps(have, indent=1))
    return have


async def main(n_topics):
    load_dotenv(ROOT / ".env")
    client = AsyncOpenAI()
    DATA.mkdir(parents=True, exist_ok=True)
    tops = await topics(client, n_topics)
    out = DATA / "convos.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(line)["topic_id"] for line in out.open()}
    shape_text = "\n".join(f"- {k}: {v}" for k, v in SHAPES.items())
    jobs = [(b, i, t) for b, ts in tops.items() for i, t in enumerate(ts) if f"{b}-{i}" not in done]
    print(f"{len(jobs)} topics to do ({len(done)} done)", flush=True)
    sem = asyncio.Semaphore(CONCURRENCY)
    written = 0

    async def one(b, i, topic):
        nonlocal written
        model = GENERATORS[(i + list(BUSINESSES).index(b)) % len(GENERATORS)]
        async with sem:
            r = await _json(client, model, CONVO_PROMPT.format(agent=BUSINESSES[b], topic=topic, shapes=shape_text))
        rows = []
        for j, c in enumerate((r or {}).get("conversations", [])):
            if isinstance(c, dict) and c.get("shape") in SHAPES and _ok(c.get("messages")):
                rows.append({"id": f"{b}-{i}-{j}", "topic_id": f"{b}-{i}", "business": b, "shape": c["shape"],
                             "generator": model, "topic": topic,
                             "messages": [{"role": m["role"], "content": m["content"].strip()} for m in c["messages"]]})
        with out.open("a") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        written += len(rows)
        if written and written % 250 < len(rows):
            print(f"{written} conversations", flush=True)

    await asyncio.gather(*[one(*j) for j in jobs])
    total = sum(1 for _ in out.open())
    print(f"done: {total} conversations in {out}")


if __name__ == "__main__":

    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else TOPICS_PER_BUSINESS))
