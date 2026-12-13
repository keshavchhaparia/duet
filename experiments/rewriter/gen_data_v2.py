"""Generate duet-v2 training conversations shaped like REAL calls, for businesses outside the eval domains.

    uv run python experiments/rewriter/gen_data_v2.py [topics_per_business]

Why: on real support calls duet-v1 lost most ground on shapes the v1 data barely had: 1-3 word answers to a workflow agent's question, "yes
please" to a transfer offer, turns that only give a name or number, long rambling turns, and ASR
errors. This writes those shapes for 21 NEW business types (common.BUSINESSES_V2). Real transcripts
are never used here: they are customer data and stay evaluation-only.

Same generator style as gen_data.py (two generators alternate by topic). Topics are call-flow
"paths" (what a workflow agent's KB holds: the questions asked, the next step per answer, when to
transfer) mixed with ordinary product and policy topics.

Output: data/v2/topics.json, data/v2/convos.jsonl (resumable).
"""
from __future__ import annotations

import asyncio
import json
import sys

from dotenv import load_dotenv
from openai import AsyncOpenAI

from common import BUSINESSES_V2, DATA_V2, ROOT
from gen_data import CONCURRENCY, GENERATORS, _json, _ok

TOPICS_PER_BUSINESS = 24

SHAPES_V2 = {
    "workflow_short": "The agent is running a structured intake for this topic and asks one qualifying question at a "
                      "time (yes/no, a number, a place, a time frame, a type). The caller's last turn is a 1-3 word "
                      "answer to the agent's question ('no', 'yeah it is', 'about two weeks', 'the big one', a town "
                      "name). What the agent says next depends on the topic's process.",
    "transfer_offer": "The agent offers to transfer or connect the caller to a person or team about this topic "
                      "('i can put you through to our claims team, would you like that?'); the caller's last turn "
                      "accepts in 1-4 words ('yes please', 'yeah go ahead', 'sure thanks').",
    "transfer_request": "The caller's last turn asks for a real person ('can i just talk to someone', 'put me through "
                        "to a human please'), with or without the reason.",
    "details_only": "The agent asks for a personal detail needed for this topic's process (full name, phone number, "
                    "email, postcode, street address, date of birth, order, booking, policy or account number). The "
                    "caller's last turn only gives it, as speech-to-text writes it: digits spoken or grouped oddly "
                    "('oh four one two three four five six seven eight', '0412 345 678'), emails spelled out "
                    "('sarah dot jones at example dot com'), names possibly misspelled.",
    "question_with_details": "The caller's last turn asks about the topic and also mentions their own details in "
                             "passing (their name, a booking or order number, a phone number, their street or suburb).",
    "rambling": "The caller's last turn is long (40 to 90 words): several run-on sentences with fillers, restarts, "
                "false starts and a side story; the real question about the topic is buried in the middle or at the "
                "end, sometimes with a second smaller question.",
}

TOPIC_PROMPT = """List {n} distinct topics that {agent}'s knowledge base would cover.
About half are call-flow paths a voice agent follows: what the caller wants (a quote, a booking, a claim, a
cancellation, a complaint, a hardship or payment-plan request, a change of details), the qualifying questions the agent
asks in order, what happens for each answer, and when to transfer to which team. The rest are product, policy, fee and
troubleshooting topics with concrete invented details (plan names, fees, time limits, codes, steps).
Return JSON: {{"topics": ["two or three sentences each", ...]}}"""

CONVO_PROMPT = """You write realistic transcripts of phone calls between a caller and {agent}, a voice agent.
The caller's lines are speech-to-text output: lowercase, little punctuation, fillers (uh, um, like, you know). In about
a third of the conversations the transcript also has speech-recognition errors in the caller's lines: misheard or
homophone words, a product or place name mangled, dropped words, two sentences run together. The agent's lines are
short and spoken. Each conversation has 2 to 8 turns, starts with the agent and ends with the caller.
The caller's LAST turn is about this topic:

Topic: {topic}

Write one conversation for each shape below. Vary the length: about a third with 2 turns, the rest with 4, 6 or 8 turns
(earlier turns can be greetings, identity checks, earlier qualifying questions or a different question). Use varied,
realistic caller names, phone numbers, emails and reference numbers; the caller never quotes the topic text.
{shapes}

Return JSON: {{"conversations": [{{"shape": "<shape>", "messages": [{{"role": "assistant"|"user", "content": "..."}}]}}]}}"""


async def topics(client, n):
    f = DATA_V2 / "topics.json"
    have = json.loads(f.read_text()) if f.exists() else {}
    missing = [b for b in BUSINESSES_V2 if b not in have]
    res = await asyncio.gather(*[_json(client, "gpt-4.1", TOPIC_PROMPT.format(n=n, agent=BUSINESSES_V2[b])) for b in missing])
    for b, r in zip(missing, res):
        if r and r.get("topics"):
            have[b] = r["topics"][:n]
    f.write_text(json.dumps(have, indent=1))
    return have


async def main(n_topics):
    load_dotenv(ROOT / ".env")
    client = AsyncOpenAI()
    DATA_V2.mkdir(parents=True, exist_ok=True)
    tops = await topics(client, n_topics)
    out = DATA_V2 / "convos.jsonl"
    done = {json.loads(line)["topic_id"] for line in out.open()} if out.exists() else set()
    shape_text = "\n".join(f"- {k}: {v}" for k, v in SHAPES_V2.items())
    jobs = [(b, i, t) for b, ts in tops.items() for i, t in enumerate(ts) if f"v2-{b}-{i}" not in done]
    print(f"{len(jobs)} topics to do ({len(done)} done)", flush=True)
    sem = asyncio.Semaphore(CONCURRENCY)
    written = 0

    async def one(b, i, topic):
        nonlocal written
        model = GENERATORS[(i + list(BUSINESSES_V2).index(b)) % len(GENERATORS)]
        async with sem:
            r = await _json(client, model, CONVO_PROMPT.format(agent=BUSINESSES_V2[b], topic=topic, shapes=shape_text))
        rows = []
        for j, c in enumerate((r or {}).get("conversations", [])):
            if isinstance(c, dict) and c.get("shape") in SHAPES_V2 and _ok(c.get("messages")):
                rows.append({"id": f"v2-{b}-{i}-{j}", "topic_id": f"v2-{b}-{i}", "business": b, "shape": c["shape"],
                             "generator": model, "topic": topic,
                             "messages": [{"role": m["role"], "content": m["content"].strip()} for m in c["messages"]]})
        with out.open("a") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        written += len(rows)
        if written and written % 250 < len(rows):
            print(f"{written} conversations", flush=True)

    await asyncio.gather(*[one(*j) for j in jobs])
    print(f"done: {sum(1 for _ in out.open())} conversations in {out}")


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else TOPICS_PER_BUSINESS))
