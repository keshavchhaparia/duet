"""Build a labelled, voice-style eval set for the need-KB gate and query rewriting.

Each case is a short conversation (transcribed speech: lowercase, fillers, short
turns) ending in the caller's turn, plus:
  need_kb   does answering this turn need the knowledge base?
  shape     how the caller's need is expressed (see SHAPES / NEG_SHAPES)
  reference a standalone search question a careful human would write (positives)
  gold      chunk ids that answer it, labelled afterwards by a separate judge (label_gold.py)

Positives are seeded from KB chunks so every chunk gets asked about; negatives are
turns that need no lookup. Cases are split into train (gate training only) and test.

    PYTHONPATH=. uv run python experiments/retrieval/gen_eval.py <domain>   # see domains.py
"""

import asyncio
import json
import random
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

from duet.knowledge.chunking import chunk_markdown

ROOT = Path(__file__).resolve().parents[2]
from domains import DOMAINS, data_dir, kb_dir
MODEL = "gpt-4.1"
SEED = 7
TEST_SHARE = 0.6

SHAPES = {
    "direct": "The caller's last turn is a complete question about the topic.",
    "elliptical": "The agent's previous turn asks the caller something; the caller's last turn is a short answer "
                  "(2-8 words) that only makes sense with that question, and answering it needs the topic's info.",
    "followup": "The topic was discussed a few turns earlier; the caller's last turn is a short follow-up using "
                "'it', 'that', 'the other one', 'how long', etc. without naming the topic.",
    "confirm": "The agent's previous turn offers to explain the topic ('want me to walk you through ...?'); "
               "the caller's last turn just accepts ('yeah go ahead', 'yes please').",
    "switch": "The conversation was about something else; the caller's last turn abruptly asks about the topic, "
              "half-formed, the way people talk ('oh and also the uh ...').",
}
NEG_SHAPES = {
    "ack": "a bare acknowledgement or filler: 'okay', 'mm-hm', 'got it', 'right'",
    "hold": "asking the agent to wait: 'hold on', 'one sec let me grab it'",
    "info": "giving personal details the agent asked for: name, email, phone, address, booking number",
    "page": "about the companion web page itself: 'i'm on the page', 'what was the code again', 'i don't see it yet'",
    "social": "thanks, goodbye, small talk, or how their day is going",
    "human": "asking for a human, a manager, or to be transferred",
    "repeat": "asking the agent to repeat or slow down",
    "report": "reporting they did what the agent said, with no question: 'okay i switched it off'",
    "vent": "expressing frustration without asking anything: 'this is the third time this month'",
}

STYLE = """You write realistic transcripts of a phone-style voice call between a caller and {agent}.
The caller's lines are speech-to-text output: lowercase, little punctuation, fillers (uh, um, like), short. The agent's lines are short and spoken.
Return JSON: {"messages": [{"role": "assistant"|"user", "content": "..."}], "reference": "..."}.
messages: 2 to 8 turns, starting with the agent, ending with the caller ("user").
reference: if the last caller turn needs information from the topic, a standalone search question with all specifics a support expert would type; otherwise "".
Output JSON only."""


def chunks(domain):
    return [c for d in sorted(kb_dir(domain).glob("*.md")) for c in chunk_markdown(d.name, d.read_text(), 200)]


async def positive(client, style, chunk, shape, rng):
    prompt = (f"Topic (the info the caller will need, do not quote it):\n{chunk.text}\n\n"
              f"Shape: {SHAPES[shape]}\nMake the conversation specific to this topic.")
    return await _gen(client, style, prompt, {"need_kb": True, "shape": shape, "seed_chunk": chunk.chunk_id})


async def negative(client, style, shape, topic_chunk):
    prompt = (f"Background topic of the call (for realism only): {topic_chunk.heading}\n"
              f"The caller's last turn is {NEG_SHAPES[shape]}. It must NOT need any product information to answer.")
    return await _gen(client, style, prompt, {"need_kb": False, "shape": shape, "seed_chunk": None})


async def _gen(client, style, prompt, meta):
    for _ in range(3):
        r = await client.responses.create(model=MODEL, instructions=style, input=prompt + "\nReturn JSON.", temperature=0.9,
                                          text={"format": {"type": "json_object"}})
        try:
            data = json.loads(r.output_text)
            msgs = data["messages"]
            if msgs and msgs[-1]["role"] == "user" and all(m["role"] in ("user", "assistant") for m in msgs):
                return {**meta, "messages": msgs, "reference": data.get("reference", "") if meta["need_kb"] else ""}
        except (json.JSONDecodeError, KeyError, TypeError):
            pass
    return None


async def main(domain):
    load_dotenv(ROOT / ".env")
    client = AsyncOpenAI()
    rng = random.Random(SEED)
    style = STYLE.replace("{agent}", DOMAINS[domain][1])
    cs = chunks(domain)
    jobs = []
    for c in cs:  # two different shapes per chunk
        for shape in rng.sample(list(SHAPES), 2):
            jobs.append(positive(client, style, c, shape, rng))
    for i in range(len(cs) * 2 * 2 // 3):  # roughly 40% negatives overall
        jobs.append(negative(client, style, list(NEG_SHAPES)[i % len(NEG_SHAPES)], rng.choice(cs)))
    sem = asyncio.Semaphore(12)

    async def limited(j):
        async with sem:
            return await j
    cases = [c for c in await asyncio.gather(*[limited(j) for j in jobs]) if c]
    rng.shuffle(cases)
    for i, c in enumerate(cases):
        c["id"] = f"{domain}-c{i:03d}"
        c["split"] = "test" if rng.random() < TEST_SHARE else "train"
    (data_dir(domain) / "cases.json").write_text(json.dumps(cases, indent=1))
    pos = sum(c["need_kb"] for c in cases)
    print(f"{len(cases)} cases ({pos} need KB, {len(cases) - pos} not); "
          f"test {sum(c['split'] == 'test' for c in cases)}")


if __name__ == "__main__":
    import sys
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "ac"))
