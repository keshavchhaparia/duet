"""Generate duet-v3's extra training turns: callers who need NO search, and contrast turns that do.

    uv run python experiments/rewriter/gen_data_v3.py                         # batch a: KINDS, 2,000
    uv run python experiments/rewriter/gen_data_v3.py --batch b              # batch b: KINDS_B, 900

Why: on the demo page a goodbye ("thanks, I've got the reference, I'll wait to hear from them, bye")
passed the gate and duet-v2 turned it into a long query, because v1/v2 data only ever ended on a
turn that needs the knowledge base. Here an existing v1/v2 conversation is continued by one agent
reply and one more caller turn of a given kind. Most kinds need no search; two (thanks then a new
question, okay then a follow-up) do, so the student learns to tell them apart rather than to go
quiet after "thanks". The v3 teacher (teacher.py --v3) decides each label, not the kind.

Batch b (added after the first) is for two things the student must learn rather than a word list do:
spoken filler never reaches the query ("yeah so actually um sorry ..." around a real question), and
continuation or apology turns ("sorry, go on", "okay, next", "yeah i'm with you") need no search.

Continued conversations keep their business, so the dev split by business still holds.

Output: data/v3/convos.jsonl (resumable).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random

from dotenv import load_dotenv
from openai import AsyncOpenAI

from common import BUSINESSES, BUSINESSES_V2, DATA, DATA_V2, DATA_V3, ROOT
from gen_data import CONCURRENCY, GENERATORS, _json, _ok
from query_eval import transcript


# kind -> (share of the new turns, what the caller's new last turn does)
KINDS = {
    "closing": (0.30, "thanks the agent and says goodbye. Vary the length: sometimes two words ('cheers bye'), "
                      "sometimes a long wrap-up that repeats back what will happen next, mentions the reference or "
                      "case number they were given, says they will wait to hear back, and thanks the agent again."),
    "ack": (0.15, "only acknowledges what the agent said, in 1-4 words ('okay', 'right got it', 'mm-hm yeah')."),
    "hold": (0.10, "asks the agent to wait while they find something or do a step ('hang on let me grab the "
                   "letter', 'one sec i'm walking to the garage')."),
    "smalltalk": (0.10, "makes a comment with no question and nothing new to look up: relief, a complaint about "
                        "their day, a joke, saying it was easier than expected."),
    "thanks_then_question": (0.20, "thanks the agent, then asks a NEW question about a different part of the "
                                   "same business (a fee, a policy, a how-to, a time limit)."),
    "ack_then_followup": (0.15, "says okay, then asks a follow-up question about what the agent just said."),
}

KINDS_B = {
    "continue": (0.45, "only tells the agent to carry on, or apologises for interrupting, and adds nothing new "
                       "('sorry go on', 'okay next', 'yeah i'm with you', 'mm-hm keep going', 'sorry i cut you off, "
                       "carry on', 'right okay and then')."),
    "filler_question": (0.40, "asks one real question about this business, wrapped in heavy spoken filler and "
                              "apologies: 'yeah', 'so basically', 'actually', 'um', 'like', 'sorry', 'you know', "
                              "'i mean', false starts ('so yeah actually sorry um i was gonna ask, like, ...')."),
    "filler_ack": (0.15, "is only filler and agreement with no question ('yeah yeah no totally', 'um yeah so "
                         "basically yeah okay', 'sorry yeah that's fine')."),
}
BATCHES = {"a": (KINDS, 2000, 7), "b": (KINDS_B, 900, 8)}  # batch -> (kinds, conversations, seed)

CONTINUE_PROMPT = """Here is a phone call between a caller and {agent}, a voice agent.
The caller's lines are speech-to-text output: lowercase, little punctuation, fillers (uh, um, like).

{transcript}

Continue the call by exactly two lines:
1. The agent's reply to the caller's last line: 1-3 short spoken sentences that answer or act on it, with concrete
   invented details where needed (a fee, a time frame, a reference number, a team that will call back).
2. The caller's next line, which {kind}

Return JSON: {{"agent": "...", "caller": "..."}}"""


def _kinds(kinds_spec: dict, n: int, rng: random.Random) -> list[str]:
    kinds = [k for k, (share, _) in kinds_spec.items() for _ in range(round(share * n))]
    rng.shuffle(kinds)
    return kinds[:n]


async def main(batch: str):
    kinds_spec, n, seed = BATCHES[batch]
    tag = "v3" if batch == "a" else f"v3{batch}"  # batch a ids predate batches
    load_dotenv(ROOT / ".env")
    client = AsyncOpenAI()
    DATA_V3.mkdir(parents=True, exist_ok=True)
    out = DATA_V3 / "convos.jsonl"
    done = {json.loads(line)["id"] for line in out.open()} if out.exists() else set()
    rng = random.Random(seed)
    base = [r for f in (DATA / "convos.jsonl", DATA_V2 / "convos.jsonl") for r in map(json.loads, f.open())]
    picked = rng.sample(base, n)
    jobs = [(r, k) for r, k in zip(picked, _kinds(kinds_spec, n, rng)) if f"{tag}-{r['id']}" not in done]
    print(f"{len(jobs)} to continue ({len(done)} done)", flush=True)
    sem = asyncio.Semaphore(CONCURRENCY)
    agents = BUSINESSES | BUSINESSES_V2

    async def one(i, r, kind):
        model = GENERATORS[i % len(GENERATORS)]
        prompt = CONTINUE_PROMPT.format(agent=agents[r["business"]], transcript=transcript(r["messages"]),
                                        kind=kinds_spec[kind][1])
        async with sem:
            res = await _json(client, model, prompt)
        if not isinstance(res, dict):
            return
        msgs = [*r["messages"], {"role": "assistant", "content": str(res.get("agent", "")).strip()},
                {"role": "user", "content": str(res.get("caller", "")).strip()}]
        if not _ok(msgs):
            return
        row = {"id": f"{tag}-{r['id']}", "topic_id": r["topic_id"], "business": r["business"], "shape": kind,
               "generator": model, "topic": r["topic"], "messages": msgs[-8:]}
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")

    await asyncio.gather(*[one(i, r, k) for i, (r, k) in enumerate(jobs)])
    print(f"done: {sum(1 for _ in out.open())} conversations in {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="a", choices=BATCHES)
    asyncio.run(main(ap.parse_args().batch))
