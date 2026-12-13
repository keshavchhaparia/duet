"""Whole synthetic support calls, so the gate learns turns in the middle of a call.

The rewriter's data are short snippets (2-8 messages). The gate's hard cases sit deep in a call:
"okay, I'm on the page", "what's next?", "it says declined, now what?", a serial number read
out. Each call here is 14-30 turns in one of the rewriter's businesses (common.BUSINESSES,
topics from data/topics.json), with a varied caller temperament and call shape, caller speech
written the way speech-to-text gives it. Every caller turn later becomes a gate example.

    uv run python experiments/gate/gen_calls.py 700      # -> data/calls.jsonl (resumable)
"""
from __future__ import annotations

import asyncio
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "experiments" / "rewriter")]

from dotenv import load_dotenv  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402

from common import BUSINESSES, DATA as REWRITER_DATA, ROOT  # noqa: E402

DATA = HERE / "data"
OUT = DATA / "calls.jsonl"
GENERATOR = "gpt-4.1"
CONCURRENCY = 16

CALLERS = [
    "impatient and in a hurry, has customers or people waiting, short clipped answers, urges the agent to be quick",
    "friendly and chatty, adds small talk and side comments",
    "confused and not technical, needs things repeated, apologises a lot",
    "terse, mostly one or two word answers",
    "rambling, long turns with false starts and filler ('um', 'like', 'you know', 'so basically')",
    "polite but stressed, the problem is costing them money",
    "older caller, slow, asks the agent to wait while they find things",
    "sceptical, questions whether the fix will work, asks why",
]
SHAPES = [
    "the agent walks the caller through a multi-step procedure one step at a time; the caller reports progress after "
    "each step and asks one new question midway when something on screen differs from what was described",
    "the agent needs details first (a name, an account, order or serial number read out digit by digit), looks "
    "something up, then explains a policy or fee the caller asks about",
    "the caller has two separate problems; the second comes up after the first is solved",
    "the agent offers to show the steps on the caller's phone; the caller accepts, opens a page, reads out a short "
    "code from it, says when it is open, then follows the steps and asks one question about a step",
    "the caller asks several follow-up questions about the same topic (limits, costs, timing, exceptions)",
    "the fix does not work the first time; the caller reports the new error message and the agent tries something else",
    "the caller asks for a person or a callback partway through; the agent arranges it after taking details",
    "the caller keeps putting the agent on hold ('hang on', 'one sec') while doing things, and interrupts once",
]
PROMPT = (
    "Write a realistic phone support call transcript between {agent} and a caller.\n"
    "Topic: {topic}\n"
    "Caller: {caller}.\n"
    "Shape of the call: {shape}.\n"
    "Rules: {turns} turns in total, alternating, starting with the agent's greeting and ending when the call ends. "
    "Write the caller's words as speech-to-text would transcribe them: filler words, false starts, fragments, numbers "
    "and codes spoken as words ('four two five oh'), occasional mishearings. Keep agent turns short and spoken (one to "
    "three sentences, one step at a time). Use concrete product names, steps, screen messages and numbers. Many caller "
    "turns should be short: acknowledgements, progress reports, waiting, details read out, 'what's next'.\n"
    'Output JSON only: {{"messages": [{{"role": "assistant" or "user", "content": "..."}}, ...]}}')


def job(rng: random.Random, call_id: str, agent: str, topic: str, **extra) -> dict:
    """One call to write: a topic, a caller temperament, a call shape and a length."""
    return {"id": call_id, "agent": agent, "topic": topic, "caller": rng.choice(CALLERS),
            "shape": rng.choice(SHAPES), "turns": rng.randint(14, 30)} | extra


async def write_calls(jobs: list[dict], out: Path) -> None:
    """Writes each job's call to `out` (appending; skip jobs already there by count)."""
    load_dotenv(ROOT / ".env")
    client = AsyncOpenAI()
    out.parent.mkdir(exist_ok=True)
    done = sum(1 for _ in out.open()) if out.exists() else 0
    jobs = jobs[done:]
    print(f"{len(jobs)} calls to write ({done} done)", flush=True)
    sem = asyncio.Semaphore(CONCURRENCY)
    fh = out.open("a")

    async def one(j):
        async with sem:
            for _ in range(3):
                try:
                    res = await client.responses.create(
                        model=GENERATOR, input=PROMPT.format(**j),
                        text={"format": {"type": "json_object"}}, temperature=1.0, max_output_tokens=4000)
                    msgs = json.loads(res.output_text)["messages"]
                    if len(msgs) >= 8 and all(m.get("role") in ("user", "assistant") and m.get("content") for m in msgs):
                        fh.write(json.dumps(j | {"messages": msgs}) + "\n")
                        fh.flush()
                        return
                except Exception as e:
                    print("retry:", type(e).__name__, str(e)[:100], flush=True)

    await asyncio.gather(*[one(j) for j in jobs])
    fh.close()
    print(f"done: {sum(1 for _ in out.open())} calls", flush=True)


def main(n: int) -> None:
    topics = json.loads((REWRITER_DATA / "topics.json").read_text())
    rng = random.Random(7)
    jobs = []
    for i in range(n):
        business = rng.choice(sorted(BUSINESSES))
        jobs.append(job(rng, f"call-{i:04d}", BUSINESSES[business], rng.choice(topics[business]), business=business))
    asyncio.run(write_calls(jobs, OUT))


if __name__ == "__main__":
    main(int(sys.argv[1]))
