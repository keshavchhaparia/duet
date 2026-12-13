"""More short caller turns for the gate: fillers, cut-off fragments, and short real questions.

gate-v2 already skips most acknowledgements, but on live calls the speech recogniser's cut-off
fragments still searched ("Is there a" 0.90, "eruption?" 0.45) and a bare "Yeah." sat on the bar
(0.05). Its training calls have few such turns in context. This writes them in context, from the
same synthetic calls, and the two gate judges label them like every other example (judge.py), so
the gate learns them from data, not from a word list:

    filler      a backchannel or acknowledgement as speech-to-text writes it
    fragment    the caller's speech cut off mid-sentence, or a stray word or two from an unfinished one
    question    a complete but very short new question or problem: the contrast, so "short" alone
                never means "no lookup"

    uv run python experiments/gate/short_turns.py [contexts]   # appends to data/examples.jsonl
    uv run python experiments/gate/judge.py label                # judges the new rows only
"""
from __future__ import annotations

import asyncio
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "experiments" / "rewriter")]

from dotenv import load_dotenv  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402

from common import DEV_BUSINESSES, ROOT  # noqa: E402

DATA = HERE / "data"
TILLWAVE_CALLS = ROOT / "experiments" / "retrieval" / "data" / "tillwave_calls.jsonl"
GENERATOR = "gpt-4.1"
CONCURRENCY = 16
SEED = 13
PER_CALL = 2   # agent turns used per call
KINDS = {"filler": 2, "fragment": 2, "question": 2}  # caller turns written per context

PROMPT = (
    "Below is the start of a phone support call, ending with the agent's turn. Write the caller's NEXT turn in "
    "several alternative ways, as a speech-to-text system would transcribe it (capitalised, punctuated, sometimes "
    "misheard).\n"
    "- filler: {filler} different turns that are only a backchannel, acknowledgement or filler: no question, no "
    "new information. Vary them; some one word, some two to five.\n"
    "- fragment: {fragment} different turns where the caller's speech was cut off mid-sentence, or only a stray "
    "word or two of a sentence they never finished came through. Some may start a question without finishing it; "
    "some may be one misheard word.\n"
    "- question: {question} different complete but very short turns (one to six words) that ask something new or "
    "describe a new problem the agent has not answered yet, fitting this call.\n"
    'Output JSON only: {{"filler": [...], "fragment": [...], "question": [...]}}\n\nCall so far:\n{call}')


_DASH_END = re.compile(r"\s*(—|–|-|\.\.\.|…)+\s*$")
_DASH_MID = re.compile(r"\s*(—|–|…)\s*")


def asr_form(text: str) -> str:
    """The generator marks cut-offs with dashes and ellipses; speech-to-text never does (live:
    "Is there a", "Okay. I just"). Left in, the gate could learn the dash instead of the cut-off."""
    return _DASH_MID.sub(" ", _DASH_END.sub("", text)).strip()


def contexts(n: int) -> list[dict]:
    """Agent turns from the middle of synthetic calls (training calls and the Tillwave adaptation calls)."""
    rng = random.Random(SEED)
    out = []
    for path, business_of in ((DATA / "calls.jsonl", lambda c: c["business"]),
                              (TILLWAVE_CALLS, lambda c: "tillwave")):
        for call in map(json.loads, path.open()):
            agent_turns = [i for i, m in enumerate(call["messages"]) if m["role"] == "assistant" and i >= 2]
            for i in rng.sample(agent_turns, min(PER_CALL, len(agent_turns))):
                out.append({"id": f"{call['id']}-{i}", "business": business_of(call), "messages": call["messages"][:i + 1]})
    rng.shuffle(out)
    return out[:n]


async def write(ctxs: list[dict]) -> list[dict]:
    from query_eval import transcript
    load_dotenv(ROOT / ".env")
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(CONCURRENCY)
    rows = []

    async def one(c):
        async with sem:
            for _ in range(3):
                try:
                    res = await client.responses.create(
                        model=GENERATOR, input=PROMPT.format(call=transcript(c["messages"][-8:]), **KINDS),
                        text={"format": {"type": "json_object"}}, temperature=1.0, max_output_tokens=600)
                    turns = json.loads(res.output_text)
                    for kind in KINDS:
                        for j, t in enumerate(turns.get(kind, [])[:KINDS[kind]]):
                            if isinstance(t, str) and asr_form(t):
                                t = asr_form(t)
                                rows.append({"id": f"short-{c['id']}-{kind}-{j}", "source": "short", "kind": kind,
                                             "split": "dev" if c["business"] in DEV_BUSINESSES else "train",
                                             "messages": c["messages"] + [{"role": "user", "content": t.strip()}]})
                    return
                except Exception as e:
                    print("retry:", type(e).__name__, str(e)[:100], flush=True)

    await asyncio.gather(*[one(c) for c in ctxs])
    return rows


def main(n: str = "1500") -> None:
    have = {json.loads(line)["id"] for line in (DATA / "examples.jsonl").open()}
    rows = [r for r in asyncio.run(write(contexts(int(n)))) if r["id"] not in have]
    with (DATA / "examples.jsonl").open("a") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    by = {}
    for r in rows:
        by[(r["kind"], r["split"])] = by.get((r["kind"], r["split"]), 0) + 1
    print(f"{len(rows)} short turns added: {by}")


if __name__ == "__main__":
    main(*sys.argv[1:])
