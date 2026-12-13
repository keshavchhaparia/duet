"""gate-v4 data: more whole calls in new businesses, and contrast turns on the gate's borders.

gate-v3 still searched cut-off questions ("Is there a" 0.93) and skipped some puzzled short questions, while
"Why?" and "Which way up?" must keep searching. This grows the data about 2.5x with no word list anywhere:

    calls      whole synthetic calls (gen_calls.py's prompt) in the rewriter's v2 businesses and the new
               business types below, with two extra call shapes: callers cut off mid-sentence who finish the
               thought next turn, and callers puzzled by a step or a screen message
    contrast   from agent turns in those calls and the old ones, gpt-4.1 writes the caller's next turn as
               matched alternatives: fillers; cut-offs, each with the complete turn the caller meant (a pair,
               so the gate sees the same words with and without the missing part); puzzled short questions
               against asking to repeat or for the next step; very short complete questions

Every row is judged by both gate judges (judge.py label v4) like the rest. Speech-to-text never writes the
dash a generator uses for a cut-off, so asr_form removes it before judging.

    uv run python experiments/gate/contrast.py topics          # topics for the new businesses -> data/topics_v4.json
    uv run python experiments/gate/contrast.py calls [n]       # -> data/calls_v4.jsonl (resumable)
    uv run python experiments/gate/contrast.py examples        # new calls' caller turns -> examples.jsonl
    uv run python experiments/gate/contrast.py contrast [n]    # contrast turns -> examples.jsonl
    uv run python experiments/gate/contrast.py offers [n]      # offer-and-accept pairs -> examples.jsonl

offers: the first gate-v4 run learnt from the "repeat or next step" rows to skip a caller accepting an offer to be
talked through something new ("I'd rather do the refund myself, can you talk me through it?"), which the judges
call a lookup. So the agent's turn is rewritten to end with an offer, and the caller accepts it: an offer to
explain, show or walk through something not yet explained (the guide is needed) against an offer that needs
nothing from the guide (a callback, a case, holding, a colleague).
"""
from __future__ import annotations

import asyncio
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "experiments" / "rewriter")]

from dotenv import load_dotenv  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402

from common import (BUSINESSES, BUSINESSES_V2, DATA_V2, DEV_BUSINESSES, DEV_BUSINESSES_V2,  # noqa: E402
                    ROOT)
from gen_calls import CALLERS, SHAPES, job, write_calls  # noqa: E402
from short_turns import asr_form  # noqa: E402

DATA = HERE / "data"
CALLS = DATA / "calls_v4.jsonl"
TOPICS = DATA / "topics_v4.json"
GENERATOR = "gpt-4.1"
CONCURRENCY = 16
SEED = 41
TOPICS_PER_BUSINESS = 30

# New business types for the gate, none from an eval domain (AC, ISP, retail, SaaS, dental, vehicle
# ignition-lock programs, payments terminals: the live demo is a payments terminal) and none already in
# BUSINESSES or BUSINESSES_V2.
NEW_BUSINESSES = {
    "ev_charging": "Marco, a support agent for Plugway, a public electric car charging network and app",
    "home_printer": "Alice, a support agent for Inkwell home printers and ink subscriptions",
    "mortgage": "Simon, a mortgage servicing agent at Keystone Home Loans",
    "library": "Joan, a helpdesk librarian for Westbrook public libraries (cards, loans, e-books)",
    "parking": "Ahmed, a support agent for Parkeasy parking permits and the parking app",
    "vehicle_registration": "Diane, a clerk at the state motor vehicle registration office",
    "smart_lock": "Ethan, a support agent for Keyless smart door locks",
    "hospital_billing": "Monica, a billing adviser at St Brendan's Hospital",
    "cruise_line": "Pietro, a guest services agent for Bluecrest Cruises",
    "telehealth": "Fiona, a support agent for DocNow online doctor appointments",
    "student_loans": "Gareth, an adviser at Fairway student loan servicing",
    "public_transit": "Lin, a customer service agent for Metrolink transit cards and passes",
    "fitness_tracker": "Kai, a support agent for Pulseband fitness trackers and their app",
    "coffee_machine": "Bruno, a support agent for Crema home espresso machines",
    "camera_drone": "Yuki, a support agent for Skyhop camera drones",
    "boat_rental": "Ollie, a bookings agent for Harbourside boat and kayak rental",
}
NEW_DEV = {"library", "smart_lock", "cruise_line", "student_loans"}
DEV = DEV_BUSINESSES | DEV_BUSINESSES_V2 | NEW_DEV  # selection and eval only, never trained on
AGENTS = BUSINESSES | BUSINESSES_V2 | NEW_BUSINESSES

# The borders, as whole-call shapes (gen_calls.SHAPES gives the rest)
SHAPES_V4 = [
    "the line is poor: once or twice the caller's turn is cut off after only a few words, before they say what "
    "they mean (the transcript shows just those words, no dash), the agent asks them to go on, and they say the "
    "whole thing in their next turn",
    "the caller is puzzled by a step or a screen message: they ask short confused questions about what a word, "
    "a button or a message means, and once they ask the agent to repeat a step",
]
TOPIC_PROMPT = (
    "List {n} distinct customer-support topics for {agent}. Mix how-to, troubleshooting, policy, billing, account "
    "and product-fact topics, with the concrete plan names, codes, screen messages and numbers a guide would hold.\n"
    'Return JSON: {{"topics": ["one or two sentences each", ...]}}')

KINDS = {"filler": 2, "cutoff": 2, "puzzled": 2, "repeat": 2, "question": 2}
PROMPT = (
    "Below is the start of a phone support call, ending with the agent's turn. Write the caller's NEXT turn in "
    "several alternative ways, as a speech-to-text system would transcribe it (capitalised, punctuated, sometimes "
    "misheard, never a dash for a cut-off).\n"
    "- filler: {filler} different turns that are only a backchannel, acknowledgement or filler. Vary them.\n"
    "- cutoff: {cutoff} turns where the recording stopped partway, after only a few words of what the caller "
    "started to say (sometimes after an acknowledgement first), before they said what they wanted; for each, \"agent\" is the agent's very short reply asking them to go on, and "
    "\"full\" is the whole turn they then say, which brings something new: a question or a problem the agent has "
    "not answered yet. Vary how much came through.\n"
    "- puzzled: {puzzled} short turns (two to eight words) where the caller is confused by something the agent "
    "or the screen just said and asks what it means or where it is.\n"
    "- repeat: {repeat} short turns where the caller only asks the agent to say it again, slow down, or give the "
    "next step, with nothing new.\n"
    "- question: {question} complete but very short turns (one to four words) that ask something new or report "
    "a new problem, fitting this call.\n"
    'Output JSON only: {{"filler": [...], "cutoff": [{{"said": "...", "agent": "...", "full": "..."}}, ...], "puzzled": [...], '
    '"repeat": [...], "question": [...]}}\n\nCall so far:\n{call}')


OFFER_KINDS = {"offer_explain": 2, "offer_plain": 2}
OFFER_PROMPT = (
    "Below is the start of a phone support call. Rewrite the agent's LAST turn so it ends with an offer, then "
    "write the caller's reply accepting it, as speech-to-text would transcribe it. Vary the wording; some "
    "replies pick one of two options the agent gave, some add a reason or urge the agent on.\n"
    "- offer_explain: {offer_explain} versions where the agent offers to explain, walk the caller through, or "
    "send steps for something it has not explained yet in this call (or offers that as one of two options), and "
    "the caller accepts or chooses it.\n"
    "- offer_plain: {offer_plain} versions where the agent offers something that needs no product knowledge: a "
    "callback, opening a case, putting them on hold, passing them to a colleague, sending a summary of what "
    "was already said; the caller accepts.\n"
    'Output JSON only: {{"offer_explain": [{{"agent": "...", "caller": "..."}}, ...], "offer_plain": [...]}}\n\n'
    "Call so far:\n{call}")


def split_of(business: str) -> str:
    return "dev" if business in DEV else "train"


async def _json(client, prompt: str, max_tokens: int):
    for _ in range(3):
        try:
            res = await client.responses.create(model=GENERATOR, input=prompt, temperature=1.0,
                                                text={"format": {"type": "json_object"}}, max_output_tokens=max_tokens)
            return json.loads(res.output_text)
        except Exception as e:
            print("retry:", type(e).__name__, str(e)[:100], flush=True)
    return None


def topics() -> None:
    load_dotenv(ROOT / ".env")
    client = AsyncOpenAI()

    async def go():
        res = await asyncio.gather(*[_json(client, TOPIC_PROMPT.format(n=TOPICS_PER_BUSINESS, agent=a), 6000)
                                     for a in NEW_BUSINESSES.values()])
        return {b: (r or {}).get("topics", [])[:TOPICS_PER_BUSINESS] for b, r in zip(NEW_BUSINESSES, res)}

    out = asyncio.run(go())
    TOPICS.write_text(json.dumps(out, indent=1))
    print({b: len(t) for b, t in out.items()})


def calls(n: str = "700") -> None:
    tops = json.loads((DATA_V2 / "topics.json").read_text()) | json.loads(TOPICS.read_text())
    rng = random.Random(SEED)
    jobs = []
    for i in range(int(n)):
        business = rng.choice(sorted(tops))
        j = job(rng, f"v4call-{i:04d}", AGENTS[business], rng.choice(tops[business]), business=business)
        if rng.random() < 0.4:  # 40% on the two border shapes, the rest as before
            j["shape"] = rng.choice(SHAPES_V4)
        jobs.append(j)
    asyncio.run(write_calls(jobs, CALLS))


def _append(rows: list[dict]) -> None:
    have = {json.loads(line)["id"] for line in (DATA / "examples.jsonl").open()}
    rows = [r for r in rows if r["id"] not in have]
    with (DATA / "examples.jsonl").open("a") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    by = {}
    for r in rows:
        by[(r.get("kind", r["source"]), r["split"])] = by.get((r.get("kind", r["source"]), r["split"]), 0) + 1
    print(f"{len(rows)} rows added: {by}")


def examples() -> None:
    """Every caller turn of the new calls, as judge.py build does for the old ones."""
    rows = []
    for call in map(json.loads, CALLS.open()):
        for i, m in enumerate(call["messages"]):
            if m["role"] == "user" and i > 0:
                rows.append({"id": f"{call['id']}-{i}", "source": "calls4", "split": split_of(call["business"]),
                             "messages": call["messages"][:i + 1]})
    _append(rows)


def contexts(n: int) -> list[dict]:
    """Agent turns from the middle of calls: two per new call, one per old call (another seed than gate-v3's)."""
    rng = random.Random(SEED)
    out = []
    for path, per in ((CALLS, 2), (DATA / "calls.jsonl", 1)):
        for call in map(json.loads, path.open()):
            agent_turns = [i for i, m in enumerate(call["messages"]) if m["role"] == "assistant" and i >= 2]
            for i in rng.sample(agent_turns, min(per, len(agent_turns))):
                out.append({"id": f"{call['id']}-{i}", "business": call["business"],
                            "messages": call["messages"][:i + 1]})
    rng.shuffle(out)
    return out[:n]


def _row(c: dict, kind: str, j: int, text: str, messages: list | None = None) -> dict:
    return {"id": f"c4-{c['id']}-{kind}-{j}", "source": "contrast", "kind": kind, "split": split_of(c["business"]),
            "messages": (messages or c["messages"]) + [{"role": "user", "content": text}]}


def contrast(n: str = "2200") -> None:
    from query_eval import transcript
    load_dotenv(ROOT / ".env")
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(CONCURRENCY)
    rows = []

    async def one(c):
        async with sem:
            out = await _json(client, PROMPT.format(call=transcript(c["messages"][-8:]), **KINDS), 900)
        if not out:
            return
        for kind in ("filler", "puzzled", "repeat", "question"):
            for j, t in enumerate(out.get(kind, [])[:KINDS[kind]]):
                if isinstance(t, str) and asr_form(t):
                    rows.append(_row(c, kind, j, asr_form(t)))
        for j, pair in enumerate(out.get("cutoff", [])[:KINDS["cutoff"]]):
            if not (isinstance(pair, dict) and isinstance(pair.get("said"), str) and isinstance(pair.get("full"), str)):
                continue
            said, full = asr_form(pair["said"]), asr_form(pair["full"])
            if not said or not full or said.lower() == full.lower():
                continue
            rows.append(_row(c, "cutoff", j, said))
            rows.append(_row(c, "full", j, full))
            # the completed turn as it often arrives live: after the cut-off and the agent asking them to go on
            agent = pair.get("agent")
            if j == 0 and isinstance(agent, str) and agent.strip():
                rows.append(_row(c, "full_after", j, full,
                                 c["messages"] + [{"role": "user", "content": said},
                                                  {"role": "assistant", "content": agent.strip()}]))

    async def go():
        await asyncio.gather(*[one(c) for c in contexts(int(n))])

    asyncio.run(go())
    _append(rows)


def offers(n: str = "1200") -> None:
    from query_eval import transcript
    load_dotenv(ROOT / ".env")
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(CONCURRENCY)
    rows = []
    rng = random.Random(SEED + 1)
    ctxs = contexts(10 ** 6)
    rng.shuffle(ctxs)  # a different draw from the contrast turns' contexts

    async def one(c):
        async with sem:
            out = await _json(client, OFFER_PROMPT.format(call=transcript(c["messages"][-8:]), **OFFER_KINDS), 900)
        for kind in OFFER_KINDS:
            for j, pair in enumerate((out or {}).get(kind, [])[:OFFER_KINDS[kind]]):
                if isinstance(pair, dict) and isinstance(pair.get("agent"), str) and isinstance(pair.get("caller"), str):
                    agent, caller = pair["agent"].strip(), asr_form(pair["caller"])
                    if agent and caller:
                        rows.append(_row(c, kind, j, caller, c["messages"][:-1] + [{"role": "assistant",
                                                                                   "content": agent}]))

    async def go():
        await asyncio.gather(*[one(c) for c in ctxs[:int(n)]])

    asyncio.run(go())
    _append(rows)


if __name__ == "__main__":
    {"topics": topics, "calls": calls, "examples": examples, "contrast": contrast, "offers": offers}[sys.argv[1]](*sys.argv[2:])
