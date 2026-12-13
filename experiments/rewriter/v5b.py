"""duet-v5b data: duet-v5's turns plus turns where the caller's meaning decides the search, and no target that
says the opposite of what the caller said.

polarity.py found v5 rewrites that flip the caller's meaning on two kinds of turn: a "no" to the agent's yes/no
question ("Did you change your PIN?" "No" -> "declined after PIN change"), and a fix that worked followed by a new
question (-> the solved problem again). The stages:

    convos      one conversation per SHAPES_V5B kind for every topic of the v5 training businesses, the caller's
                last turn about that topic (data/v5b/convos.jsonl). The v5 knowledge bases already have an article
                per topic, so the turns are retrieval-checked against them as usual.
    candidates  v4.candidates with the teacher told how answers and fixes change the search (TEACHER_PROMPT_V5B)
    check       v4.check against the v5 knowledge bases
    flips       one judge call per turn rates every candidate with polarity.py's verdicts; covers the new turns and
                the earlier turns of the shapes where meaning can flip (FLIP_SHAPES) (data/v5b/flips.jsonl)
    pairs       v4 + v5 + v5b turns, the company's name and Tillwave's product name taken out of the candidates,
                candidates judged "contradicts" or "drops" left out (a turn with none left is dropped), then the
                retrieval-checked pick (data/v5b/pairs.jsonl); train.py --data v5b

    uv run python experiments/rewriter/v5b.py convos|candidates|check|flips|pairs
"""
from __future__ import annotations

import asyncio
import json
import re
import sys

from common import BUSINESSES_V5, DATA_V5B, DEV_BUSINESSES_ALL
from polarity import VERDICTS, _transcript
import v4
import v5

CONVOS = DATA_V5B / "convos.jsonl"
CANDS = DATA_V5B / "candidates.jsonl"
CHECKED = DATA_V5B / "checked.jsonl"
FLIPS = DATA_V5B / "flips.jsonl"
CLEAN = DATA_V5B / "checked_clean.jsonl"
PAIRS = DATA_V5B / "pairs.jsonl"
GENERATORS = v5.GENERATORS
FLIP_JUDGE = ("gpt-5.4-mini", "low")  # one of polarity.py's two judges; the check still needs both to agree
KEEP = "keeps"
CONCURRENCY = 32
v4.CONCURRENCY = CONCURRENCY

# Earlier shapes where the last turn's meaning can flip in a rewrite: short answers, follow-ups, Tillwave calls.
FLIP_SHAPES = {"workflow_short", "confirm", "followup", "elliptical", "vague_followup", "thanks_then_question",
               "ack_then_followup", "call"}

SHAPES_V5B = {
    "answer_no": "The agent asks a yes/no question about a possible cause or detail of the caller's problem (did you "
                 "change X, is it plugged in, has it happened before, did you get an email); the caller's last turn "
                 "answers no in 1-5 words ('no', 'nope', 'no i haven't', 'no nothing like that').",
    "answer_no_more": "Like answer_no, but the caller says no and adds what is actually the case in a few words "
                      "('no it's the other one', 'no it just stopped by itself').",
    "answer_yes": "The agent asks a yes/no question about the caller's situation; the caller's last turn answers yes, "
                  "in 1-6 words, sometimes with a detail.",
    "negative_problem": "The caller's last turn states what does NOT work or did NOT happen (can't, won't, didn't, "
                        "never, no longer, isn't, not showing), plainly, as the problem.",
    "still_failing": "Earlier the agent suggested a fix for this topic's problem; the caller's last turn says they "
                     "tried it and it still does not work, maybe with what they see now.",
    "now_working": "Earlier the agent helped with a DIFFERENT problem and the fix worked; the caller's last turn says "
                   "so ('ok that worked', 'yeah it's fine now') and then asks a new question about this topic.",
}

CONVO_PROMPT = v5.CONVO_PROMPT  # same voice and speech-to-text style as the v5 conversations

TEACHER_PROMPT_V5B = v4.TEACHER_PROMPT_V4.replace(
    "- If the caller asks for or accepts",
    "- Keep the caller's meaning. A short answer replies to the agent's last question: after a \"no\", never write "
    "what the agent asked about as if it were true (asked \"did you change your PIN?\", answered \"no\": not \"declined "
    "after PIN change\"); write the problem, with the answer when it narrows the search (\"card declined, PIN not "
    "changed\"). Keep not, won't, can't and never when the caller says something fails.\n"
    "- When the caller says a fix worked and asks something new, search the new question, not the solved problem. "
    "When a fix did not work, keep the problem and name the fix already tried.\n"
    "- If the caller asks for or accepts")
assert TEACHER_PROMPT_V5B != v4.TEACHER_PROMPT_V4

FLIP_PROMPT = f"""You check search phrases written for a support agent's knowledge base from a phone call.
You see the last turns of the call and numbered phrases. For each phrase, decide whether it keeps the MEANING of
what the caller said in their last turn, read in context (a bare "No" answers the agent's question before it).

{VERDICTS}

Reply with JSON only: {{"verdicts": ["contradicts" | "drops" | "keeps", ...]}}, one per phrase, in order."""

# Tillwave's terminal is on every page of its guide, so like the company's name it only blurs the search (v5 put
# "Move 3500" in 57% of the Tillwave targets and at the start of live rewrites that never mentioned it).
PRODUCTS = {v4.TILLWAVE: r"Move(?:\s*/?\s*(?:3500|three five zero zero))?"}


def training_businesses() -> list[str]:
    return sorted(set(BUSINESSES_V5) - DEV_BUSINESSES_ALL)


def convos() -> None:
    from gen_data import _json, _ok
    tops = json.loads(v5.TOPICS.read_text())
    done = {r["topic_id"] for r in v4._jsonl(CONVOS)}
    jobs = [(b, i, t) for b in training_businesses() for i, t in enumerate(tops[b]) if f"v5-{b}-{i}" not in done]
    print(f"{len(jobs)} generation calls to make", flush=True)
    DATA_V5B.mkdir(parents=True, exist_ok=True)
    client = v4._client()
    shapes = "\n".join(f"- {k}: {v}" for k, v in SHAPES_V5B.items())
    fh = CONVOS.open("a")

    async def one(job):
        b, i, topic = job
        model = GENERATORS[(i + training_businesses().index(b)) % len(GENERATORS)]
        r = await _json(client, model, CONVO_PROMPT.format(agent=BUSINESSES_V5[b], topic=topic, shapes=shapes))
        for j, c in enumerate((r or {}).get("conversations", [])):
            if isinstance(c, dict) and c.get("shape") in SHAPES_V5B and _ok(c.get("messages")):
                fh.write(json.dumps({"id": f"v5b-{b}-{i}-{j}", "topic_id": f"v5-{b}-{i}", "business": b,
                                     "shape": c["shape"], "generator": model, "topic": topic,
                                     "messages": [{"role": m["role"], "content": m["content"].strip()}
                                                  for m in c["messages"]]}) + "\n")
        fh.flush()

    asyncio.run(v4._gather(jobs, one))
    fh.close()
    print(f"{sum(1 for _ in CONVOS.open())} conversations")


def candidates() -> None:
    v4.candidates(v4._turns(convos=[CONVOS], tillwave_calls=None), out=CANDS, prompt=TEACHER_PROMPT_V5B)


def check() -> None:
    v4.check(cands=CANDS, out=CHECKED, folder=v5.KB)


def _flip_rows() -> list[dict]:
    """The turns whose candidates are judged: every v5b turn and the earlier turns of FLIP_SHAPES."""
    rows = list(v4._jsonl(CHECKED))
    for path in (v4.CHECKED, v5.CHECKED):
        rows += [r for r in v4._jsonl(path) if r["shape"] in FLIP_SHAPES]
    return rows


def flips() -> None:
    done = {r["id"] for r in v4._jsonl(FLIPS)}
    todo = [r for r in _flip_rows() if r["id"] not in done]
    print(f"{len(todo)} turns to judge ({len(done)} done)", flush=True)
    client = v4._client()
    fh = FLIPS.open("a")

    async def judge(r):
        phrases = "\n".join(f"{n}. {q}" for n, q in enumerate(r["candidates"], 1))
        res = await client.responses.create(model=FLIP_JUDGE[0], instructions=FLIP_PROMPT,
                                            reasoning={"effort": FLIP_JUDGE[1]}, max_output_tokens=2000,
                                            input=f"{_transcript(r['messages'])}\n\nSearch phrases:\n{phrases}")
        verdicts = json.loads(res.output_text.strip().removeprefix("```json").removesuffix("```"))["verdicts"]
        if len(verdicts) != len(r["candidates"]):
            raise ValueError(f"{len(verdicts)} verdicts for {len(r['candidates'])} phrases")
        fh.write(json.dumps({"id": r["id"], "verdicts": verdicts}) + "\n")
        fh.flush()

    asyncio.run(v4._gather(todo, judge))
    fh.close()


def without_names(row: dict) -> dict:
    """The company's name (v5.without_brand) and a single-product business's product name out of every candidate."""
    row = v5.without_brand(row)
    if row["business"] not in PRODUCTS:
        return row
    name = re.compile(rf"\b{PRODUCTS[row['business']]}\b")  # case-sensitive: lowercase "move" is the verb
    return row | {"candidates": [" ".join(name.sub(" ", q).split()) or q for q in row["candidates"]]}


def keeping_meaning(row: dict, verdicts: list[str] | None) -> dict | None:
    """The row with only the candidates judged to keep the caller's meaning, or None when none does."""
    if verdicts is None:
        return row
    keep = [i for i, v in enumerate(verdicts) if v == KEEP]
    if not keep:
        return None
    field = "ranks" if "ranks" in row else "helps"
    return row | {"candidates": [row["candidates"][i] for i in keep], field: [row[field][i] for i in keep]}


def pairs() -> None:
    verdicts = {r["id"]: r["verdicts"] for r in v4._jsonl(FLIPS)}
    rows, dropped = [], 0
    for path in (v4.CHECKED, v5.CHECKED, CHECKED):
        for r in v4._jsonl(path):
            kept = keeping_meaning(without_names(r), verdicts.get(r["id"]))
            dropped += kept is None
            if kept:
                rows.append(kept)
    CLEAN.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} turns, {dropped} dropped with no candidate keeping the meaning")
    v4.pairs(checked=CLEAN, out_path=PAIRS)


if __name__ == "__main__":
    {"convos": convos, "candidates": candidates, "check": check, "flips": flips, "pairs": pairs}[sys.argv[1]]()
