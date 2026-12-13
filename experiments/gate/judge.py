"""The gate's teacher: does the caller's last turn need a NEW knowledge-base lookup?

The old gate learned "will the next reply use the guide?", which mid-procedure is nearly always
yes, so it searched on "okay, go on". Duet keeps the previous lookup in the agent's context when
the gate skips, and the agent can still search itself, so the question the gate should answer is
narrower: does this turn bring something new the guide would answer. JUDGE_PROMPT says that.

    uv run python experiments/gate/judge.py live [model] [effort]   # one judge on the live turns (comparison)
    uv run python experiments/gate/judge.py build    # calls + rewriter snippets + live -> data/examples.jsonl
    uv run python experiments/gate/judge.py label [v3|v4] [chunk] [splits]   # both JUDGES on every example (resumable) -> data/judged.jsonl
    uv run python experiments/gate/judge.py third             # a third judge on the turns the v4 judges split on

Two judges disagree on about one turn in seven, mostly borderline ones ("something like that.",
"Yeah. Go on. Just as quick as you can"), and each gets some clear ones wrong, so every example
keeps both votes and the gate trains on their mean: 0, 0.5 or 1.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "experiments" / "rewriter"), str(HERE.parents[1] / "experiments" / "retrieval")]

from dotenv import load_dotenv  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402

from common import DATA as REWRITER_DATA, DEV_BUSINESSES, ROOT  # noqa: E402
from query_eval import LLM_SMALL, transcript  # noqa: E402

DATA = HERE / "data"
CONTEXT_TURNS = 8
CONCURRENCY = 48  # 16 took ~10 min per 4,000 turns; the API takes more
JUDGES = {"mini": ("gpt-5.4-mini", "low"), "luna": ("gpt-6-luna", "none")}
SNIPPETS = 4000   # rewriter v3 snippets mixed in: short openings and one-off questions
SEED = 11

JUDGE_PROMPT = (
    "A voice support agent answers callers using the company's product guide. Before each reply a fast search can "
    "fetch passages from the guide. Passages fetched earlier in the call stay available to the agent, so a new "
    "search is needed only when the caller's LAST turn brings something new that the guide would answer.\n"
    "Answer yes when the last turn: asks a question about the product, a procedure, a policy, a fee, a code or what "
    "something means; describes a new problem, symptom, error or screen message; asks how to do something, or "
    "accepts an offer to explain something the agent has not explained yet; or, in the middle of a procedure, asks "
    "something new or reports an unexpected result ('it says declined, what now?').\n"
    "Answer no when the last turn: acknowledges, agrees or confirms ('okay', 'yes, that's right', 'go ahead', 'got "
    "it'); reports progress or the expected result ('I'm on the page', 'it's in', 'it printed'); asks the agent to "
    "wait, repeat or carry on, or asks what's next in steps the agent is already giving; gives details the agent "
    "asked for (names, numbers, serials, amounts, codes) to note or look up in an account; thanks, says goodbye, "
    "makes small talk, or urges without a new question ('I've got customers waiting'); asks for a person or a "
    "callback; or is only filler or a fragment.\n"
    "When a turn mixes both, answer yes only if it holds a new question or problem.\n"
    "Reply with one word: yes or no.")

# gate-v4: the same decision, two borders spelt out. A turn the speech recogniser cut off before the caller said
# what they want has nothing to search yet, and they finish it next turn, which is searched then; gate-v3's judges
# often called such a cut-off question a lookup. A puzzled question about what was just said or shown is a new
# question, unlike a request to hear it again.
JUDGE_PROMPT_V4 = JUDGE_PROMPT.replace(
    "When a turn mixes both,",
    "If the last turn was cut off before the caller got to what they want ('Can I also', 'So what about the'), "
    "answer no: nothing new has been said yet, and they will finish it in their next turn. If what came through "
    "already names a new problem, error, symptom or question, answer yes. A short puzzled question about what "
    "something the agent or the screen just said means, or where something is, is a new question: yes; asking "
    "only to hear it again or for the next step is no.\n"
    "When a turn mixes both,")
assert JUDGE_PROMPT_V4 != JUDGE_PROMPT
PROMPTS = {"v3": (JUDGE_PROMPT, ""), "v4": (JUDGE_PROMPT_V4, "4")}  # version -> (prompt, suffix of the vote keys)
THIRD = ("gpt-4.1", None)  # tie-breaker on the v4 split turns: a different model family from both judges


async def judge(rows: list[dict], model: str, reasoning: str | None = "none", key: str = "need", sink=None,
                instructions: str = JUDGE_PROMPT) -> None:
    load_dotenv(ROOT / ".env")
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(CONCURRENCY)

    async def one(r):
        async with sem:
            for _ in range(3):
                try:
                    extra = {"reasoning": {"effort": reasoning}} if reasoning else {"temperature": 0}
                    res = await client.responses.create(
                        model=model, instructions=instructions, input=transcript(r["messages"][-CONTEXT_TURNS:]),
                        max_output_tokens=400, **extra)
                    word = res.output_text.strip().lower()
                    if word.startswith(("yes", "no")):
                        r[key] = word.startswith("yes")
                        if sink:
                            sink(r)
                        return
                except Exception as e:
                    print("retry:", type(e).__name__, str(e)[:100], flush=True)

    await asyncio.gather(*[one(r) for r in rows])


def live(model: str = LLM_SMALL, reasoning: str = "none") -> None:
    rows = [json.loads(line) for line in (DATA / "live.jsonl").open()]
    for r in rows:
        r.pop("need", None)
    asyncio.run(judge(rows, model, reasoning))
    out = DATA / f"live_judged_{model}_{reasoning}.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows if "need" in r))
    print(f"{model}/{reasoning}: {sum(r.get('need', False) for r in rows)}/{len(rows)} need -> {out}")


def build() -> None:
    import random
    rows = []
    for call in map(json.loads, (DATA / "calls.jsonl").open()):
        split = "dev" if call["business"] in DEV_BUSINESSES else "train"
        for i, m in enumerate(call["messages"]):
            if m["role"] == "user" and i > 0:
                rows.append({"id": f"{call['id']}-{i}", "source": "calls", "split": split,
                             "messages": call["messages"][:i + 1]})
    snippets = [json.loads(line) for line in (REWRITER_DATA / "v3" / "pairs.jsonl").open()]
    random.Random(SEED).shuffle(snippets)
    for r in snippets[:SNIPPETS]:
        rows.append({"id": f"snip-{r['id']}", "source": "snippets",
                     "split": "dev" if r["business"] in DEV_BUSINESSES else "train", "messages": r["messages"]})
    for r in map(json.loads, (DATA / "live.jsonl").open()):
        rows.append({"id": f"live-{r['id']}", "source": "live", "split": "live", "messages": r["messages"]})
    (DATA / "examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    by = {}
    for r in rows:
        by[(r["source"], r["split"])] = by.get((r["source"], r["split"]), 0) + 1
    print(by)


def _save(out: Path, rows: list[dict]) -> None:
    """Write then rename, so a reader (training, eval) never sees half a file."""
    tmp = out.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(out)


def _rows() -> tuple[Path, list[dict]]:
    out = DATA / "judged.jsonl"
    done = {}
    if out.exists():
        for r in map(json.loads, out.open()):
            done[r["id"]] = r
    return out, [done.get(r["id"], r) for r in map(json.loads, (DATA / "examples.jsonl").open())]


def label(version: str = "v3", chunk: str = "4000", splits: str = "") -> None:
    """Both judges with one prompt version; votes go to keys mini/luna (v3) or mini4/luna4 (v4).
    `splits` (comma-separated, e.g. live2) limits it to those splits."""
    prompt, suffix = PROMPTS[version]
    out, rows = _rows()
    for key, (model, effort) in JUDGES.items():
        todo = [r for r in rows if key + suffix not in r and (not splits or r["split"] in splits.split(","))]
        print(f"{key}{suffix}: {len(todo)} to judge", flush=True)
        for i in range(0, len(todo), int(chunk)):  # checkpoint every chunk, so a crash loses little
            asyncio.run(judge(todo[i:i + int(chunk)], model, effort, key + suffix, instructions=prompt))
            _save(out, rows)
            print(f"  {min(i + int(chunk), len(todo))}/{len(todo)}", flush=True)
    keys = [k + suffix for k in JUDGES]
    full = [r for r in rows if all(k in r for k in keys)]
    agree = sum(r[keys[0]] == r[keys[1]] for r in full)
    print(f"{len(full)}/{len(rows)} judged by both ({version}), agree {agree / max(len(full), 1):.3f}")


def third() -> None:
    """A third vote (THIRD, v4 prompt) on the turns the two v4 judges split on: key third4."""
    out, rows = _rows()
    todo = [r for r in rows if "mini4" in r and "luna4" in r and r["mini4"] != r["luna4"] and "third4" not in r]
    print(f"third4: {len(todo)} split turns to judge", flush=True)
    asyncio.run(judge(todo, *THIRD, key="third4", instructions=JUDGE_PROMPT_V4))
    _save(out, rows)


if __name__ == "__main__":
    {"live": live, "build": build, "label": label, "third": third}[sys.argv[1]](*sys.argv[2:])
