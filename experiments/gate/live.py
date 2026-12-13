"""Caller turns from simulated demo calls, labelled by the duet-v3 teacher: the gate's live eval.

    uv run python experiments/gate/live.py <folder of simclient .log files>
    uv run python experiments/gate/live.py collect <folder> ...   # more demo turns -> examples.jsonl, split live2

`collect` adds every other demo call's caller turns (recursively, deduplicated against live.jsonl and each
other) as a second, larger live test set for the two gate judges (judge.py label). Test only: never trained on.

Each `TURN user/voice` line becomes a case: the conversation so far (caller and agent speech
only) plus that turn. The v3 teacher (experiments/rewriter/teacher.py) writes either a search
query or NONE; a turn needs a lookup when the query is not empty. These are the turns the demo
shows, so this set checks the gate where it is seen. Output: data/live.jsonl.
"""
from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "experiments" / "rewriter"), str(HERE.parents[1] / "experiments" / "retrieval")]

from dotenv import load_dotenv  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402

from common import ROOT  # noqa: E402
from query_eval import LLM_SMALL, transcript  # noqa: E402
from teacher import TEACHER_PROMPT_V3, clean_label  # noqa: E402

DATA = HERE / "data"
OUT = DATA / "live.jsonl"
TURN = re.compile(r"^\s*[\d.]+ TURN (agent/speech|user/voice): (.*)$")
CONCURRENCY = 8


def cases(log: Path) -> list[dict]:
    messages, out = [], []
    for line in log.read_text(errors="replace").splitlines():
        m = TURN.match(line)
        if not m:
            continue
        role = "user" if m.group(1) == "user/voice" else "assistant"
        if role == "user":
            out.append({"id": f"{log.stem}-{len(out)}", "messages": messages + [{"role": "user", "content": m.group(2)}]})
        messages = messages + [{"role": role, "content": m.group(2)}]
    return out


async def label(rows: list[dict]) -> None:
    load_dotenv(ROOT / ".env")
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(CONCURRENCY)

    async def one(r):
        async with sem:
            res = await client.responses.create(model=LLM_SMALL, instructions=TEACHER_PROMPT_V3,
                                                reasoning={"effort": "none"},
                                                input=transcript(r["messages"][-8:]), max_output_tokens=60)
            r["query"] = clean_label(res.output_text)

    await asyncio.gather(*[one(r) for r in rows])


def main(folder: str) -> None:
    rows = [c for log in sorted(Path(folder).glob("*.log")) for c in cases(log)]
    asyncio.run(label(rows))
    DATA.mkdir(exist_ok=True)
    OUT.write_text("".join(json.dumps(r | {"need": bool(r["query"])}) + "\n" for r in rows if r["query"] is not None))
    print(f"{len(rows)} turns, {sum(1 for r in rows if r['query'])} need a lookup -> {OUT}")


def collect(*folders: str) -> None:
    def key(r):
        return tuple(m["content"].strip().lower() for m in r["messages"][-3:])
    seen = {key(r) for r in map(json.loads, OUT.open())}
    have = {json.loads(line)["id"] for line in (DATA / "examples.jsonl").open()}
    rows = []
    for folder in folders:
        for log in sorted(Path(folder).rglob("*.log")):
            for c in cases(log):
                if key(c) not in seen:
                    seen.add(key(c))
                    rid = f"live2-{log.parent.name}-{c['id']}"
                    if rid not in have:
                        rows.append({"id": rid, "source": "live2", "split": "live2", "messages": c["messages"]})
    with (DATA / "examples.jsonl").open("a") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"{len(rows)} new live2 turns -> examples.jsonl")


if __name__ == "__main__":
    collect(*sys.argv[2:]) if sys.argv[1] == "collect" else main(sys.argv[1])
