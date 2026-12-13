"""Why did prefetch (B) replies miss? Retrieval miss vs answer error, from an answer_eval.py dump.

For every B reply graded below 2 (by the fact-sheet judge when there is one, else the gold-chunk judge):
  gold_attached   was any gold chunk among the attached chunks?
  sufficient      does the attached knowledge contain what a correct reply needs? (gpt-4.1, with the
                  fact sheet as ground truth; catches answers that sit in a non-gold chunk, since a
                  consistent KB repeats facts across documents)
  cause           retrieval miss (not sufficient), answer error (sufficient but the reply is wrong or
                  vague), or partial (graded 1 with sufficient knowledge)
A tool call on top of prefetch is also recorded: if the model searched again, the attached chunks were
not the only knowledge it had.

    PYTHONPATH=.:experiments/retrieval .venv/bin/python experiments/retrieval/answer_failures.py <dump.json> [domains...]
"""
from __future__ import annotations

import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

from domains import DATA, ROOT, factsheet
from query_eval import Retriever

MODEL = "gpt-4.1"
PROMPT = """A support agent got these knowledge-base results attached for the caller's last turn.
Do the attached results contain the information a correct reply needs? The fact sheet (if given) is the ground
truth. Answer "yes" if a careful agent could answer correctly from the attached results alone, "partly" if only
some of the needed facts are there, "no" otherwise.
Return JSON {"sufficient": "yes"|"partly"|"no", "why": "short"}."""


async def check(client, sem, case, chunks, sheet):
    convo = "\n".join(f"{'Caller' if m['role'] == 'user' else 'Agent'}: {m['content']}" for m in case["messages"])
    attached = "\n\n".join(chunks[i] for i in case["attached"])
    extra = f"\n\nFact sheet (ground truth):\n{sheet}" if sheet else ""
    async with sem:
        r = await client.chat.completions.create(
            model=MODEL, temperature=0, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": PROMPT},
                      {"role": "user", "content": f"Conversation:\n{convo}\n\nAttached results:\n{attached}{extra}"}])
    return json.loads(r.choices[0].message.content)


async def main(dump_file: Path, domains):
    load_dotenv(ROOT / ".env")
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(8)
    dump = json.loads(dump_file.read_text())
    report = {}
    for d in domains or list(dump):
        sheet = factsheet(d)
        chunks = {c.chunk_id: c.text for c in Retriever(d).chunks}
        key = "grade_sheet" if sheet else "grade"
        fails = [c for c in dump[d]["B prefetch"] if c[key] < 2]
        verdicts = await asyncio.gather(*[check(client, sem, c, chunks, sheet) for c in fails])
        rows = []
        for c, v in zip(fails, verdicts):
            ok = v.get("sufficient") == "yes"
            cause = "retrieval miss" if not ok else ("answer error" if c[key] == 0 else "partial answer")
            rows.append({"id": c["id"], "grade": c[key], "gold_attached": bool(set(c["gold"]) & set(c["attached"])),
                         "sufficient": v.get("sufficient"), "tool": c["tool"], "cause": cause,
                         "why_grade": c["why_sheet" if sheet else "why"], "why_sufficient": v.get("why")})
        report[d] = {"n": len(dump[d]["B prefetch"]), "fails": len(rows),
                     "gold_attached": sum(r["gold_attached"] for r in rows),
                     "causes": dict(Counter(r["cause"] for r in rows)),
                     "tool_used_on_fail": sum(r["tool"] for r in rows), "rows": rows}
        print(d, {k: v for k, v in report[d].items() if k != "rows"}, flush=True)
    (DATA / f"{dump_file.stem}_failures.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), sys.argv[2:]))
