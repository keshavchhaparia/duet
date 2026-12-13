"""Label each training conversation with the teacher's standalone search query.

    uv run python experiments/rewriter/teacher.py          # duet-v1 labels -> data/pairs.jsonl
    uv run python experiments/rewriter/teacher.py --v2     # duet-v2 labels -> data/v2/pairs.jsonl
    uv run python experiments/rewriter/teacher.py --v3     # duet-v3 labels -> data/v3/pairs.jsonl

Teacher: gpt-5.4-mini, reasoning effort none, with the transcript format query_eval.py scores.
v1 used exactly LLM_REWRITE_PROMPT ("llm-mini", hit@3 0.816 over the 4 domains): distilling the
very rewriter we want to match keeps the target honest.

v2 adds rules for what real calls showed: a plain intent for transfers,
the agent's question as the topic of a short answer, the need (not the ramble) of a long turn, and
identifiers kept exactly (model, part, serial, order and account numbers, error codes: a KB may
document them or their formats). The caller's own name is dropped, since a KB never matches it. v2
relabels the OLD conversations too, so the student learns one consistent target style.

v3 asks for what a search box wants: a short phrase (topic + need, about 2-8 words), not a sentence.
The demo page showed v2 queries running on ("callback for serial number and replacement terminal for
CASE-, and whether the team will contact you within 4 business hours, including"), being cut at the
token cap, and turning a goodbye into a search. So v3 drops the caller's own record numbers (a KB never
holds them, and a cut-off one is noise), keeps codes a KB could document, and writes NONE (stored as
an empty query) when the turn needs no search. It relabels the v1 and v2 conversations plus the
no-search and contrast turns from gen_data_v3.py.

Output: {id, business, shape, generator, messages, query} per line; resumable.
"""
from __future__ import annotations

import argparse
import asyncio
import json

from dotenv import load_dotenv
from openai import AsyncOpenAI

from common import DATA, DATA_V2, DATA_V3, NO_SEARCH, ROOT
from query_eval import LLM_REWRITE_PROMPT, LLM_SMALL, transcript

CONCURRENCY = 16

TEACHER_PROMPT_V2 = (
    "Rewrite the caller's LAST turn as one standalone search query for the company's knowledge base, resolving "
    "pronouns and short answers from the conversation.\n"
    "Rules:\n"
    "- Keep product and plan names and every identifier the caller gives exactly: model, part, device and serial "
    "numbers, order, booking, ticket and account numbers, error codes.\n"
    "- Leave out the caller's own name and conversational filler.\n"
    "- If the caller asks for, or agrees to, being transferred or connected to a person or team, output "
    "\"speak to a human agent\", followed by the team or reason only if the conversation names it.\n"
    "- If the caller's turn is a short answer (yes, no, a number, a place, a time) to the agent's question, write "
    "the topic of the agent's question together with the answer.\n"
    "- If the caller only gives a detail the agent asked for, write the topic of the step the agent is on, with "
    "the detail if it is an identifier.\n"
    "- If the turn is long or rambling, keep only what the caller needs, in plain words. Fix obvious "
    "speech-recognition errors.\n"
    "Output only the query.")

TEACHER_PROMPT_V3 = (
    "Write the search query a support agent would type into the company's knowledge base to answer the caller's "
    "LAST turn, resolving pronouns and short answers from the conversation.\n"
    f"First: if the caller's last turn asks nothing and gives no answer the agent needs (thanks, goodbye, okay or "
    f"got it, a comment or small talk, asking the agent to wait or hold on or repeat, telling the agent to go on or "
    f"carry on, 'next', 'I'm with you', an apology for interrupting, or only filler and agreement), write exactly "
    f"{NO_SEARCH}. "
    "A goodbye that repeats back what happens next, or mentions a reference number, is still "
    f"{NO_SEARCH}. Only when the turn also asks something new, write the query for that.\n"
    "Otherwise follow these rules:\n"
    "- A short search phrase, usually 3 to 10 words: the product or feature and the specific need. When the turn "
    "depends on earlier turns, carry over what the search needs from them: the product, the symptom or error "
    "message, what was already tried. Not a sentence: no 'the "
    "caller', 'you', 'whether', 'how do I', greetings. No spoken filler or apology words ever: 'yeah', 'um', 'uh', "
    "'like', 'actually', 'basically', 'so', 'sorry', 'I mean', 'you know'. Never end on a dangling word ('and', 'for', "
    "'including').\n"
    "- Keep product, plan and feature names, model and part numbers and error codes exactly.\n"
    "- Leave out details that only identify the caller or their own record: names, phone numbers, emails, "
    "addresses, and order, booking, case, ticket, reference and account numbers.\n"
    "- If the caller asks for, or agrees to, being transferred or connected to a person or team, write "
    "\"speak to a human agent\", followed by the team only if the conversation names it.\n"
    "- If the caller's turn is a short answer (yes, no, a number, a place, a time) to the agent's question, or only "
    "gives a detail the agent asked for, write the topic of the agent's question or of the step the agent is on.\n"
    "- If the turn is long or rambling, keep only the main need, in plain words. Fix obvious speech-recognition "
    "errors.\n"
    "Output only the query.")

VERSIONS = {  # version -> (prompt, conversation files, output folder)
    "v1": (LLM_REWRITE_PROMPT, [DATA / "convos.jsonl"], DATA),
    "v2": (TEACHER_PROMPT_V2, [DATA / "convos.jsonl", DATA_V2 / "convos.jsonl"], DATA_V2),
    "v3": (TEACHER_PROMPT_V3, [DATA / "convos.jsonl", DATA_V2 / "convos.jsonl", DATA_V3 / "convos.jsonl"], DATA_V3),
}


def clean_label(text: str) -> str | None:
    """The teacher's reply as a training target: unquoted, no closing full stop, NONE -> "".
    None for an empty reply, which is a failed call, not a no-search label."""
    q = text.strip().strip('"').strip().rstrip(".").strip()
    if not q:
        return None
    return "" if q.upper() == NO_SEARCH else q


async def main(version: str):
    load_dotenv(ROOT / ".env")
    client = AsyncOpenAI()
    prompt, sources, folder = VERSIONS[version]
    out = folder / "pairs.jsonl"
    done = {json.loads(line)["id"] for line in out.open()} if out.exists() else set()
    rows = [r for src in sources for r in map(json.loads, src.open()) if r["id"] not in done]
    print(f"{len(rows)} to label ({len(done)} done)", flush=True)
    sem = asyncio.Semaphore(CONCURRENCY)
    fh = out.open("a")

    async def one(r):
        async with sem:
            for _ in range(3):
                try:
                    res = await client.responses.create(model=LLM_SMALL, instructions=prompt,
                                                        reasoning={"effort": "none"},
                                                        input=transcript(r["messages"]), max_output_tokens=60)
                    q = res.output_text.strip().strip('"') if version != "v3" else clean_label(res.output_text)
                    break
                except Exception as e:
                    print("retry:", type(e).__name__, str(e)[:100], flush=True)
            else:
                return
        if q or (version == "v3" and q is not None):  # v3: an empty query is the no-search label
            fh.write(json.dumps({k: r[k] for k in ("id", "business", "shape", "generator", "messages")} | {"query": q}) + "\n")
            fh.flush()

    await asyncio.gather(*[one(r) for r in rows])
    fh.close()
    print(f"done: {sum(1 for _ in out.open())} pairs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", action="store_true")
    ap.add_argument("--v3", action="store_true")
    a = ap.parse_args()
    asyncio.run(main("v3" if a.v3 else "v2" if a.v2 else "v1"))
