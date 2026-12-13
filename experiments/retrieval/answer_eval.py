"""Does single-shot prefetch give better or faster ANSWERS than agentic search alone?

hit@3 is a proxy. This runs the agent's real model on each KB-needing voice turn two ways:
  A  agentic only     no knowledge attached; the model may call search_knowledge
                      (executed with the same retriever, then a second LLM call)
  B  prefetch         knowledge from rcd1 rewrite + caller turn attached up front
                      (the Duet default); the tool is still offered
and a judge grades each reply against the gold chunks (2 correct and grounded,
1 partly, 0 wrong/unsupported). Also reported: how often a tool round trip happened,
and LLM wall time per turn (the latency the caller hears before TTS starts).

For KBs written from a fact sheet (gen_factsheet_kb.py) each reply is judged a second time with the
whole fact sheet as extra reference ("sheet" columns), so the grade is against ground truth and not
only against the gold chunks the labeller picked. ANSWER_EVAL_TAG suffixes the output names so a run
on new domains does not overwrite an earlier run's per-case dump.

    PYTHONPATH=.:experiments/retrieval uv run python experiments/retrieval/answer_eval.py [domains...]
"""
import asyncio
import json
import sys
import time

import numpy as np
from dotenv import load_dotenv
from openai import AsyncOpenAI

from domains import DATA, DOMAINS, ROOT, factsheet
from query_eval import Retriever, kbtrigger, load

AGENT_MODEL = "gpt-4.1"   # Duet's DUET_LLM_MODEL default
JUDGE_MODEL = "gpt-4.1"
N_PER_DOMAIN = 60
import os
K = int(os.getenv("ANSWER_EVAL_K", "3"))  # chunks attached in the prefetch variant
REWRITER = os.getenv("ANSWER_EVAL_REWRITER", "duet-v1")
TAG = os.getenv("ANSWER_EVAL_TAG", "")
TOOL = {"type": "function", "function": {
    "name": "search_knowledge",
    "description": "Search the product knowledge base: troubleshooting, error codes, settings, parts, safety, policies.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}
JUDGE = ("You grade a support agent's spoken reply. Reference knowledge is what the product's knowledge base says. "
         "Grade 2 if the reply is correct and consistent with the reference (or correctly asks a needed clarifying "
         "question), 1 if partly right or vague, 0 if it states anything that contradicts the reference or invents "
         "product specifics. Return JSON {\"grade\": 0|1|2, \"why\": \"...\"}.")
JUDGE_SHEET = (" You also get the company's fact sheet: the ground truth the knowledge base was written from. "
               "The reply must agree with it: grade 0 if it contradicts the fact sheet or states product specifics "
               "that are in neither the fact sheet nor the reference.")


def system_prompt(domain):
    """A plain voice-agent prompt. Runs before 2026-12-12 used the retired single-prompt runtime's own
    prompt (profiles/ and duet/prompts/), so their numbers are not directly comparable with new runs."""
    return (f"You are {DOMAINS[domain][1]}. Help callers over a voice call: short spoken replies, one or two "
            "sentences, no lists or markdown. Answer from the knowledge you are given; say so when it doesn't cover "
            "the question.")


def knowledge_msg(chunks):
    from duet.knowledge.prefetch import knowledge_message
    return knowledge_message(chunks)


async def answer(client, system, messages, retr, sem):
    async with sem:
        t0 = time.perf_counter()
        msgs = [{"role": "system", "content": system}] + messages
        r = await client.chat.completions.create(model=AGENT_MODEL, messages=msgs, tools=[TOOL], temperature=0)
        m = r.choices[0].message
        tool_used = bool(m.tool_calls)
        if tool_used:
            msgs.append(m.model_dump(exclude_none=True))
            for call in m.tool_calls:
                q = json.loads(call.function.arguments).get("query", "")
                hits = [{"text": c.text} for c in retr.search_chunks(q)]
                msgs.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps({"results": hits})})
            r = await client.chat.completions.create(model=AGENT_MODEL, messages=msgs, temperature=0)
            m = r.choices[0].message
        return m.content or "", tool_used, (time.perf_counter() - t0) * 1000


async def judge(client, case, reply, by_id, sem, sheet=None):
    async with sem:
        ref = "\n\n".join(by_id[g].text for g in case["gold"])
        convo = "\n".join(f"{'Caller' if x['role'] == 'user' else 'Agent'}: {x['content']}" for x in case["messages"])
        extra = f"\n\nFact sheet (ground truth):\n{sheet}" if sheet else ""
        r = await client.chat.completions.create(
            model=JUDGE_MODEL, temperature=0, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": JUDGE + (JUDGE_SHEET if sheet else "")},
                      {"role": "user", "content": f"Conversation:\n{convo}\n\nReference knowledge:\n{ref}{extra}\n\nAgent reply:\n{reply}"}])
        v = json.loads(r.choices[0].message.content)
        return v["grade"], v.get("why", "")


async def main(domains):
    load_dotenv(ROOT / ".env")
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(12)
    # the production rewriter (duet-v1 by default), so this measures what Duet runs
    from duet.config import load_settings
    from duet.knowledge.planner import Plan, QueryPlanner, conversation
    planner = QueryPlanner(load_settings().kb_models_dir, threshold=0.3, rewriter=REWRITER)
    rewriter = lambda msgs: planner.rewrite(Plan(need_kb=True, gate_prob=1.0, turns=conversation(msgs)))
    out, dump = {}, {}
    for d in domains:
        retr = Retriever(d)
        retr.search_chunks = lambda q, r=retr: [c for c in r.chunks if c.chunk_id in set(r.search(q))]
        by_id = {c.chunk_id: c for c in retr.chunks}
        cases = [c for c in load(d) if c["need_kb"] and c["gen_need_kb"] and c["gold"]][:N_PER_DOMAIN]
        system = system_prompt(d)
        sheet = factsheet(d)
        base = [[{"role": m["role"], "content": m["content"]} for m in c["messages"]] for c in cases]
        prefetched, attached, queries = [], [], []
        for c, msgs in zip(cases, base):
            q = f"{rewriter(c['messages'])} {c['messages'][-1]['content']}"
            chunks = [by_id[i] for i in retr.search(q, K)]
            attached.append([x.chunk_id for x in chunks]); queries.append(q)
            prefetched.append(msgs + [knowledge_msg(chunks)])
        res = {}
        for name, variants in (("A agentic only", base), ("B prefetch", prefetched)):
            rows = await asyncio.gather(*[answer(client, system, m, retr, sem) for m in variants])
            judged = await asyncio.gather(*[judge(client, c, r[0], by_id, sem) for c, r in zip(cases, rows)])
            judged_sheet = (await asyncio.gather(*[judge(client, c, r[0], by_id, sem, sheet) for c, r in zip(cases, rows)])
                            if sheet else [(None, "")] * len(cases))
            grades = [g for g, _ in judged]
            dump.setdefault(d, {})[name] = [
                {"id": c["id"], "shape": c["shape"], "messages": c["messages"], "gold": c["gold"],
                 "attached": attached[i] if name.startswith("B") else None,
                 "query": queries[i] if name.startswith("B") else None,
                 "reply": r[0], "tool": r[1], "llm_ms": round(r[2]), "grade": g, "why": why,
                 "grade_sheet": gs, "why_sheet": why_s}
                for i, (c, r, (g, why), (gs, why_s)) in enumerate(zip(cases, rows, judged, judged_sheet))]
            res[name] = {"correct(2)": round(float(np.mean([g == 2 for g in grades])), 3),
                         "wrong(0)": round(float(np.mean([g == 0 for g in grades])), 3),
                         **({"sheet_correct(2)": round(float(np.mean([g == 2 for g, _ in judged_sheet])), 3),
                             "sheet_wrong(0)": round(float(np.mean([g == 0 for g, _ in judged_sheet])), 3)} if sheet else {}),
                         "tool_rate": round(float(np.mean([r[1] for r in rows])), 3),
                         "llm_ms_p50": round(float(np.percentile([r[2] for r in rows], 50))),
                         "llm_ms_p90": round(float(np.percentile([r[2] for r in rows], 90))), "n": len(cases)}
        out[d] = res
        print(d, json.dumps(res), flush=True)
    (DATA / f"answers_k{K}_{REWRITER}{TAG}.json").write_text(json.dumps(dump, indent=1))
    f = DATA / "query_eval.json"
    allres = json.loads(f.read_text())
    allres.setdefault("answers_by_config", {})[f"k={K},rewriter={REWRITER}{TAG}"] = out
    f.write_text(json.dumps(allres, indent=1))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:] or ["ac", "isp"]))
