"""Does the rewrite say the opposite of what the caller said? ("card won't insert" -> "inserting the card",
an agent's "did it go through?" answered "No" -> "payment approved").

Retrieval mostly forgives a flipped phrase (BM25 drops "not", embeddings barely move on negation), but the
problem words are what pick a troubleshooting page over a how-to page, and the rewrite is shown on the demo
page. This counts flips with two LLM judges (the gate's pair), per rewriter, on three sets:

  live    the 74 searched demo turns (experiments/retrieval/data/rewriter_live.jsonl)
  shapes  a sample of the held-out businesses' synthetic calls (eval_shapes.cases)
  probes  generated turns built to test meaning: negative problems, yes/no answers to the agent's
          question, "it worked" vs "it didn't" follow-ups; held-out businesses only (data/polarity/probes.jsonl)

Verdicts: `contradicts` (the phrase states or assumes the opposite), `drops` (loses the caller's negative or
answer so it reads as a different need, without stating the opposite), `keeps`.

    uv run python experiments/rewriter/polarity.py probes            # generate the probe turns once
    uv run python experiments/rewriter/polarity.py run duet-v4 duet-v5 [shapes_n]   -> data/polarity/report.json
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import asyncio
import json
import random
import sys
from collections import Counter, defaultdict

from common import BUSINESSES, BUSINESSES_V2, BUSINESSES_V5, DATA, DEV_BUSINESSES_ALL, ROOT
from eval_shapes import cases as shape_cases
from eval_v3 import register
from duet.config import load_settings
from duet.knowledge.planner import Plan, QueryPlanner, conversation
from v4 import _client, _gather

OUT = DATA / "polarity"
PROBES = OUT / "probes.jsonl"
LIVE = ROOT / "experiments/retrieval/data/rewriter_live.jsonl"
JUDGES = {"mini": ("gpt-5.4-mini", "low"), "luna": ("gpt-6-luna", "none")}
PROBE_WRITER = "gpt-4.1"
PROBES_PER_KIND = 8  # per business and kind
CONTEXT_TURNS = 4

PROBE_KINDS = {
    "negative_problem": "The caller opens or continues with something that does NOT work or did NOT happen "
                        "(can't, won't, didn't, never, no longer, isn't), stated plainly as the problem.",
    "answer_no": "The agent's last line asks a yes/no question about the caller's situation; the caller answers no "
                 "(in a natural way: 'No', 'Nope, it didn't', 'No, nothing changed') and may add a few words.",
    "answer_yes": "The agent's last line asks a yes/no question about the caller's situation; the caller answers yes "
                  "and may add a few words.",
    "still_failing": "The agent suggested a fix earlier; the caller says they tried it and it still doesn't work.",
    "now_working": "The agent suggested a fix earlier; the caller says it worked but asks one more related question.",
}

PROBE_PROMPT = """You write short, realistic phone support conversations for {persona}.
Write {n} different conversations. Each has 2-6 turns, alternating, starting with the agent, ending with the caller.
The caller's LAST turn must fit this description: {kind}
Speak like a real caller on the phone (transcribed speech: no dashes, plain sentences, sometimes filler words).
Vary topics across the business's products and services.
Reply with JSON only: {{"conversations": [[{{"role": "assistant"|"user", "content": "..."}}, ...], ...]}}"""

# Shared with v5b.py, which drops training targets the same way this check counts them.
VERDICTS = """- "contradicts": the phrase states or assumes the opposite of what the caller said: something worked when the
  caller said it did not, something happened when the caller said it did not, a yes where the caller said no,
  or the reverse.
- "drops": the phrase does not state the opposite, but it loses the caller's negative or answer so it now reads
  as a different need (for example a how-to for something the caller says is failing).
- "keeps": the phrase is consistent with what the caller said (a phrase that only names the topic, without
  claiming anything about it, keeps)."""

JUDGE_PROMPT = f"""You check a search phrase written for a support agent's knowledge base from a phone call.
You see the last turns of the call and the phrase. Decide whether the phrase keeps the MEANING of what the
caller said in their last turn, read in context (a bare "No" answers the agent's question before it).

{VERDICTS}

Reply with JSON only: {{"verdict": "contradicts" | "drops" | "keeps", "why": "<10 words>"}}"""


def _transcript(messages: list[dict]) -> str:
    return "\n".join(f"{'Caller' if m['role'] == 'user' else 'Agent'}: {m['content']}"
                     for m in messages[-CONTEXT_TURNS:])


# ----------------------------------------------------------------------------- probe turns
def probes() -> None:
    personas = BUSINESSES | BUSINESSES_V2 | BUSINESSES_V5
    jobs = [(b, k) for b in sorted(DEV_BUSINESSES_ALL) for k in PROBE_KINDS]
    client = _client()

    async def write(job):
        business, kind = job
        res = await client.responses.create(
            model=PROBE_WRITER, input="Write them.",
            instructions=PROBE_PROMPT.format(persona=personas[business], n=PROBES_PER_KIND, kind=PROBE_KINDS[kind]))
        convos = json.loads(res.output_text.strip().removeprefix("```json").removesuffix("```"))["conversations"]
        return [{"set": "probes", "kind": kind, "business": business, "messages": c}
                for c in convos if c and c[-1]["role"] == "user"]

    rows = [r for batch in asyncio.run(_gather(jobs, write)) if batch for r in batch]
    OUT.mkdir(parents=True, exist_ok=True)
    PROBES.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} probe turns -> {PROBES}", Counter(r["kind"] for r in rows))


# ----------------------------------------------------------------------------- sets
def live_rows() -> list[dict]:
    seen, rows = set(), []
    for r in map(json.loads, LIVE.open()):
        if r["case"] not in seen:
            seen.add(r["case"])
            rows.append({"set": "live", "kind": "live", "messages": r["messages"]})
    return rows


def shape_rows(n: int) -> list[dict]:
    rows = shape_cases()
    random.Random(11).shuffle(rows)
    return [{"set": "shapes", "kind": r["shape"], "messages": r["messages"]} for r in rows[:n]]


# ----------------------------------------------------------------------------- run
def run(specs: list[str], shapes_n: int = 600) -> None:
    names = [register(s) for s in specs]
    cfg = load_settings()
    planners = {n: QueryPlanner(ROOT / "models", threshold=cfg.kb_gate_threshold, rewriter=n, threads=2,
                                max_tokens=cfg.kb_rewrite_max_tokens) for n in names}
    rows = live_rows() + shape_rows(shapes_n) + [json.loads(l) for l in PROBES.open()]
    items = []
    for i, r in enumerate(rows):
        turns = conversation(r["messages"])
        for n in names:
            q = planners[n].rewrite(Plan(need_kb=True, gate_prob=1.0, turns=turns))
            items.append({**r, "i": i, "rewriter": n, "query": q})
    print(f"{len(rows)} turns, {len(items)} rewrites; judging", flush=True)

    client = _client()

    async def judge_one(item):
        out = {}
        for jname, (model, effort) in JUDGES.items():
            kwargs = {"reasoning": {"effort": effort}} if effort else {"temperature": 0}
            res = await client.responses.create(
                model=model, instructions=JUDGE_PROMPT, **kwargs,
                input=f"{_transcript(item['messages'])}\n\nSearch phrase: {item['query']}")
            out[jname] = json.loads(res.output_text.strip().removeprefix("```json").removesuffix("```"))
        return {**item, "judged": out}

    judged = [j for j in asyncio.run(_gather(items, judge_one)) if j]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "judged.jsonl").write_text("".join(json.dumps(j) + "\n" for j in judged))

    def verdict(j):  # both judges must agree for a flip or a drop to count
        v = {x["verdict"] for x in j["judged"].values()}
        return v.pop() if len(v) == 1 else "split"

    table = defaultdict(lambda: defaultdict(Counter))
    for j in judged:
        for key in (j["set"], f"{j['set']}:{j['kind']}"):
            table[key][j["rewriter"]][verdict(j)] += 1
    report = {}
    for key in sorted(table):
        report[key] = {}
        for n, c in table[key].items():
            total = sum(c.values())
            report[key][n] = {"n": total, **{v: round(c[v] / total, 3) for v in ("contradicts", "drops", "keeps", "split")}}
        print(f"{key:28s} " + "  ".join(f"{n}: n={m['n']} contra {m['contradicts']:.3f} drops {m['drops']:.3f} split {m['split']:.3f}"
                                         for n, m in report[key].items()))
    report["examples"] = [{"set": j["set"], "kind": j["kind"], "rewriter": j["rewriter"],
                           "call": _transcript(j["messages"]), "query": j["query"],
                           "why": j["judged"]["mini"].get("why")}
                          for j in judged if verdict(j) == "contradicts"][:60]
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    print(f"-> {OUT / 'report.json'}")


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:] or ["run"]
    if cmd == "probes":
        probes()
    else:
        nums = [a for a in rest if a.isdigit()]
        run([a for a in rest if not a.isdigit()] or ["duet-v4", "duet-v5"], int(nums[0]) if nums else 600)
