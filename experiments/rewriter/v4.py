"""duet-v4 data: summaries of the caller's need, each chosen by whether it finds the right page.

duet-v2 copies a teacher that never checked its queries against a knowledge base. duet-v3's teacher
was told to be short and to write nothing when nothing is new, and on the live demo it dropped the
caller's problem ("every receipt comes out blank" -> "card payments progress"). duet-v4's teacher
always writes (the gate decides whether to search), writes several candidate summaries per turn, and
the one the student learns is the one that retrieves best:

    kb          one help-centre article per training topic (the training businesses have no KB of their
                own), so every synthetic turn has a known right page: data/v4/kb/<business>/<topic_id>.md
    candidates  CANDIDATES summaries per turn from the teacher, for every v1/v2/v3 conversation and every
                synthetic Tillwave call turn gate-v2 would search (data/v4/candidates.jsonl)
    check       synthetic turns: each candidate searched alone in its business's KB with the fixed
                retriever (bge-small + BM25), scored by the rank of the first chunk of the right article.
                Tillwave turns: each candidate searched in the demo guide on a running Duet (SEARCH_URL,
                SEARCH_AUTH), every hit judged by the relevance judge (data/v4/checked.jsonl)
    pairs       the best candidate per turn, ties to the teacher's own first choice (data/v4/pairs.jsonl)

Run 1 (data/v4/run1/) had no rule about the company's name; half its targets started with it ("Brightsmile
Dental patient portal link expired"), and on the synthetic eval guides that alone cost up to 16 points of
hit@3 (dental 0.646, 0.809 with the name removed), because every page of a company's guide carries its name.

The Tillwave calls (experiments/retrieval/relevance_adapt.py) avoid the three demo stories' topics,
so the live demo turns stay a clean test set (experiments/retrieval/rewriter_live.py).

    uv run python experiments/rewriter/v4.py kb|candidates|check|pairs
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from dotenv import load_dotenv
from openai import AsyncOpenAI

from common import BUSINESSES, BUSINESSES_V2, DATA, DATA_V2, DATA_V3, DATA_V4, ROOT, RETRIEVAL

KB = DATA_V4 / "kb"
CANDS = DATA_V4 / "candidates.jsonl"
CHECKED = DATA_V4 / "checked.jsonl"
PAIRS = DATA_V4 / "pairs.jsonl"
CONVOS = [DATA / "convos.jsonl", DATA_V2 / "convos.jsonl", DATA_V3 / "convos.jsonl"]
TILLWAVE_CALLS = RETRIEVAL / "data" / "tillwave_calls.jsonl"
TILLWAVE = "tillwave"
GATE_THRESHOLD = 0.05   # the live default: only turns gate-v2 would search are rewritten in production
CONTEXT_TURNS = 8       # what the planner keeps; the student itself reads the last 6
CANDIDATES = 4
SEARCH_K = 5            # synthetic check: rank of the right article within the top 5
TILLWAVE_K = 3          # Tillwave check: the hits the agent and the demo page get
SEARCH_THREADS = 4      # a turn's candidates are searched at once (the demo service is small: keep it low)
CONCURRENCY = 16
WRITER = "gpt-4.1"                 # the articles, same generator as the conversations
TEACHER = ("gpt-5.4-mini", "low")  # the candidate summaries

ARTICLE_PROMPT = (
    "Write one help-centre article for this company's knowledge base, on the topic given. Markdown: a '# ' title, "
    "then 2 to 4 '## ' sections, 150 to 300 words in all. Use the company's own product, plan and feature names and "
    "every concrete detail in the topic; add plausible specifics a real article would have (steps, what the screen "
    "or app shows, messages, fees, time limits). Write it as documentation, not as a conversation.")

TEACHER_PROMPT_V4 = (
    "You write search queries for a support agent's knowledge base. Summarise what the caller needs on their LAST "
    "turn as a search query, using the whole conversation.\n"
    "Always write a query. If the last turn adds nothing new (thanks, okay, hold on), write the query for what the "
    "conversation is about right now.\n"
    "Rules:\n"
    "- A search phrase, not a sentence, 3 to 12 words.\n"
    "- Name the product or feature and the caller's actual problem or question in concrete terms: the symptom, what "
    "they see on the screen, the error message or code, what they already tried. Never drop the problem the caller "
    "described, even when it was said in an earlier turn.\n"
    "- Resolve pronouns and short answers from the conversation.\n"
    "- No spoken filler or conversational words (yeah, um, so, actually, basically, sorry, the caller, you, how do "
    "I), no greetings.\n"
    "- Keep product, model and part names and error codes exactly. Leave out the company's own name (every page in "
    "its guide is about the company, so it only blurs the search), and names, phone numbers, emails, addresses and "
    "the caller's own order, booking, case or account numbers.\n"
    "- If the caller asks for or accepts a transfer to a person, write \"speak to a human agent\" and the team if "
    "one is named.\n"
    f"Give {CANDIDATES} different queries, best first: 1) your best; 2) in the words a help article on this would "
    "use (its likely title or headings); 3) in the caller's own words for the problem, cleaned up; 4) shorter and "
    "broader.\n"
    'Reply with JSON only: {"queries": ["...", "...", "...", "..."]}')


def _jsonl(path):
    return [json.loads(line) for line in path.open()] if path.exists() else []


def _append(path, rows):
    with path.open("a") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)


async def _gather(items, fn):
    sem = asyncio.Semaphore(CONCURRENCY)

    async def one(x):
        async with sem:
            for _ in range(3):
                try:
                    return await fn(x)
                except Exception as e:
                    print("retry:", type(e).__name__, str(e)[:100], flush=True)

    return await asyncio.gather(*[one(x) for x in items])


def _client():
    load_dotenv(ROOT / ".env")
    return AsyncOpenAI()


# ----------------------------------------------------------------------------- kb
def kb(convos=CONVOS, personas=BUSINESSES | BUSINESSES_V2, folder=KB, prompts=None) -> None:
    """One article per topic. `prompts` maps a business to its own article prompt (default ARTICLE_PROMPT)."""
    prompts = prompts or {}
    topics = {}
    for path in convos:
        for r in map(json.loads, path.open()):
            topics.setdefault(r["topic_id"], (r["business"], r["topic"]))
    todo = [(t, b, text) for t, (b, text) in topics.items() if not (folder / b / f"{t}.md").exists()]
    print(f"{len(topics)} topics, {len(todo)} articles to write", flush=True)
    client = _client()

    async def write(item):
        tid, business, text = item
        res = await client.responses.create(model=WRITER, instructions=prompts.get(business, ARTICLE_PROMPT),
                                            max_output_tokens=900, input=f"Company: {personas[business]}\nTopic: {text}")
        if res.output_text.strip():
            (folder / business).mkdir(parents=True, exist_ok=True)
            (folder / business / f"{tid}.md").write_text(res.output_text.strip() + "\n")

    asyncio.run(_gather(todo, write))


# ----------------------------------------------------------------------------- candidates
def _turns(convos=CONVOS, tillwave_calls=TILLWAVE_CALLS) -> list[dict]:
    """Every training turn: the conversations as they are, plus each Tillwave call turn gate-v2
    would search."""
    rows = [{k: r[k] for k in ("id", "topic_id", "business", "shape", "generator", "messages")}
            for path in convos for r in map(json.loads, path.open())]
    if not tillwave_calls:
        return rows
    from duet.knowledge.planner import QueryPlanner
    gate = QueryPlanner(ROOT / "models", threshold=GATE_THRESHOLD)
    for call in map(json.loads, tillwave_calls.open()):
        for i, m in enumerate(call["messages"]):
            msgs = call["messages"][:i + 1]
            if m["role"] == "user" and i > 0 and gate.gate(msgs).need_kb:
                rows.append({"id": f"tw-{call['id']}-{i}", "topic_id": "", "business": TILLWAVE, "shape": "call",
                             "generator": "gpt-4.1", "messages": msgs[-CONTEXT_TURNS:]})
    return rows


def parse_candidates(text: str) -> list[str]:
    """The teacher's JSON reply as clean, distinct queries, in its order; [] when it is not usable."""
    try:
        queries = json.loads(text.strip().removeprefix("```json").removesuffix("```"))["queries"]
    except (ValueError, KeyError, TypeError):
        return []
    out = []
    for q in queries:
        q = str(q).strip().strip('"').rstrip(".").strip()
        if q and q.lower() not in {o.lower() for o in out}:
            out.append(q)
    return out


def teacher_input(r) -> str:
    """What the teacher reads for one turn: the transcript (v5's instruction variant prepends the agent's
    search instruction)."""
    from query_eval import transcript
    return transcript(r["messages"])


def candidates(turns=None, out=CANDS, prompt=TEACHER_PROMPT_V4, make_input=teacher_input,
               teacher=TEACHER) -> None:
    done = {r["id"] for r in _jsonl(out)}
    todo = [r for r in (turns if turns is not None else _turns()) if r["id"] not in done]
    print(f"{len(todo)} turns to label ({len(done)} done)", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    client = _client()
    fh = out.open("a")

    async def label(r):
        res = await client.responses.create(model=teacher[0], instructions=prompt,
                                            reasoning={"effort": teacher[1]}, max_output_tokens=2000,
                                            input=make_input(r))
        qs = parse_candidates(res.output_text)
        if not qs:
            raise ValueError(f"unusable reply: {res.output_text[:80]!r}")
        fh.write(json.dumps(r | {"candidates": qs}) + "\n")
        fh.flush()

    asyncio.run(_gather(todo, label))
    fh.close()


# ----------------------------------------------------------------------------- check
class ArticleKB:
    """One business's articles behind the fixed retriever of the rewriter evals (query_eval.Retriever)."""

    def __init__(self, folder):
        from query_eval import Retriever
        import query_eval
        query_eval.kb_dir = lambda _: folder  # Retriever reads its KB folder through kb_dir
        self.r = Retriever(folder.name)
        self.sources = [c.source.removesuffix(".md") for c in self.r.chunks]

    def rank(self, query: str, topic_id: str) -> int | None:
        """1-based rank of the first chunk of the topic's own article in the top SEARCH_K, else None."""
        order = np.argsort(-self.r._scores(query))[:SEARCH_K]
        return next((i + 1 for i, c in enumerate(order) if self.sources[c] == topic_id), None)


def _check_synthetic(rows, out=CHECKED, folder=KB) -> None:
    by_business = defaultdict(list)
    for r in rows:
        by_business[r["business"]].append(r)
    for n, (business, group) in enumerate(sorted(by_business.items()), 1):
        index = ArticleKB(folder / business)
        for r in group:
            r["ranks"] = [index.rank(q, r["topic_id"]) for q in r["candidates"]]
        _append(out, group)
        print(f"{n}/{len(by_business)} {business}: {len(group)} turns", flush=True)


def _check_tillwave(rows, out=CHECKED) -> None:
    from concurrent.futures import ThreadPoolExecutor
    import httpx
    from relevance_live import judge
    auth = tuple(os.environ["SEARCH_AUTH"].split(":", 1))
    hits = []  # one judged row per distinct (turn, passage): candidates of one turn share many hits
    seen = {}
    with httpx.Client(auth=auth, timeout=30) as http, ThreadPoolExecutor(SEARCH_THREADS) as pool:
        def search(q):
            for attempt in range(6):  # the small demo service sometimes answers an error under load: back off
                res = http.get(os.environ["SEARCH_URL"], params={"q": q, "k": TILLWAVE_K})
                if res.status_code == 200 and "hits" in res.json():
                    return [h["text"] for h in res.json()["hits"]]
                print("search retry:", res.status_code, res.text[:80], flush=True)
                time.sleep(2 ** attempt)
            raise RuntimeError(f"search failed for {q!r}")

        for r in rows:
            r["hits"] = list(pool.map(search, r["candidates"]))
            for texts in r["hits"]:
                for t in texts:
                    if (r["id"], t) not in seen:
                        seen[(r["id"], t)] = {"messages": r["messages"][-6:], "text": t}
                        hits.append(seen[(r["id"], t)])
    print(f"judging {len(hits)} distinct Tillwave hits", flush=True)
    judge(hits)
    for r in rows:
        r["helps"] = [[seen[(r["id"], t)].get("helps") for t in texts] for texts in r.pop("hits")]
    _append(out, rows)


def check(cands=CANDS, out=CHECKED, folder=KB, only=None) -> None:
    """`only`: "synthetic" (needs the retriever's models) or "tillwave" (API only), so the two can run apart."""
    done = {r["id"] for r in _jsonl(out)}
    rows = [r for r in _jsonl(cands) if r["id"] not in done]
    if only != "tillwave":
        _check_synthetic([r for r in rows if r["business"] != TILLWAVE], out, folder)
    if only != "synthetic" and any(r["business"] == TILLWAVE for r in rows):
        _check_tillwave([r for r in rows if r["business"] == TILLWAVE], out)


# ----------------------------------------------------------------------------- pairs
def score(r) -> list[float]:
    """Per candidate: synthetic, the reciprocal rank of the right article (0 when it is not in the top
    SEARCH_K); Tillwave, the helpful hits weighted by rank (1, 1/2, 1/3)."""
    if "ranks" in r:
        return [1 / k if k else 0.0 for k in r["ranks"]]
    return [sum(1 / (i + 1) for i, h in enumerate(hs) if h) for hs in r["helps"]]


def pairs(checked=CHECKED, out_path=PAIRS, keep=(), second_within=None, clean=None) -> None:
    """`keep`: extra fields of a checked row carried into its pair (v5: the agent's search instruction).
    `second_within` (v5 top-2 variant): also emit the runner-up candidate as a second target for the same turn when
    it found something and scored at least that share of the best. `clean` (v5): a function applied to each checked
    row before picking (removes the company's name from the candidates)."""
    rows, stats = [clean(r) if clean else r for r in _jsonl(checked)], defaultdict(Counter)
    out = []
    for r in rows:
        s = score(r)
        best = int(np.argmax(s))  # argmax returns the first of equal scores: ties go to the teacher's pick
        kind = TILLWAVE if r["business"] == TILLWAVE else "synthetic"
        stats[kind]["turns"] += 1
        stats[kind]["first_score"] += s[0]
        stats[kind]["best_score"] += s[best]
        stats[kind]["changed"] += best != 0
        stats[kind]["none_found"] += max(s) == 0
        stats[kind][f"picked_{best + 1}"] += 1
        out.append({k: r[k] for k in ("id", "business", "shape", "generator", "messages", *keep) if k in r}
                   | {"query": r["candidates"][best], "score": round(s[best], 3)})
        if second_within is not None and len(s) > 1:
            second = sorted(range(len(s)), key=lambda i: (-s[i], i))[1]
            if s[second] > 0 and s[second] >= second_within * s[best]:
                out.append(out[-1] | {"id": f"{r['id']}#2", "query": r["candidates"][second],
                                      "score": round(s[second], 3)})
    out_path.write_text("".join(json.dumps(r) + "\n" for r in out))
    for kind, c in stats.items():
        n = c["turns"]
        print(kind, json.dumps({"turns": n, "teacher_first_score": round(c["first_score"] / n, 3),
                                "best_score": round(c["best_score"] / n, 3), "changed": round(c["changed"] / n, 3),
                                "none_found": round(c["none_found"] / n, 3),
                                **{k: v for k, v in c.items() if k.startswith("picked")}}))
    words = [len(r["query"].split()) for r in out]
    print(f"{len(out)} pairs, {np.mean(words):.1f} words per query (p95 {np.percentile(words, 95):.0f})")


if __name__ == "__main__":
    {"kb": kb, "candidates": candidates, "check": check, "pairs": pairs}[sys.argv[1]]()
