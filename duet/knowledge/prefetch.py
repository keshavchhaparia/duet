"""Single-shot retrieval: knowledge in the context before the LLM answers, no extra LLM call.

Sits between the user aggregator and the LLM. When a turn reaches the LLM (spoken, typed
or a photo), it plans the query (gate, rewrite; planner.py), retrieves, and puts the
chunks into the context as one `[Knowledge for this turn]` message, replacing the
previous turn's, so the context does not grow with every lookup.

Hard budget (`kb_prefetch_budget_ms`): if planning + retrieval is not done in time, the
turn goes ahead without it and the agent still has `search_knowledge` (agentic RAG) for
when it decides it needs more. Voice must never wait seconds on retrieval.

Which query goes to the retriever (`rewrite_mode`):
    raw      the caller's turn as spoken
    rewrite       the standalone rewrite only
    rewrite+turn  the rewrite with the caller's own words appended (default). Best local
                  option over 4 domains (hit@3 0.751 vs 0.740), and it keeps the caller's
                  words in the query when the rewrite drifts toward the agent's last turn
    fuse          raw and rewrite searched separately and RRF-fused (the raw search runs
                  while the rewrite is computed). Measured WORSE (0.662): most KB turns
                  depend on context, and the raw ranking drags the good one down.

Model inference runs in a worker thread so audio frames keep flowing.
"""
from __future__ import annotations

import asyncio
import time

from loguru import logger

from pipecat.frames.frames import Frame, LLMContextFrame, UserStartedSpeakingFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from duet.knowledge.chunking import Chunk
from duet.knowledge.planner import QueryPlanner
from duet.knowledge.retriever import Retriever, fuse

KNOWLEDGE_TAG = "[Knowledge for this turn]"
REWRITE_MODES = ("raw", "rewrite", "rewrite+turn", "fuse")


def knowledge_message(chunks: list[Chunk]) -> dict:
    parts = [KNOWLEDGE_TAG,
             "Retrieved automatically for the caller's latest turn, by a fast search that is sometimes wrong. "
             "If it directly answers what the caller asked, use it. If it does not, or only partly, call "
             "search_knowledge with a precise query before answering; never fill the gap from general knowledge. "
             "Images listed under a result can be sent with send_image."]
    for c in chunks:
        images = [*(f"{i}" for i in c.image_ids), *(f"{f['id']} ({f['description'][:80]})" for f in c.figures)]
        parts.append(f"--- {c.source}\n{c.text}" + (f"\nImages: {', '.join(images)}" if images else ""))
    return {"role": "user", "content": "\n\n".join(parts)}


def _is_knowledge(m) -> bool:
    return isinstance(m, dict) and isinstance(m.get("content"), str) and m["content"].startswith(KNOWLEDGE_TAG)


class KnowledgePrefetch(FrameProcessor):
    def __init__(self, planner: QueryPlanner, retriever: Retriever, *, k: int, budget_ms: int,
                 rewrite_mode: str, on_chunks=None, report=None, relevance=None, **kwargs):
        super().__init__(**kwargs)
        if rewrite_mode not in REWRITE_MODES:
            raise ValueError(f"rewrite_mode must be one of {REWRITE_MODES}")
        self._mode = rewrite_mode
        self._planner = planner
        self._retriever = retriever
        self._k = k
        self._budget_s = budget_ms / 1000
        self._on_chunks = on_chunks  # e.g. remember figures the agent may send
        self._report = report or (lambda event: None)  # each lookup's outcome, for a live view
        self._relevance = relevance  # RelevanceScorer: scores hits for the live view only
        self._warming: asyncio.Task | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, UserStartedSpeakingFrame):
            self._warm()
        if isinstance(frame, LLMContextFrame) and direction == FrameDirection.DOWNSTREAM:
            await self._prefetch(frame.context)
        await self.push_frame(frame, direction)

    def _warm(self) -> None:
        """Wake the local models and the retriever while the caller is still talking.

        Live calls showed every stage 2-3x slower on the first turn after an idle gap
        (rewrite 40 -> 100-350 ms), enough to miss the budget. The caller speaks for a
        few seconds before the turn ends, which is plenty of time to warm everything.
        """
        if self._warming and not self._warming.done():
            return

        async def warm():
            try:
                await asyncio.gather(asyncio.to_thread(self._planner.warm), self._retriever.search("warm up", 1))
            except Exception as e:  # warming is best effort
                logger.debug(f"[KB] warm-up failed: {e}")

        self._warming = asyncio.create_task(warm())

    async def _prefetch(self, context) -> None:
        messages = context.get_messages()
        if not messages or not _from_caller(messages[-1]):
            return  # a tool result or a note: not a new caller turn
        t0 = time.perf_counter()
        stages: dict = {}  # filled as each stage finishes, so an overrun says where the time went
        try:
            chunks, plan = await asyncio.wait_for(self._lookup(messages, stages), self._budget_s)
        except asyncio.TimeoutError:
            logger.warning(f"[KB] prefetch over budget ({self._budget_s * 1000:.0f} ms), turn goes ahead "
                           f"without it; finished stages {stages}")
            self._report(lookup_event("over_budget", stages, self._budget_s * 1000))
            return
        except Exception as e:  # retrieval must never break a call
            logger.warning(f"[KB] prefetch failed: {e}")
            self._report(lookup_event("failed", stages, (time.perf_counter() - t0) * 1000))
            return
        total = (time.perf_counter() - t0) * 1000
        if not plan.need_kb:
            # Keep the previous turn's knowledge. On real calls the gate skips 26-38% of
            # turns that do need the KB, mostly short answers inside a workflow ("No." to
            # "have you had a quote?"), and the last lookup is usually still the right one:
            # gold attached on 43% -> 61% of info turns at the same lookup rate.
            logger.info(f"[KB] gate={plan.gate_prob:.2f} skipped, previous knowledge kept {plan.timings_ms}")
            self._report(lookup_event("skipped", plan.timings_ms, total, gate=plan.gate_prob))
            return
        kept = [m for m in messages if not _is_knowledge(m)]
        if chunks:
            kept.append(knowledge_message(chunks))
            if self._on_chunks:
                self._on_chunks(chunks)
        context.set_messages(kept)
        logger.info(f"[KB] gate={plan.gate_prob:.2f} queries={plan.queries} "
                    f"hits={[c.chunk_id for c in chunks]} {plan.timings_ms} total={total:.0f}ms")
        event = lookup_event("used", plan.timings_ms, total, gate=plan.gate_prob, queries=plan.queries,
                             heard=plan.raw, rewrite=plan.rewrite, chunks=chunks)
        if self._relevance and chunks:
            # After the knowledge is in the context and off the reply's path: the agent starts
            # answering while the hits are scored for the live view.
            asyncio.create_task(self._report_scored(event, plan.turns, chunks))
        else:
            self._report(event)

    async def _report_scored(self, event: dict, turns: list[dict], chunks: list[Chunk]) -> None:
        try:
            scores = await asyncio.to_thread(self._relevance.score, turns, [c.text for c in chunks])
            for hit, s in zip(event["hits"], scores):
                hit["relevance"] = s
        except Exception as e:  # display only: never let it cost the lookup event
            logger.warning(f"[KB] relevance scoring failed: {e}")
        self._report(event)

    async def _lookup(self, messages, stages: dict):
        plan = await asyncio.to_thread(self._planner.gate, messages)
        stages.update(plan.timings_ms)
        if not plan.need_kb:
            return [], plan
        if self._mode == "raw":
            plan.queries = [plan.raw]
            return await self._timed_search(plan.raw, plan, stages), plan
        raw_search = asyncio.create_task(self._retriever.search(plan.raw, self._k)) if self._mode == "fuse" else None
        rewritten = await asyncio.to_thread(self._planner.rewrite, plan)
        stages.update(plan.timings_ms)
        if not rewritten.strip():
            # The gate decides whether to search; an empty rewrite (duet-v3 can write none) only
            # means the rewriter had nothing to add, so search the caller's own words. On live
            # demo calls duet-v3 wrote no query for confident turns such as the opening problem.
            rewritten = plan.raw
        plan.rewrite = rewritten
        if self._mode == "rewrite+turn" and plan.raw.lower() not in rewritten.lower():
            rewritten = f"{rewritten} {plan.raw}"
        plan.queries = [plan.raw, rewritten] if raw_search else [rewritten]
        if raw_search and rewritten.strip().lower() == plan.raw.strip().lower():
            return await raw_search, plan
        results = await self._timed_search(rewritten, plan, stages)
        return (fuse([await raw_search, results], self._k) if raw_search else results), plan

    async def _timed_search(self, query: str, plan, stages: dict):
        t0 = time.perf_counter()
        results = await self._retriever.search(query, self._k)
        plan.timings_ms["search"] = stages["search"] = round((time.perf_counter() - t0) * 1000, 1)
        return results


def lookup_event(outcome: str, timings: dict, total_ms: float, *, gate: float | None = None,
                 queries: list[str] = (), heard: str = "", rewrite: str = "", chunks: list[Chunk] = ()) -> dict:
    """One prefetch, as the live log shows it: what was asked, what came back, how long it took.
    `heard` is the caller's turn and `rewrite` the rewriter's phrase on its own, so the demo page
    can show one becoming the other; `queries` is what was actually searched (often both joined)."""
    return {"type": "retrieval", "outcome": outcome, "gate": gate, "queries": list(queries),
            "heard": heard, "rewrite": rewrite,
            "timings_ms": dict(timings), "total_ms": round(total_ms),
            "hits": [{"source": c.source, "heading": c.heading, "text": c.text,
                      "figures": [f["id"] for f in c.figures], "similarity": c.similarity} for c in chunks]}


def _from_caller(message) -> bool:
    if not isinstance(message, dict) or message.get("role") != "user":
        return False
    content = message.get("content")
    text = content if isinstance(content, str) else " ".join(
        p.get("text", "") for p in content if isinstance(p, dict)) if isinstance(content, list) else ""
    return not text.startswith(("[Note:", KNOWLEDGE_TAG))
