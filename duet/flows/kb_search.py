"""Knowledge looked up per caller turn, instead of the whole knowledge base in the prompt.

An agent picks how it uses its knowledge bases with ``knowledge_lookup`` (flow_config.py):

* ``whole``  (default) every linked knowledge base goes into the prompt as it is. Cached, so a
             78 KB base added no time to first words in testing, but the prompt grows
             with the base and every turn pays for all of it.
* ``search`` each caller turn is looked up in Quarry, the self-hosted retrieval service, and only
             the top pieces go into the prompt, for the bases that have a ``quarry_kb_id``.

The choice is per base (``flow_config.is_searched``): a base from the Knowledge page with no pasted text is
always searched, and pasted text with no Quarry collection always goes in whole.

Before searching, Duet's rewriter (flan-t5-small, ~15-40 ms, DUET_KB_REWRITER) turns the
conversation into a search phrase, with the caller's own words appended (``rewrite+turn``,
Duet's measured best). Duet's gate (MiniLM, ~3 ms, DUET_KB_GATE_*) can skip turns that need no new
lookup, keeping the last one in the prompt. Search, models and budget come from Duet's settings
(duet/config.py), so a voice call, a chat and a simulation search the same way.
Without the models the caller's own words are searched.

The whole lookup has a budget (``DUET_KB_PREFETCH_BUDGET_MS``): a turn never waits longer on it, it
goes ahead with what the call already had. Retrieval must never break a call.
"""

from __future__ import annotations

import asyncio
import functools
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

from loguru import logger

from .flow_config import is_searched

MODES = ("whole", "search")


class Searcher(Protocol):
    async def search(self, kb_id: str, query: str, k: int) -> list[dict]: ...


class Planner(Protocol):
    """Duet's QueryPlanner: gate(messages) -> plan with need_kb and raw; rewrite(plan) -> query."""
    def gate(self, messages: list[dict]): ...
    def rewrite(self, plan) -> str: ...


class DuetSearcher:
    """Searches through Duet's own retrievers (duet/knowledge/quarry.py), one per knowledge base,
    and hands the engine plain hits: {content, similarity, source, chunk_id}."""

    def __init__(self, retriever_for: Callable[[str], object]):
        self.retriever_for = retriever_for

    async def search(self, kb_id: str, query: str, k: int) -> list[dict]:
        chunks = await self.retriever_for(kb_id).search(query, k)
        return [{"content": c.text, "similarity": c.similarity, "source": c.source, "chunk_id": c.chunk_id}
                for c in chunks]


@dataclass(frozen=True)
class Knowledge:
    """What every flow call's lookup shares: the searcher, the planner's models (loaded once per
    process), and the settings. Each call gets its own KbSearch on top (``for_flow``)."""
    searcher: Searcher
    planner: Planner | None
    k: int
    budget_ms: int


@functools.lru_cache(maxsize=1)
def default_knowledge() -> Knowledge | None:
    """Built from Duet's settings (DUET_QUARRY_*, DUET_KB_*), the same ones the server's calls use.
    None when no Quarry is configured. A server that already has a planner should build its own
    Knowledge and pass it in, so the models are not loaded twice."""
    from duet.config import load_settings
    from duet.knowledge.planner import QueryPlanner
    from duet.knowledge.quarry import QuarryRetriever

    settings = load_settings()
    if not settings.quarry_url:
        return None
    retrievers: dict[str, QuarryRetriever] = {}

    def retriever_for(kb_id: str) -> QuarryRetriever:
        if kb_id not in retrievers:
            retrievers[kb_id] = QuarryRetriever(settings.quarry_url, settings.quarry_token, kb_id,
                                                settings.quarry_timeout_s, rerank_thorough=False)
        return retrievers[kb_id]

    planner = None
    if (settings.kb_models_dir / settings.kb_gate_model).is_dir():
        planner = QueryPlanner(settings.kb_models_dir, threshold=settings.kb_gate_threshold,
                               threads=settings.kb_planner_threads, max_tokens=settings.kb_rewrite_max_tokens,
                               rewriter=settings.kb_rewriter, gate=settings.kb_gate_model)
        planner.warm()
    return Knowledge(DuetSearcher(retriever_for), planner, settings.kb_top_k, settings.kb_prefetch_budget_ms)


@dataclass
class Lookup:
    """One turn's lookup, for the call's event log."""
    outcome: str                      # used | skipped | over_budget | failed | no_kb
    query: str = ""
    gate: float | None = None
    hits: list[dict] = field(default_factory=list)
    ms: dict[str, float] = field(default_factory=dict)


class KbSearch:
    """Looks up the caller's turn and keeps the result in ``CallState.found`` for the prompt."""

    def __init__(self, searcher: Searcher, planner: Planner | None, k: int, budget_ms: int):
        self.searcher, self.planner, self.k, self.budget_s = searcher, planner, k, budget_ms / 1000
        self._last: tuple | None = None  # (caller words, knowledge bases) of the last lookup

    async def look_up(self, state, messages: list[dict]) -> Lookup | None:
        """Once per caller turn and set of knowledge bases: called again for the same words, it searches
        only if the call has moved to a step that searches other bases."""
        words = messages[-1]["content"] if messages and messages[-1]["role"] == "user" else ""
        if not words.strip():
            return None
        kb_ids = state.quarry_kbs()
        if (words, tuple(kb_ids)) == self._last:
            return None
        self._last = (words, tuple(kb_ids))
        if not kb_ids:
            return Lookup("no_kb")
        t0 = time.perf_counter()
        stages: dict[str, float] = {}
        try:
            found = await asyncio.wait_for(self._find(messages, kb_ids, stages), self.budget_s)
        except asyncio.TimeoutError:
            logger.warning(f"[KB] over budget ({self.budget_s * 1000:.0f} ms), turn goes ahead without it: {stages}")
            state.found, state.lookup_failed = [], True   # the last turn's pieces would answer the wrong question
            return Lookup("over_budget", ms=stages)
        except Exception as e:  # retrieval must never break a call
            logger.warning(f"[KB] lookup failed: {e}")
            state.found, state.lookup_failed = [], True
            return Lookup("failed", ms=stages)
        state.lookup_failed = False
        found.ms = {**stages, "total": round((time.perf_counter() - t0) * 1000, 1)}
        if found.outcome == "used":
            state.found = found.hits
        return found

    async def _find(self, messages: list[dict], kb_ids: list[str], stages: dict) -> Lookup:
        query, gate = messages[-1]["content"], None
        if self.planner is not None:
            plan = await asyncio.to_thread(self.planner.gate, messages)
            stages.update(plan.timings_ms)
            gate = round(plan.gate_prob, 3)
            if not plan.need_kb:
                return Lookup("skipped", gate=gate)
            rewritten = (await asyncio.to_thread(self.planner.rewrite, plan)).strip() or plan.raw
            stages.update(plan.timings_ms)
            # rewrite+turn: the rewrite finds the area, the caller's own words the specifics (duet/07)
            query = rewritten if plan.raw.lower() in rewritten.lower() else f"{rewritten} {plan.raw}"
        t0 = time.perf_counter()
        per_kb = await asyncio.gather(*(self.searcher.search(kb, query, self.k) for kb in kb_ids))
        stages["search"] = round((time.perf_counter() - t0) * 1000, 1)
        return Lookup("used", query=query, gate=gate, hits=merge(per_kb, self.k))


def merge(per_kb: list[list[dict]], k: int) -> list[dict]:
    """The best k across knowledge bases. Quarry's RRF score only ranks within one response, so
    order by dense similarity, which compares across them; keyword-only hits (no similarity) last."""
    hits = [h for hs in per_kb for h in hs]
    return sorted(hits, key=lambda h: h.get("similarity") if h.get("similarity") is not None else -1.0,
                  reverse=True)[:k]


def for_flow(flow: dict, knowledge: Knowledge | None = None) -> KbSearch | None:
    """The agent's lookup, or None when its knowledge goes into the prompt whole (or no search is set up)."""
    lookup = flow.get("knowledge_lookup", "whole")
    if not any(is_searched(kb, lookup) for kb in flow.get("knowledge_bases") or []):
        return None
    knowledge = knowledge or default_knowledge()
    if knowledge is None:
        logger.warning(f"[KB] {flow['id']} searches its knowledge, but no Quarry is configured (DUET_QUARRY_URL)")
        return None
    return KbSearch(knowledge.searcher, knowledge.planner, knowledge.k, knowledge.budget_ms)
