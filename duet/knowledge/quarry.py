"""Quarry as Duet's retriever: same `Retriever` seam as the in-process HybridRetriever.

Quarry only retrieves (it never rewrites); Duet decides what to ask (planner.py).
Figures come back in each hit's `meta.figures` when the index was parsed with
`docling-figures`; they are passed through as chunk images.
"""
from __future__ import annotations

import httpx
from loguru import logger

from duet.knowledge.chunking import Chunk


class QuarryRetriever:
    def __init__(self, base_url: str, token: str, kb_id: str, timeout_s: float, rerank_thorough: bool = True,
                 rerank_timeout_s: float = 2.5):
        self._client = httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout_s,
                                         headers={"Authorization": f"Bearer {token}"})
        self._kb_id = kb_id
        self._rerank_thorough = rerank_thorough
        self._rerank_timeout_s = rerank_timeout_s

    async def search(self, query: str, k: int, *, thorough: bool = False) -> list[Chunk]:
        if thorough and self._rerank_thorough:
            try:
                return await self._retrieve(query, k, rerank=True, timeout=self._rerank_timeout_s)
            except httpx.TimeoutException:
                # The rerank is CPU-bound and queues under load (seen in a live call). A fast
                # answer beats "I can't reach the knowledge base".
                logger.warning(f"[KB] reranked search over {self._rerank_timeout_s}s, falling back to the fast search")
        return await self._retrieve(query, k, rerank=False)

    async def _retrieve(self, query: str, k: int, *, rerank: bool, timeout: float | None = None) -> list[Chunk]:
        # rerank is always sent explicitly: an index configured to rerank by default would
        # otherwise blow the prefetch budget (~1.4 s on CPU against 400 ms).
        kwargs = {"timeout": timeout} if timeout else {}
        r = await self._client.post("/v1/retrieve", json={
            "kb_id": self._kb_id, "query": query, "k": k, "rerank": rerank}, **kwargs)
        r.raise_for_status()
        return [_chunk(h) for h in r.json()["hits"]]

    async def figure(self, path: str) -> bytes:
        """Fetch a figure for the page (Quarry routes need the token; the browser has none)."""
        r = await self._client.get(path)
        r.raise_for_status()
        return r.content

    async def aclose(self) -> None:
        await self._client.aclose()


def _chunk(hit: dict) -> Chunk:
    meta = hit.get("meta") or {}
    heading = hit.get("heading") or ""
    text = f"{heading}\n\n{hit['content']}" if heading else hit["content"]
    figures = [{"id": f"q-{hit['document_id']}-{f['n']}", "description": f.get("description", ""),
                "url": f["url"]} for f in meta.get("figures", [])]
    return Chunk(chunk_id=str(hit["chunk_id"]), source=meta.get("filename", hit["document_id"]),
                 heading=heading, text=text, figures=figures, similarity=hit.get("similarity"))
