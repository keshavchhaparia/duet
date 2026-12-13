"""Knowledge search: embeddings + keywords, fused with Reciprocal Rank Fusion.

Same shape as Quarry (dense + keyword arms, weighted RRF, top k), small enough
to run in process. ``Retriever`` is the seam: a Quarry HTTP client can replace
``HybridRetriever`` without touching the agent.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from duet.knowledge.chunking import Chunk, chunk_markdown

RRF_K = 60  # standard RRF constant; dampens the gap between rank 1 and rank 2
TOKEN = re.compile(r"[a-z0-9]+")


class Retriever(Protocol):
    # thorough: the agent's own deliberate search, which can wait for a slower, better
    # ranking (Quarry's cross-encoder rerank). The automatic per-turn lookup never asks.
    async def search(self, query: str, k: int, *, thorough: bool = False) -> list[Chunk]: ...


class Embedder(Protocol):
    async def embed(self, texts: list[str]) -> np.ndarray: ...


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder: Embedder, dense_weight: float):
        self._chunks = chunks
        self._vectors = _normalize(vectors)
        self._bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
        self._embedder = embedder
        self._w = dense_weight

    @classmethod
    async def build(cls, kb_dir: Path, embedder: Embedder, *, chunk_words: int, dense_weight: float) -> "HybridRetriever":
        chunks = [c for doc in sorted(kb_dir.glob("*.md"))
                  for c in chunk_markdown(doc.name, doc.read_text(), chunk_words)]
        if not chunks:
            raise ValueError(f"no knowledge found in {kb_dir}")
        vectors = await embedder.embed([c.text for c in chunks])
        return cls(chunks, vectors, embedder, dense_weight)

    async def search(self, query: str, k: int, *, thorough: bool = False) -> list[Chunk]:
        dense = self._vectors @ _normalize(await self._embedder.embed([query]))[0]
        keyword = self._bm25.get_scores(tokenize(query))
        fused = self._w * _rrf(dense) + (1 - self._w) * _rrf(keyword)
        return [self._chunks[i] for i in np.argsort(-fused)[:k]]


def fuse(result_lists: list[list[Chunk]], k: int) -> list[Chunk]:
    """Multi-query fusion: RRF over several ranked lists (e.g. raw turn + rewrite)."""
    if len(result_lists) == 1:
        return result_lists[0][:k]
    score: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for results in result_lists:
        for rank, c in enumerate(results, start=1):
            score[c.chunk_id] = score.get(c.chunk_id, 0.0) + 1.0 / (RRF_K + rank)
            by_id.setdefault(c.chunk_id, c)
    return [by_id[i] for i in sorted(score, key=score.get, reverse=True)[:k]]


def _rrf(scores: np.ndarray) -> np.ndarray:
    """1 / (RRF_K + rank), rank starting at 1."""
    ranks = np.empty(len(scores))
    ranks[np.argsort(-scores)] = np.arange(1, len(scores) + 1)
    return 1.0 / (RRF_K + ranks)


def _normalize(m: np.ndarray) -> np.ndarray:
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-12, None)


class LocalEmbedder:
    """fastembed ONNX model on CPU: no network in the voice turn (~10 ms per query for bge-small)."""

    def __init__(self, model: str, threads: int = 2):
        from fastembed import TextEmbedding
        # Capped: by default ONNX Runtime takes every core and starves the rewriter and audio.
        self._model = TextEmbedding(model, threads=threads)

    async def embed(self, texts: list[str]) -> np.ndarray:
        return np.array(list(self._model.embed(texts)), dtype=np.float32)


def make_embedder(spec: str, client_factory, cache_file: Path) -> Embedder:
    """`openai:<model>` uses the API; anything else is a local fastembed model name."""
    if spec.startswith("openai:"):
        return OpenAIEmbedder(client_factory(), spec.removeprefix("openai:"), cache_file)
    return LocalEmbedder(spec)


class OpenAIEmbedder:
    """OpenAI embeddings with an on-disk cache, so restarts don't re-embed the KB."""

    def __init__(self, client, model: str, cache_file: Path):
        self._client = client
        self._model = model
        self._cache_file = cache_file
        self._cache: dict[str, list[float]] = json.loads(cache_file.read_text()) if cache_file.exists() else {}

    async def embed(self, texts: list[str]) -> np.ndarray:
        keys = [hashlib.sha256(f"{self._model}\n{t}".encode()).hexdigest() for t in texts]
        missing = [(k, t) for k, t in zip(keys, texts) if k not in self._cache]
        if missing:
            resp = await self._client.embeddings.create(model=self._model, input=[t for _, t in missing])
            for (key, _), item in zip(missing, resp.data):
                self._cache[key] = item.embedding
            if len(texts) > 1:  # KB builds are worth caching; single queries are not
                self._cache_file.parent.mkdir(parents=True, exist_ok=True)
                self._cache_file.write_text(json.dumps(self._cache))
        return np.array([self._cache[k] for k in keys], dtype=np.float32)
