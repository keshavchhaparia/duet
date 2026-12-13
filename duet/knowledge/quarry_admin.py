"""Knowledge bases: Quarry collections, managed through Quarry's API (the flows Knowledge page uses it).

Duet keeps no copy of the documents; an agent stores only the collection id. Quarry reads, splits, embeds and
indexes the files; it does not call back, so Duet polls it. Uploading files starts Quarry's parse jobs; once every file is parsed,
``index_when_parsed`` builds an index with Duet's default config and activates it, so
retrieval by ``kb_id`` (duet/knowledge/quarry.py) picks it up with no change on our side.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import httpx
from loguru import logger

PARSING = ("pending", "queued", "parsing", "running")


class QuarryAdmin:
    def __init__(self, client: httpx.AsyncClient, *, index_config: dict, poll_s: float, parse_wait_s: float):
        self._http = client
        self._index_config = index_config
        self._poll_s = poll_s
        self._parse_wait_s = parse_wait_s
        self._building: set[str] = set()  # collections waiting on parses to build an index

    async def _json(self, method: str, path: str, **kwargs):
        r = await self._http.request(method, path, **kwargs)
        r.raise_for_status()
        return r.json()

    async def list(self) -> list[dict]:
        return await self._json("GET", "/v1/collections", params={"limit": 200})

    async def create(self, name: str) -> dict:
        return await self._json("POST", "/v1/collections", json={"name": name})

    async def detail(self, kb_id: str) -> dict:
        collection, documents, indexes = await asyncio.gather(
            self._json("GET", f"/v1/collections/{kb_id}"),
            self._json("GET", f"/v1/collections/{kb_id}/documents"),
            self._json("GET", f"/v1/collections/{kb_id}/indexes"))
        return {**collection, "documents": documents, "indexes": indexes,
                "state": knowledge_state(documents, indexes, waiting=kb_id in self._building)}

    async def summary(self, kb_id: str) -> dict:
        """What a knowledge base's card shows: its state, how many files and of which kinds, and how many
        passages the index in use holds."""
        kb = await self.detail(kb_id)
        active = next((i for i in kb["indexes"] if i.get("is_active")), None)
        kinds = sorted({Path(d.get("filename") or "").suffix.lstrip(".").lower() for d in kb["documents"]} - {""})
        return {"state": kb["state"], "files": len(kb["documents"]), "kinds": kinds,
                "passages": active["chunk_count"] if active else 0}

    async def upload(self, kb_id: str, files: list[tuple[str, bytes, str]]) -> list[dict]:
        docs = await self._json("POST", f"/v1/collections/{kb_id}/documents",
                                files=[("files", f) for f in files], timeout=120)
        self.index_when_parsed(kb_id)
        return docs

    async def build_index(self, kb_id: str) -> dict:
        return await self._json("POST", f"/v1/collections/{kb_id}/indexes", json={
            "name": f"duet {time.strftime('%Y-%m-%d %H:%M')}", "config": self._index_config,
            "activate_when_ready": True})

    def index_when_parsed(self, kb_id: str) -> None:
        """In the background: wait until no file is still parsing, then build and activate an index."""
        if kb_id in self._building:
            return  # the build already queued will see these files too
        self._building.add(kb_id)

        async def run():
            try:
                deadline = time.monotonic() + self._parse_wait_s
                while time.monotonic() < deadline:
                    docs = await self._json("GET", f"/v1/collections/{kb_id}/documents")
                    if not any(d["parse_status"] in PARSING for d in docs):
                        break
                    await asyncio.sleep(self._poll_s)
                index = await self.build_index(kb_id)
                logger.info(f"[KB] index {index['id']} building for knowledge base {kb_id}")
            except Exception as e:  # shows as "Not indexed" on the Knowledge page, with a button to retry
                logger.warning(f"[KB] auto-index for {kb_id} failed: {type(e).__name__}: {e}")
            finally:
                self._building.discard(kb_id)

        asyncio.create_task(run())


def _count(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def knowledge_state(documents: list[dict], indexes: list[dict], *, waiting: bool = False) -> dict:
    """One line for the Knowledge page: is this knowledge base searchable, and with which files?"""
    parsing = [d for d in documents if d["parse_status"] in PARSING]
    failed = [d for d in documents if d["parse_status"] == "failed"]
    ready_docs = [d for d in documents if d["parse_status"] == "ready"]
    active = next((i for i in indexes if i.get("is_active")), None)
    building = [i for i in indexes if i["status"] not in ("ready", "failed")]
    if not documents:
        return {"code": "empty", "label": "No files yet"}
    if parsing:
        return {"code": "parsing", "label": f"Reading {_count(len(parsing), 'file')}"}
    if building or waiting:
        return {"code": "indexing", "label": "Indexing"}
    if active and active["document_count"] >= len(ready_docs):
        label = f"Ready: {_count(active['document_count'], 'file')}, {_count(active['chunk_count'], 'passage')}"
        return {"code": "ready", "label": label + (f", {len(failed)} failed" if failed else "")}
    if active:
        return {"code": "stale", "label": "New files not indexed yet"}
    return {"code": "unindexed", "label": "Not indexed"}
