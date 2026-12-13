"""Knowledge bases for flow agents: the Knowledge page's API over Quarry.

    GET    /api/flows/knowledge                {enabled, kbs: [Quarry collections, with the agents using each]}
    POST   /api/flows/knowledge                {name}: a new, empty knowledge base
    GET    /api/flows/knowledge/{id}           files, indexes and a one-line state
    POST   /api/flows/knowledge/{id}/files     multipart "files": upload; the index builds once they are read
    POST   /api/flows/knowledge/{id}/index     build and switch to a fresh index now
    GET    /api/flows/knowledge/{id}/search    ?q=&k=: the passages a query finds, the way a conversation searches

Quarry does the reading, splitting, embedding and indexing (duet/knowledge/quarry_admin.py). An agent links a
knowledge base by its id (``quarry_kb_id`` in the flow's ``knowledge_bases``) and searches it during a
conversation. With no Quarry configured the list says so (enabled: false) and the other routes answer 503.
"""

from __future__ import annotations

import asyncio
import time

import httpx
from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from loguru import logger
from pydantic import BaseModel, Field

from .builder_api import get_store
from .store import AgentStore

router = APIRouter(prefix="/api/flows/knowledge", tags=["flows-knowledge"])

SEARCH_K_MAX = 20


class NewKnowledgeBase(BaseModel):
    name: str = Field(min_length=1, max_length=200)


def _admin(request: Request):
    admin = getattr(request.app.state, "quarry_admin", None)
    if admin is None:
        raise HTTPException(503, "Knowledge bases need Quarry: set DUET_QUARRY_URL and DUET_QUARRY_TOKEN")
    return admin


async def _quarry(call):
    """Quarry's own errors (404, 409) pass through as they are; an outage is a 502."""
    try:
        return await call
    except httpx.HTTPStatusError as e:
        detail = e.response.json().get("detail") if "json" in e.response.headers.get("content-type", "") else None
        raise HTTPException(e.response.status_code, detail or "Quarry refused the request")
    except httpx.HTTPError as e:
        logger.warning(f"[KB] Quarry could not be reached: {type(e).__name__}: {e}")
        raise HTTPException(502, "Quarry could not be reached")


def agents_using(store: AgentStore) -> dict[str, list[dict]]:
    """Quarry collection id -> the flow agents that link it."""
    used: dict[str, list[dict]] = {}
    for a in store.list():
        for kb in store.get(a["id"]).get("knowledge_bases") or []:
            if kb.get("quarry_kb_id"):
                used.setdefault(kb["quarry_kb_id"], []).append({"id": a["id"], "name": a["name"]})
    return used


@router.get("")
async def list_kbs(request: Request, store: AgentStore = Depends(get_store)):
    if getattr(request.app.state, "quarry_admin", None) is None:
        return {"enabled": False, "kbs": []}
    admin = _admin(request)
    kbs = await _quarry(admin.list())
    # Each card's state and counts, fetched together. One base Quarry cannot describe shows without them
    # rather than failing the whole page.
    summaries = await asyncio.gather(*(admin.summary(kb["id"]) for kb in kbs), return_exceptions=True)
    used = agents_using(store)
    return {"enabled": True, "kbs": [{**kb, **(sm if isinstance(sm, dict) else {}), "agents": used.get(kb["id"], [])}
                                     for kb, sm in zip(kbs, summaries)]}


@router.post("", status_code=201)
async def create_kb(body: NewKnowledgeBase, request: Request):
    return await _quarry(_admin(request).create(body.name.strip()))


@router.get("/{kb_id}")
async def get_kb(kb_id: str, request: Request, store: AgentStore = Depends(get_store)):
    kb = await _quarry(_admin(request).detail(kb_id))
    return {**kb, "agents": agents_using(store).get(kb_id, [])}


@router.post("/{kb_id}/files", status_code=202)
async def upload_files(kb_id: str, request: Request, files: list[UploadFile] = File(...)):
    admin = _admin(request)
    blobs = [(f.filename or "upload.bin", await f.read(), f.content_type or "application/octet-stream") for f in files]
    return await _quarry(admin.upload(kb_id, blobs))


@router.post("/{kb_id}/index", status_code=202)
async def rebuild_index(kb_id: str, request: Request):
    return await _quarry(_admin(request).build_index(kb_id))


@router.get("/{kb_id}/search")
async def search_kb(kb_id: str, request: Request, q: str = Query(..., min_length=1), k: int = Query(5, ge=1, le=SEARCH_K_MAX)):
    retriever = request.app.state.runtime.retriever_for(kb_id)
    if retriever is None:
        raise HTTPException(503, "Knowledge search is not configured (DUET_QUARRY_URL)")
    started = time.perf_counter()
    chunks = await _quarry(retriever.search(q, k))
    return {"ms": round((time.perf_counter() - started) * 1000, 1),
            "hits": [{"source": c.source, "heading": c.heading, "text": c.text} for c in chunks]}
