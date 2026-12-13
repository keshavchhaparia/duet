"""Pilot's tools for the documents the person uploaded on the Documents page (Quarry collections).

    list_documents    every uploaded document collection: id, name, files, whether it is ready
    search_document   the passages one collection returns for a query, as a conversation would find them

An agent links a collection by its id: a knowledge base ``{id, title, quarry_kb_id}`` with no text, searched
during each conversation. Without these tools Pilot could not see what was uploaded, so it wrote placeholder
knowledge instead (found by the Pilot study, experiments/pilot-study/LOG.md).

A mixin of ``Toolbox`` (tools.py): it needs ``self.documents`` (a ``Documents`` source, or None when no Quarry
is configured) and ``self.config`` (document_passages).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from .ops import compact

NO_DOCUMENTS = "Uploaded documents are not available here (no Quarry is configured)."


@dataclass(frozen=True)
class Documents:
    """Where uploaded documents come from: ``list()`` -> [{id, name, ...}], ``search(id, query, k)`` ->
    [{source, heading, text}]. Built from Duet's settings in the server; tests pass their own."""
    list: Callable[[], Awaitable[list[dict]]]
    search: Callable[[str, str, int], Awaitable[list[dict]]]


def quarry_documents() -> Documents | None:
    """The Documents page's collections, from Duet's Quarry settings (DUET_QUARRY_*). None with no Quarry."""
    import httpx

    from duet.config import load_settings
    from duet.knowledge.quarry import QuarryRetriever

    settings = load_settings()
    if not settings.quarry_url:
        return None
    headers = {"Authorization": f"Bearer {settings.quarry_token}"}

    async def collections() -> list[dict]:
        async with httpx.AsyncClient(base_url=settings.quarry_url.rstrip("/"), timeout=settings.quarry_timeout_s,
                                     headers=headers) as client:
            r = await client.get("/v1/collections", params={"limit": 200})
            r.raise_for_status()
            return r.json()

    async def search(kb_id: str, query: str, k: int) -> list[dict]:
        retriever = QuarryRetriever(settings.quarry_url, settings.quarry_token, kb_id, settings.quarry_timeout_s,
                                    rerank_thorough=False)
        return [{"source": c.source, "heading": c.heading, "text": c.text} for c in await retriever.search(query, k)]

    return Documents(collections, search)


class DocumentTools:
    DOCUMENT_TOOLS = ("list_documents", "search_document")

    async def list_documents(self) -> str:
        """The documents the person uploaded on the Documents page, each a collection: id, name and how many
        files. To let the agent answer from one, link it: a knowledge base {id, title, quarry_kb_id: <the
        collection id>} with no text, listed in the agent's knowledge_base_ids. Read what it says with
        search_document before writing instructions or tests that depend on it."""
        if self.documents is None:
            return NO_DOCUMENTS
        try:
            found = await self.documents.list()
        except Exception as e:   # an outage is reported, not raised: the turn carries on
            return f"Could not list the documents: {type(e).__name__}: {e}"
        if not found:
            return "No documents have been uploaded yet."
        return compact([{"id": c.get("id"), "name": c.get("name"), "files": c.get("document_count")} for c in found])

    async def search_document(self, collection_id: str, query: str) -> str:
        """The passages one uploaded collection returns for a query: what a conversation would find when a
        caller asks this. Use it to learn the facts (prices, hours, policies) before writing the agent's
        instructions and tests."""
        from .tools import untrusted

        if self.documents is None:
            return NO_DOCUMENTS
        try:
            hits = await self.documents.search(collection_id, query, self.config.document_passages)
        except Exception as e:
            return f"Could not search {collection_id}: {type(e).__name__}: {e}"
        if not hits:
            return f"Nothing in {collection_id} matches that. Try other words."
        text = "\n\n".join(f"[{h.get('source', '')}] {h.get('text', '')}" for h in hits)
        return untrusted(f"document {collection_id}", text)
