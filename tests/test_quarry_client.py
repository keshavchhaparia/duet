"""QuarryRetriever sends `rerank` explicitly: on only for a thorough search, when enabled."""
import json

import httpx
import pytest

from duet.knowledge.quarry import QuarryRetriever


def _retriever(sent, rerank_thorough=True):
    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"hits": [{"chunk_id": 7, "document_id": "d", "content": "c",
                                                   "heading": "H", "meta": {}}]})
    r = QuarryRetriever("http://q", "t", "kb", 1.0, rerank_thorough)
    r._client = httpx.AsyncClient(base_url="http://q", transport=httpx.MockTransport(handler))
    return r


@pytest.mark.parametrize("thorough,enabled,expected", [
    (False, True, False), (True, True, True), (True, False, False)])
async def test_rerank_flag(thorough, enabled, expected):
    sent = []
    chunks = await _retriever(sent, enabled).search("q", 5, thorough=thorough)
    assert sent[0]["rerank"] is expected and sent[0]["k"] == 5
    assert chunks[0].chunk_id == "7" and chunks[0].text == "H\n\nc"


async def test_slow_rerank_falls_back_to_the_fast_search():
    sent = []

    def handler(request):
        body = json.loads(request.content)
        sent.append(body)
        if body["rerank"]:
            raise httpx.ReadTimeout("rerank queued", request=request)
        return httpx.Response(200, json={"hits": [{"chunk_id": 1, "document_id": "d", "content": "fast",
                                                   "heading": None, "meta": {}}]})
    r = QuarryRetriever("http://q", "t", "kb", 1.0, True, 0.1)
    r._client = httpx.AsyncClient(base_url="http://q", transport=httpx.MockTransport(handler))
    chunks = await r.search("q", 5, thorough=True)
    assert [b["rerank"] for b in sent] == [True, False]
    assert chunks[0].text == "fast"
