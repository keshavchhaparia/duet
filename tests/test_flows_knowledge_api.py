"""Knowledge bases for flow agents: the Knowledge page's API over Quarry (mocked), and how a flow links one."""

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from duet.flows import flow_config, knowledge_api
from duet.knowledge.quarry_admin import QuarryAdmin

BASE = "/api/flows/knowledge"
AGENT = "bright_smile_dental_mm"


def _client(quarry_handler=None) -> TestClient:
    app = FastAPI()
    app.include_router(knowledge_api.router)
    app.state.quarry_admin = None
    if quarry_handler:
        http = httpx.AsyncClient(base_url="http://quarry", transport=httpx.MockTransport(quarry_handler))
        app.state.quarry_admin = QuarryAdmin(http, index_config={}, poll_s=0.01, parse_wait_s=1)
    return TestClient(app)


def _link(store, quarry_id: str) -> None:
    doc = store.get(AGENT)
    doc["knowledge_bases"] = [{"id": "clinic_info", "title": "Clinic info", "text": "", "quarry_kb_id": quarry_id}]
    doc["knowledge_lookup"] = "search"
    store.save(AGENT, doc, "linked a knowledge base")


def test_without_quarry_the_list_says_it_is_off_and_the_rest_answer_503():
    client = _client()
    assert client.get(BASE).json() == {"enabled": False, "kbs": []}
    assert client.post(BASE, json={"name": "Clinic"}).status_code == 503
    assert client.get(f"{BASE}/kb-1").status_code == 503


def test_the_list_shows_which_flow_agents_link_each_knowledge_base(flow_agents_in_memory):
    _link(flow_agents_in_memory, "kb-1")
    client = _client(lambda r: httpx.Response(200, json=[{"id": "kb-1", "name": "Clinic"}, {"id": "kb-2", "name": "Other"}]))
    body = client.get(BASE).json()
    assert body["enabled"] is True
    by_id = {kb["id"]: kb["agents"] for kb in body["kbs"]}
    assert [a["id"] for a in by_id["kb-1"]] == [AGENT] and by_id["kb-2"] == []


def test_detail_carries_files_indexes_state_and_users(flow_agents_in_memory):
    _link(flow_agents_in_memory, "kb-1")

    def quarry(r):
        path = r.url.path
        if path.endswith("/documents"):
            return httpx.Response(200, json=[{"filename": "faq.md", "parse_status": "ready", "byte_size": 10}])
        if path.endswith("/indexes"):
            return httpx.Response(200, json=[{"status": "ready", "is_active": True, "document_count": 1, "chunk_count": 4}])
        return httpx.Response(200, json={"id": "kb-1", "name": "Clinic"})
    kb = _client(quarry).get(f"{BASE}/kb-1").json()
    assert kb["state"]["code"] == "ready" and kb["agents"][0]["id"] == AGENT and kb["documents"][0]["filename"] == "faq.md"


def test_quarry_errors_pass_through_and_an_outage_is_a_502():
    clash = _client(lambda r: httpx.Response(409, json={"detail": "collection 'clinic' already exists"}))
    r = clash.post(BASE, json={"name": "Clinic"})
    assert r.status_code == 409 and "already exists" in r.json()["detail"]

    def down(r):
        raise httpx.ConnectError("refused")
    assert _client(down).post(BASE, json={"name": "Clinic"}).status_code == 502


def _dental():
    return flow_config.load_flow(flow_config.agent_path(AGENT))


def test_a_flow_can_link_a_quarry_knowledge_base_without_pasting_text():
    flow = _dental()
    flow["knowledge_bases"] = [{"id": "clinic_info", "title": "Clinic info", "text": "", "quarry_kb_id": "kb-1"}]
    flow["knowledge_lookup"] = "search"
    assert not [e for e in flow_config.validate(flow) if "knowledge" in e]


def test_a_base_needs_text_or_a_quarry_collection_and_pasted_text_can_sit_beside_a_linked_base():
    flow = _dental()
    flow["knowledge_lookup"] = "whole"
    flow["knowledge_bases"] = [{"id": "clinic_info", "title": "Clinic info", "text": ""}]
    assert any("text or a quarry_kb_id" in e for e in flow_config.validate(flow))
    flow["knowledge_bases"] = [{"id": "clinic_info", "title": "Clinic info", "text": "Open 9 to 5."},
                               {"id": "handbook", "title": "Handbook", "text": "", "quarry_kb_id": "kb-1"}]
    assert not [e for e in flow_config.validate(flow) if "knowledge" in e]


def test_each_base_is_searched_or_put_whole_on_its_own():
    text, linked = {"text": "Open 9 to 5."}, {"text": "", "quarry_kb_id": "kb-1"}
    both = {"text": "Open 9 to 5.", "quarry_kb_id": "kb-1"}
    assert not flow_config.is_searched(text, "search")
    assert flow_config.is_searched(linked, "whole")
    assert flow_config.is_searched(both, "search") and not flow_config.is_searched(both, "whole")


class _FakeRetriever:
    async def search(self, query, k):
        from duet.knowledge.chunking import Chunk
        return [Chunk(chunk_id="c1", source="guide.pdf", heading="BAD READ", text=f"steps for {query}")][:k]


def test_search_returns_the_passages_and_the_server_time():
    from types import SimpleNamespace
    client = _client()
    client.app.state.runtime = SimpleNamespace(retriever_for=lambda kb_id: _FakeRetriever() if kb_id == "kb1" else None)
    body = client.get(f"{BASE}/kb1/search", params={"q": "bad read", "k": 3}).json()
    assert body["hits"][0]["heading"] == "BAD READ" and body["ms"] >= 0
    assert client.get(f"{BASE}/none/search", params={"q": "x"}).status_code == 503
    assert client.get(f"{BASE}/kb1/search").status_code == 422


def test_the_prompt_carries_pasted_text_whole_and_the_lookup_for_a_linked_base():
    from duet.flows.graph import CallState, knowledge_text
    flow = _dental()
    flow["knowledge_lookup"] = "whole"
    flow["knowledge_bases"] = [{"id": "clinic_info", "title": "Clinic info", "text": "Open 9 to 5."},
                               {"id": "handbook", "title": "Handbook", "text": "", "quarry_kb_id": "kb-1"}]
    flow["knowledge_base_ids"] = ["clinic_info", "handbook"]
    st = CallState(flow, node=flow["start_node_id"], channel="voice")
    st.found = [{"content": "Free parking behind the building."}]
    text = knowledge_text(st)
    assert "Open 9 to 5." in text and "Free parking behind the building." in text


def test_each_card_in_the_list_carries_its_state_kinds_and_passages_and_one_bad_base_does_not_break_it(flow_agents_in_memory):
    def quarry(r):
        path = r.url.path
        if path == "/v1/collections":
            return httpx.Response(200, json=[{"id": "kb-1", "name": "Clinic"}, {"id": "kb-2", "name": "Broken"}])
        if "kb-2" in path:
            return httpx.Response(500, json={"detail": "boom"})
        if path.endswith("/documents"):
            return httpx.Response(200, json=[{"filename": "faq.md", "parse_status": "ready"},
                                             {"filename": "Prices.PDF", "parse_status": "ready"}])
        if path.endswith("/indexes"):
            return httpx.Response(200, json=[{"status": "ready", "is_active": True, "document_count": 2, "chunk_count": 9}])
        return httpx.Response(200, json={"id": "kb-1", "name": "Clinic"})
    kbs = {kb["id"]: kb for kb in _client(quarry).get(BASE).json()["kbs"]}
    assert kbs["kb-1"]["state"]["code"] == "ready" and kbs["kb-1"]["files"] == 2
    assert kbs["kb-1"]["kinds"] == ["md", "pdf"] and kbs["kb-1"]["passages"] == 9
    assert kbs["kb-2"]["name"] == "Broken" and "state" not in kbs["kb-2"]
