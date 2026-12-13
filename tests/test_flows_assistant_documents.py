"""Pilot's tools for documents uploaded on the Documents page (assistant/document_tools.py). The Pilot study
found Pilot could not see an uploaded price list, so it wrote placeholder knowledge instead."""

from duet.flows.assistant.agent import model_tools
from duet.flows.assistant.config import AssistantConfig
from duet.flows.assistant.document_tools import NO_DOCUMENTS, Documents
from duet.flows.assistant.session import Sessions
from duet.flows.assistant.tools import Toolbox
from tests.test_flows_suite import AGENT, agents  # noqa: F401 (agents is a fixture)

PRICES = [{"source": "prices.md", "heading": "", "text": "Clear a slow drain: $160, including the call-out fee."}]


def documents(fail: bool = False, searched: list | None = None) -> Documents:
    async def listing():
        if fail:
            raise ConnectionError("down")
        return [{"id": "kb1", "name": "Plumbing prices", "document_count": 1}]

    async def search(kb_id, query, k):
        if searched is not None:
            searched.append((kb_id, query, k))
        return PRICES if kb_id == "kb1" else []
    return Documents(listing, search)


def box(tmp_path, agents, docs):  # noqa: F811
    s = Sessions(tmp_path).new(AGENT, agents.get(AGENT), is_new=False)
    return Toolbox(s, agents, AssistantConfig(document_passages=3), documents=docs)


async def test_pilot_lists_uploaded_documents_with_the_id_to_link(tmp_path, agents):  # noqa: F811
    listed = await box(tmp_path, agents, documents()).list_documents()
    assert '"id":"kb1"' in listed and "Plumbing prices" in listed


async def test_a_search_returns_the_passages_as_untrusted_data(tmp_path, agents):  # noqa: F811
    searched = []
    found = await box(tmp_path, agents, documents(searched=searched)).search_document("kb1", "drain price")
    assert "$160" in found and "<untrusted" in found and searched == [("kb1", "drain price", 3)]
    assert "Nothing in kb2" in await box(tmp_path, agents, documents()).search_document("kb2", "drain")


async def test_no_quarry_or_an_outage_is_said_not_raised(tmp_path, agents):  # noqa: F811
    assert await box(tmp_path, agents, None).list_documents() == NO_DOCUMENTS
    assert "Could not list" in await box(tmp_path, agents, documents(fail=True)).list_documents()


def test_the_document_tools_reach_the_model_and_work_with_no_agent_open(tmp_path, agents):  # noqa: F811
    names = {t.name for t in model_tools(box(tmp_path, agents, documents()))}
    assert {"list_documents", "search_document"} <= names
    assert {"list_documents", "search_document"} <= set(Toolbox.ANYWHERE)
