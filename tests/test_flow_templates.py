"""Templates for new agents (duet/flows/templates.py) and the builder routes that list and copy them."""

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from duet.flows import agents, builder_api, templates
from duet.flows.flow_config import ConfigError

BASE = "/api/flows/builder"


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(builder_api.router)
    return TestClient(app)


def test_every_shipped_template_becomes_a_valid_agent():
    listed = templates.list_templates()
    assert {t["id"] for t in listed if t["order"] == 0} == {"blank", "blank_prompt"}     # from scratch, one per kind
    assert listed[0]["id"] == "blank"
    for t in listed:
        doc = templates.instantiate(t["id"], "new_agent", "New agent")
        assert doc["id"] == "new_agent" and doc["name"] == "New agent" and templates.META not in doc
        agents.load_agent(doc)
        assert t["title"] and t["shape"]["nodes"]


def test_a_template_is_just_a_file_and_a_broken_one_is_refused(tmp_path):
    good = json.loads((templates.TEMPLATES_DIR / "blank.json").read_text())
    good["template"] = {"title": "Zed", "order": 5}
    (tmp_path / "zed.json").write_text(json.dumps(good))
    (tmp_path / "broken.json").write_text(json.dumps({"template": {"title": "Broken"}, "nodes": []}))
    assert [t["id"] for t in templates.list_templates(tmp_path)] == ["zed", "broken"]
    with pytest.raises(ConfigError):
        templates.instantiate("broken", "a", "A", tmp_path)
    with pytest.raises(templates.UnknownTemplate):
        templates.instantiate("../blank", "a", "A", tmp_path)


def test_the_api_lists_templates_and_creates_an_agent_from_one_without_overwriting(flow_agents_in_memory):
    client = _client()
    assert client.get(f"{BASE}/templates").json()["templates"][0]["id"] == "blank"
    r = client.post(f"{BASE}/agents/front_desk/from-template", json={"template": "blank", "name": "Front desk"})
    assert r.status_code == 201 and flow_agents_in_memory.get("front_desk")["name"] == "Front desk"
    assert client.post(f"{BASE}/agents/front_desk/from-template", json={"template": "blank", "name": "X"}).status_code == 409
    assert client.post(f"{BASE}/agents/other/from-template", json={"template": "nope", "name": "X"}).status_code == 404
    assert client.post(f"{BASE}/agents/Bad-Id/from-template", json={"template": "blank", "name": "X"}).status_code == 400


def test_the_agents_list_says_which_agents_are_on_a_website(embed_sites_in_memory):
    embed_sites_in_memory.create("onboarding_guide", key="k1")
    embed_sites_in_memory.create("onboarding_guide", key="k2")
    agents = {a["id"]: a for a in _client().get(f"{BASE}/agents").json()["agents"]}
    assert agents["onboarding_guide"]["websites"] == 2 and agents["paylane_intake"]["websites"] == 0
