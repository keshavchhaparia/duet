"""The flow builder's store (duet/flows/store.py): save, versions, revert, seeding, the optional mirror."""

import json

import pytest

from duet.flows.flow_config import AGENTS_DIR
from duet.flows.store import SqliteAgentStore, UnknownAgent, UnknownVersion, connect, open_store

DOC = {"id": "front_desk", "name": "Front desk", "global_prompt": "Be kind.", "nodes": []}


@pytest.fixture
def store():
    return SqliteAgentStore(connect(":memory:"))


def test_a_save_is_the_current_document_and_its_first_version(store):
    v = store.save("front_desk", DOC, "created")
    assert store.get("front_desk") == DOC
    assert store.exists("front_desk")
    assert [x["id"] for x in store.versions("front_desk")] == [v]
    assert store.versions("front_desk")[0] | {"saved_at": None} == {"id": v, "saved_at": None, "note": "created", "current": True}
    assert store.list() == [{"id": "front_desk", "name": "Front desk", "kind": "flow", "channels": ["voice"], "screen": False,
                             "nodes": len(DOC.get("nodes", [])), "tests": len(DOC.get("tests", [])),
                             "knowledge_bases": 0, "tools": 0, "about": "Be kind.", "shape": {"nodes": [], "links": [], "start": None},
                             "updated_at": store.list()[0]["updated_at"]}]


def test_the_list_draws_each_flow_small_and_sums_up_its_prompt():
    from duet.flows.store import first_sentence, flow_shape
    doc = {"nodes": [{"id": "a", "type": "conversation", "position": {"x": 0, "y": 10},
                      "edges": [{"id": "e", "to": "b", "condition": {"type": "prompt", "prompt": "done"}}]},
                     {"id": "b", "type": "end", "position": {"x": 300, "y": 10}}]}
    assert flow_shape(doc) == {"nodes": [["conversation", 0, 10], ["end", 300, 10]], "links": [[0, 1]], "start": None}
    assert flow_shape(doc | {"start_node_id": "b"})["start"] == 1
    assert first_sentence("## Role\nYou are **Ava**, the receptionist. You book visits.") == "You are Ava, the receptionist."
    assert first_sentence("") == ""


def test_the_list_counts_nodes_and_tests_for_the_agents_page(store):
    doc = DOC | {"channels": ["voice", "chat"], "screen": True,
                 "nodes": [{"id": "a"}, {"id": "b"}], "tests": [{"name": "t"}]}
    store.save("front_desk", doc, "created")
    [row] = store.list()
    assert (row["channels"], row["screen"], row["nodes"], row["tests"]) == (["voice", "chat"], True, 2, 1)


def test_every_save_is_kept_newest_first(store):
    v1 = store.save("front_desk", DOC, "one")
    v2 = store.save("front_desk", {**DOC, "name": "Reception"}, "two")
    assert [x["id"] for x in store.versions("front_desk")] == [v2, v1]
    assert store.get("front_desk")["name"] == "Reception"
    assert store.version("front_desk", v1)["name"] == "Front desk"


def test_revert_saves_the_old_document_again_as_a_new_version(store):
    v1 = store.save("front_desk", DOC, "one")
    store.save("front_desk", {**DOC, "name": "Reception"}, "two")
    v3 = store.revert("front_desk", v1)
    assert v3 > v1
    assert store.get("front_desk")["name"] == "Front desk"
    versions = store.versions("front_desk")
    assert versions[0]["note"] == f"reverted to version {v1}" and versions[0]["current"]
    assert len(versions) == 3   # the revert can itself be undone


def test_unknown_agents_and_versions_say_so(store):
    with pytest.raises(UnknownAgent):
        store.get("nobody")
    with pytest.raises(UnknownAgent):
        store.versions("nobody")
    store.save("front_desk", DOC, "one")
    with pytest.raises(UnknownVersion):
        store.version("front_desk", 999)
    other = store.save("other", {**DOC, "id": "other"}, "x")
    with pytest.raises(UnknownVersion):   # a version of another agent is not this agent's
        store.revert("front_desk", other)


def test_a_bad_id_is_refused(store):
    with pytest.raises(ValueError):
        store.save("../etc", DOC, "x")


def test_seeding_imports_agent_files_once_and_never_overwrites_edits(tmp_path):
    folder = tmp_path / "agents"
    folder.mkdir()
    (folder / "front_desk.json").write_text(json.dumps(DOC))
    (folder / "mismatch.json").write_text(json.dumps({**DOC, "id": "something_else"}))
    (folder / "broken.json").write_text("{not json")
    (folder / "Bad-Name.json").write_text(json.dumps(DOC))
    store = SqliteAgentStore(connect(":memory:"))
    assert store.seed(folder) == ["front_desk"]
    assert store.versions("front_desk")[0]["note"] == "imported from front_desk.json"
    store.save("front_desk", {**DOC, "name": "Edited"}, "edited")
    assert store.seed(folder) == []
    assert store.get("front_desk")["name"] == "Edited"


def test_the_repo_agents_seed_cleanly(tmp_path):
    store = open_store(tmp_path / "flows.db", seed_from=AGENTS_DIR)
    ids = {a["id"] for a in store.list()}
    assert "bright_smile_dental_mm" in ids
    reopened = open_store(tmp_path / "flows.db", seed_from=AGENTS_DIR)   # the file persists across opens
    assert {a["id"] for a in reopened.list()} == ids
    assert all(len(reopened.versions(i)) == 1 for i in ids)


def test_mirror_writes_each_save_as_a_file(tmp_path):
    store = SqliteAgentStore(connect(":memory:"), mirror_dir=tmp_path / "mirror")
    store.save("front_desk", DOC, "x")
    assert json.loads((tmp_path / "mirror" / "front_desk.json").read_text()) == DOC


def test_what_the_builder_saves_is_what_chat_and_calls_load(flow_agents_in_memory):
    import pytest
    from duet.flows.store import load_agent
    doc = flow_agents_in_memory.get("bright_smile_dental_mm")
    doc["name"] = "Edited in the builder"
    flow_agents_in_memory.save("bright_smile_dental_mm", doc, "rename")
    assert load_agent("bright_smile_dental_mm")["name"] == "Edited in the builder"
    with pytest.raises(LookupError):
        load_agent("../etc/passwd")
