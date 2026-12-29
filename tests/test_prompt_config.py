"""A prompt agent's document (duet/flows/prompt_config.py): its defaults, the one step it compiles to, and advice when
something is missing."""

import copy

import pytest

from duet.flows import agents
from duet.flows.flow_config import ConfigError, load_flow

SMALL = {"kind": "prompt", "id": "shop", "name": "Shop", "prompt": "You answer for a shop."}
TOOL = {"id": "find", "description": "Finds a thing.", "url": "https://shop.example/find", "parameters": {"name": "its name"}}


def errors(**changes):
    return agents.errors({**SMALL, **changes})


def test_a_name_and_a_prompt_are_enough():
    agent = agents.load_agent(SMALL)
    assert agent["kind"] == "prompt" and [e["id"] for e in agent["endings"]] == ["end_call"]
    assert agent["start_speaker"] == "user"     # no first message: the person speaks first
    assert agents.load_agent({**SMALL, "first_message": "Hi"})["start_speaker"] == "agent"


def test_it_reads_as_a_flow_of_one_step():
    agent = agents.load_agent({**SMALL, "tools": [{**TOOL, "response_variables": {"price": "p"}}],
                               "details": [{"id": "who", "description": "their name"}],
                               "knowledge_bases": [{"id": "faq", "title": "FAQ", "text": "Open nine to five."}],
                               "tests": [{"id": "t", "caller": "x", "facts": {"mood": "calm"},
                                          "expect": {"outcome": "end_call", "values": {"who": "Ana", "price": "3"}}}]})
    assert [(n["id"], n["type"]) for n in agent["nodes"]] == [("main", "conversation"), ("end_call", "end")]
    assert agent["nodes"][0]["collects"] == ["who"] and agent["nodes"][0]["tools"] == ["find"]
    assert [v["id"] for v in agent["variables"]] == ["who", "price", "mood"]
    assert agent["knowledge_base_ids"] == ["faq"] and agent["global_prompt"] == SMALL["prompt"]
    load_flow({k: v for k, v in agent.items() if k != "kind"})      # a valid flow, for everything that reads one


def test_loading_a_loaded_agent_changes_nothing():
    raw = {**SMALL, "tools": [TOOL], "endings": [{"id": "bye", "when": "done", "say": "Bye."}]}
    before = copy.deepcopy(raw)
    once = agents.load_agent(raw)
    assert agents.load_agent(once) == once and raw == before


@pytest.mark.parametrize("changes, advice", [
    ({"name": " "}, "Give the agent a name."),
    ({"prompt": ""}, "Write a prompt"),
    ({"endings": [{"id": "bye", "when": "", "say": ""}]}, "say when the agent should use it"),
    ({"endings": [{"id": "bye", "when": "x", "say": "Bye", "type": "transfer"}]}, "say where the conversation goes"),
    ({"endings": [{"id": "bye", "when": "x", "say": "Bye", "type": "pause"}]}, "either ends the conversation"),
    ({"endings": [{"id": "find", "when": "x", "say": "Bye"}], "tools": [TOOL]}, "already called 'find'"),
    ({"tools": [TOOL, TOOL]}, "already called 'find'"),
    ({"tools": [{**TOOL, "id": "record_details"}]}, "a name Duet uses itself"),
    ({"tools": [{**TOOL, "id": "Find It"}]}, "small letters"),
    ({"tools": [{**TOOL, "parameters": {"order number": "x"}}]}, "like order_number"),
    ({"tools": [{**TOOL, "question": "Find {{thing}}?"}]}, "{{thing}}"),
    ({"tools": [{**TOOL, "ask_first": "Find it?"}]}, "true or false"),
    ({"tools": [{**TOOL, "changes": "yes"}]}, "true or false"),
    ({"tools": [{**TOOL, "url": "shop"}]}, "url must start with"),            # the flow's own check
    ({"details": [{"id": "who"}]}, "describe it"),
    ({"details": [{"id": "who", "description": "x", "type": "enum"}]}, "list the choices"),
    ({"details": [{"id": "price", "description": "x"}], "tools": [{**TOOL, "response_variables": {"price": "p"}}]}, "already fills this in"),
    ({"tests": [{"id": "t", "expect": {"outcome": "nope"}}]}, "which ending it should reach (end_call)"),
    ({"tests": [{"id": "t", "expect": {"outcome": "end_call", "values": {"who": "Ana"}}}]}, "nothing records"),
    ({"tools": "find"}, "tools must be a list"),
    ({"tool_rounds": 0}, "tool_rounds must be"),
])
def test_mistakes_read_as_advice(changes, advice):
    found = errors(**changes)
    assert any(advice in e for e in found), found
    assert not any("node" in e or "edge" in e for e in found)
    with pytest.raises(ConfigError):
        agents.load_agent({**SMALL, **changes})


def test_an_agent_with_no_kind_is_a_flow_and_an_unknown_kind_is_named():
    assert agents.kind_of({"nodes": []}) == "flow"
    assert "must be one of flow, prompt" in agents.errors({"kind": "form"})[0]


def test_a_draft_with_mistakes_can_still_be_shown():
    draft = agents.filled({"kind": "prompt", "id": "x", "endings": [{}], "tools": [{}], "details": [{}]})
    assert len(draft["nodes"]) == 2
