"""A function or code node's failure_edge: where the call goes when the system call failed."""
import asyncio
import json

import pytest

from duet.flows.conversation import FlowConversation
from duet.flows.flow_config import ConfigError, load_flow, resolve
from duet.flows.graph import CallState
from duet.flows.mocks import mock_tool

AGENT = "bright_smile_dental_mm"


def _at_check_slots(result: dict) -> CallState:
    st = CallState(load_flow(resolve(AGENT)), node="check_slots", channel="chat")
    st.tool_results.append({"tool": "check_availability", "args": {}, "result": result})
    return st


def test_a_failed_call_takes_the_failure_edge_and_a_good_one_does_not():
    st = _at_check_slots({"error": "HTTPStatusError: 503"})
    assert st.after_run(st.cur()) == "system_down"
    # Nothing came back but the call worked: the usual edges decide (no slots: the day is full).
    st = _at_check_slots({"slots": []})
    assert st.after_run(st.cur()) == "day_full"


def test_without_a_failure_edge_a_failure_takes_the_usual_way_out():
    raw = json.loads(resolve(AGENT).read_text())
    raw["nodes"] = [n for n in raw["nodes"] if n["id"] != "system_down"]
    for n in raw["nodes"]:
        n.pop("failure_edge", None)
    st = CallState(load_flow(raw), node="check_slots", channel="chat")
    st.tool_results.append({"tool": "check_availability", "args": {}, "result": {"error": "Timeout"}})
    assert st.after_run(st.cur()) == "day_full"


def test_failure_edges_are_checked():
    raw = json.loads(resolve(AGENT).read_text())
    nodes = {n["id"]: n for n in raw["nodes"]}
    nodes["greet"]["failure_edge"] = {"to": "front_desk"}
    nodes["book"]["failure_edge"] = {"to": "nowhere"}
    with pytest.raises(ConfigError) as e:
        load_flow(raw)
    text = "; ".join(e.value.errors)
    assert "node greet: only a function or code node can have a failure_edge" in text
    assert "node book: edge failure: 'to' must name a node" in text
    nodes["greet"].pop("failure_edge")
    nodes["book"]["failure_edge"] = {"to": ""}   # the builder's open row: not connected
    assert load_flow(raw)["nodes"][[n["id"] for n in raw["nodes"]].index("book")]["failure_edge"] is None


def test_a_conversation_whose_booking_check_fails_says_the_system_is_down():
    replies = ["[go get_name] Sure. Your full name?",
               "[set caller_name=Maria Gonzalez; go lookup_patient] Thanks, Maria.",
               "[] Found you. What kind of visit, and which day?",
               "[set visit_type=cleaning; set preferred_day=Tuesday; go check_slots] Let me look.",
               "[] Sorry, our booking system isn't answering right now, so I couldn't check Tuesday."]
    calls = []

    def model(system, messages, m):
        calls.append(system)
        reply = replies.pop(0)

        async def gen():
            yield reply
        return gen()

    async def tool(t, args):   # the schedule is down; everything else answers from the agent's mocks
        return {"error": "HTTPStatusError: 503"} if t["id"] == "check_availability" else await mock_tool(t, args)

    async def said(pieces):
        return "".join([p async for p in pieces])

    conv = FlowConversation(load_flow(resolve(AGENT)), "chat", stream=model, tool=tool)
    asyncio.run(said(conv.start()))
    for text in ["I'd like to book", "Maria Gonzalez", "A cleaning on Tuesday"]:
        asyncio.run(said(conv.send(text)))
    assert conv.state.node == "system_down"
    assert "# The step you are in: Booking system down" in calls[-1]
    assert "# The last system call failed" in calls[-1]
