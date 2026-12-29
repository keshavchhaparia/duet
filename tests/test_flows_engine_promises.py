"""Engine promises that had no direct test (2026-12-16): logic-split and extract steps pick the next step by
themselves, values known at the start are settled, "wrong VAR" clears a value so it is asked again, and a changed
detail an earlier step owns sends the call back to that step. The model's replies are scripted, as in
test_flows_engine_gaps.py, so each promise is checked exactly and costs nothing to run."""

import asyncio

from duet.flows.conversation import FlowConversation
from duet.flows.flow_config import load_flow
from duet.flows.graph import CallState


def _eq(to: str, var: str, op: str, value: str = "") -> dict:
    rule = [var, op, value] if value else [var, op]
    return {"to": to, "condition": {"type": "equation", "match": "all", "rules": [rule]}}


def _conv(nid: str, collects: list[str], **edges) -> dict:
    return {"id": nid, "type": "conversation", "name": nid, "instruction": {"type": "prompt", "text": f"Step {nid}."},
            "collects": collects, **edges}


def _end(nid: str) -> dict:
    return {"id": nid, "type": "end", "name": nid, "say": f"Ending at {nid}.", "say_type": "line"}


def _var(vid: str, **over) -> dict:
    return {"id": vid, "description": f"The caller's {vid}.", "type": "text", "question": f"Your {vid}?",
            "confirm": False, **over}


def _flow(nodes: list[dict], variables: list[dict], start: str) -> dict:
    return {"id": "promises", "name": "Promises", "global_prompt": "You help callers.", "start_node_id": start,
            "tools": [], "knowledge_bases": [], "knowledge_base_ids": [], "channels": ["voice"],
            "variables": variables, "nodes": nodes}


def _run(flow: dict, replies: list[str], caller: list[str], given: dict | None = None) -> FlowConversation:
    def model(system, messages, m):
        reply = replies.pop(0) if replies else "[] Okay."

        async def gen():
            yield reply
        return gen()

    async def said(pieces):
        return "".join([p async for p in pieces])

    conv = FlowConversation(load_flow(flow), "voice", stream=model)
    if given:
        conv.state.start(given)
    asyncio.run(said(conv.start()))
    for text in caller:
        asyncio.run(said(conv.send(text)))
    return conv


# ---- logic split and extract: the system picks the next step -----------------------------------------

def _split_flow(kind: str) -> dict:
    split = {"id": "route", "type": kind, "name": "Route", "edges": [_eq("vip", "tier", "==", "gold")],
             "else_edge": {"to": "standard"}}
    if kind == "extract":
        split["variables"] = ["tier"]
    tier = _var("tier", type="enum", options=["gold", "silver"])
    return _flow([_conv("ask", ["tier"], edges=[_eq("route", "tier", "exists")]), split, _end("vip"), _end("standard")],
                 [tier], "ask")


def test_a_logic_split_takes_the_edge_that_holds_and_otherwise_its_else_edge():
    gold = _run(_split_flow("logic_split"), ["[] Your tier?", "[set tier=gold; go route] Thanks."], ["Gold"])
    assert gold.state.ended == "vip"
    silver = _run(_split_flow("logic_split"), ["[] Your tier?", "[set tier=silver; go route] Thanks."], ["Silver"])
    assert silver.state.ended == "standard"


def test_an_extract_step_routes_on_the_details_it_checks():
    gold = _run(_split_flow("extract"), ["[] Your tier?", "[set tier=gold; go route] Thanks."], ["Gold"])
    assert gold.state.ended == "vip"


# ---- values known at the start -----------------------------------------------------------------------

def test_values_known_at_the_start_are_settled_and_unknown_names_are_reported():
    flow = _flow([_conv("ask", ["name"], edges=[_eq("bye", "name", "exists")]), _end("bye")],
                 [_var("name"), _var("plan", start_value="basic")], "ask")
    st = CallState(load_flow(flow), "voice")
    assert st.start({"name": "Sam", "colour": "blue"}) == ["colour"]
    assert st.settled("name") == "Sam" and st.settled("plan") == "basic"


# ---- "wrong VAR": the value is cleared and asked again -----------------------------------------------

def test_wrong_clears_a_value_and_wrong_with_a_new_value_replaces_it():
    flow = _flow([_conv("ask", ["name", "city"], edges=[_eq("bye", "city", "exists")]), _end("bye")],
                 [_var("name"), _var("city")], "ask")
    conv = _run(flow, ["[] Your name?", "[set name=Sam] And your city?", "[wrong name] Sorry, your name again?"],
                ["Sam", "No, that's not my name"])
    assert conv.state.node == "ask" and conv.state.vars["name"].value is None

    st = CallState(load_flow(flow), "voice")
    st.apply_values([("set", "name", "Sam")])
    st.apply_values([("wrong", "name"), ("set", "name", "Pam")])
    assert st.settled("name") == "Pam"


# ---- a correction goes back to the step that owns the detail ----------------------------------------

def test_a_changed_detail_an_earlier_step_owns_sends_the_call_back_there():
    # Back in the step that owns it, the new value takes that step's other way out at once.
    flow = _flow([_conv("ask_kind", ["kind"], edges=[_eq("ask_name", "kind", "==", "new"),
                                                     _eq("ask_account", "kind", "==", "existing")]),
                  _conv("ask_name", ["name"], edges=[_eq("bye", "name", "exists")]),
                  _conv("ask_account", ["account"], edges=[_eq("bye", "account", "exists")]), _end("bye")],
                 [_var("kind", type="enum", options=["new", "existing"]), _var("name"), _var("account")], "ask_kind")
    conv = _run(flow, ["[] New or existing?", "[set kind=new; go ask_name] Your name?",
                       "[set kind=existing] Ah, existing. Your account number?"],
                ["New", "Actually, we're existing customers"])
    assert conv.state.node == "ask_account" and conv.state.settled("kind") == "existing"


def test_the_ground_rules_only_forbid_and_leave_the_rest_to_the_agents_prompt():
    """An agent once refused to say the caller's own name back: the prompt called the call's details secret. What an
    agent shares is for its own prompt to say."""
    from duet.flows.flow_config import DEFAULTS
    from duet.flows.graph import ground_rules
    rules = ground_rules(DEFAULTS["flow"])
    assert "in everything\nthey do not forbid, do what your instructions above say" in rules
    assert "details" not in rules.splitlines()[-1]
