"""Four engine gaps found rebuilding a sales-qualification agent as a strict flow (2026-12-14), each worked around in that
flow until fixed here:

1. a conversation step's else edge left before the step had the details it collects;
2. the default say-back rule told the model to read back anything hard to hear, emails included, even a detail
   with no read-back;
3. the caller's yes to "Shall I put you through?" was written as "confirm VAR" on a yes/no detail with nothing to
   confirm, so the call stayed in the step;
4. the model said "Connecting you now." while the call stayed where it was.

The model's replies are scripted, as in test_flows_code_readback.py."""

import asyncio

from duet.flows.conversation import FlowConversation
from duet.flows.flow_config import load_flow
from duet.flows.graph import CallState, system_prompt
from duet.flows.graph_turn import claims_handoff


def _yes_no(vid: str) -> dict:
    return {"id": vid, "description": "Whether the caller wants to be put through.", "type": "enum",
            "options": ["yes", "no"], "question": "Shall I put you through?", "confirm": False}


def _flow(**over) -> dict:
    """Ask for an email (no read-back), then ask to transfer: yes goes to the transfer, no ends the call."""
    flow = {
        "id": "engine_gaps", "name": "Engine gaps", "global_prompt": "You qualify sales callers.",
        "start_node_id": "ask_email", "tools": [], "knowledge_bases": [], "knowledge_base_ids": [], "channels": ["voice"],
        "variables": [
            {"id": "email", "description": "The caller's email.", "type": "text", "question": "What's your email?",
             "confirm": False},
            _yes_no("ok_transfer"),
        ],
        "nodes": [
            {"id": "ask_email", "type": "conversation", "name": "Ask email",
             "instruction": {"type": "prompt", "text": "Ask for their email."}, "collects": ["email"],
             "else_edge": {"to": "ask_transfer"}},
            {"id": "ask_transfer", "type": "conversation", "name": "Ask to transfer",
             "instruction": {"type": "prompt", "text": "Ask if they want to be put through."},
             "collects": ["ok_transfer"], "edges": [
                 {"to": "sales", "condition": {"type": "equation", "match": "all", "rules": [["ok_transfer", "==", "yes"]]}},
                 {"to": "bye", "condition": {"type": "equation", "match": "all", "rules": [["ok_transfer", "==", "no"]]}}]},
            {"id": "sales", "type": "transfer", "name": "Sales", "destination": "sales", "say": "Connecting you now.",
             "say_type": "line"},
            {"id": "bye", "type": "end", "name": "Bye", "say": "Thanks for calling.", "say_type": "line"},
        ],
    }
    return {**flow, **over}


def _run(flow: dict, replies: list[str], caller: list[str], events: list | None = None) -> tuple[FlowConversation, list[str]]:
    """The conversation after the caller's turns, and what the agent said on each of them."""
    def model(system, messages, m):
        reply = replies.pop(0) if replies else "[] Okay."

        async def gen():
            yield reply
        return gen()

    async def said(pieces):
        return "".join([p async for p in pieces])

    conv = FlowConversation(load_flow(flow), "voice", stream=model)
    if events is not None:
        conv.run.on_event = events.append
    asyncio.run(said(conv.start()))
    return conv, [asyncio.run(said(conv.send(text))) for text in caller]


# ---- 1. the else edge waits for the step's details -----------------------------------------------------

def test_an_else_edge_waits_until_the_step_has_its_details():
    conv, _ = _run(_flow(), ["[] Hi. What's your email?", "[] It's about your enquiry. What's your email?"],
                   ["What is this about?"])
    assert conv.state.node == "ask_email"   # before the fix: ask_transfer, with no email

    conv, _ = _run(_flow(), ["[] Hi. What's your email?", "[set email=sam@acme.example; go ask_transfer] Thanks. Shall I put you through?"],
                   ["sam@acme.example"])
    assert conv.state.node == "ask_transfer" and conv.state.settled("email") == "sam@acme.example"


def test_an_else_edge_on_a_step_that_collects_nothing_still_moves_after_any_reply():
    flow = _flow()
    flow["nodes"][0]["collects"] = []
    conv, _ = _run(flow, ["[] Hi there.", "[go ask_transfer] Sure. Shall I put you through?"], ["Hello"])
    assert conv.state.node == "ask_transfer"


def test_the_prompt_says_the_else_edge_waits_for_the_details():
    st = CallState(load_flow(_flow()), node="ask_email")
    assert "once this step's details are settled, if nothing above applies" in system_prompt(st)


# ---- 2. the default say-back reads back only details marked for it -----------------------------------------

def test_the_default_say_back_rule_reads_back_only_details_marked_for_it():
    st = CallState(load_flow(_flow(implicit_confirm=True)), node="ask_email")
    prompt = system_prompt(st)
    assert "- email: The caller's email. (no read-back)" in prompt
    assert "(an email, a number, a spelling)" not in prompt   # the old rule: read back anything hard to hear
    assert 'Never say back or spell a detail marked "no read-back"' in prompt


# ---- 3. a yes to a yes/no question is a set, even written as confirm ----------------------------------------

def test_a_confirm_for_a_yes_no_answer_sets_yes_and_moves_on():
    conv, _ = _run(_flow(), ["[] Hi. What's your email?", "[set email=sam@acme.example; go ask_transfer] Thanks. Shall I put you through?",
                             "[confirm ok_transfer] Great."], ["sam@acme.example", "Yes please"])
    assert conv.state.settled("ok_transfer") == "yes"
    assert conv.state.ended == "sales"   # before the fix: still in ask_transfer, asking again


def test_a_confirm_still_answers_a_pending_read_back_and_nothing_else():
    flow = _flow()
    flow["variables"][0]["confirm"] = True
    flow["variables"][0]["confirm_question"] = "That's {value}, right?"
    st = CallState(load_flow(flow), node="ask_email")
    st.apply_values([("set", "email", "sam@acme.example")])
    assert st.vars["email"].status == "heard"
    st.apply_values([("confirm", "email"), ("confirm", "ok_transfer")])   # ok_transfer: not this step's
    assert st.settled("email") == "sam@acme.example" and st.vars["ok_transfer"].value is None


def test_the_notes_rules_say_a_yes_no_answer_is_a_set():
    st = CallState(load_flow(_flow()), node="ask_transfer")
    assert "is\n                  set VAR=yes or set VAR=no for the detail it answers, never confirm" in system_prompt(st)


# ---- 4. no hand-off is announced that is not happening --------------------------------------------------------

def test_a_reply_that_announces_a_transfer_the_call_is_not_making_is_corrected():
    events = []
    conv, said = _run(_flow(), ["[] Hi. What's your email?", "[set email=sam@acme.example; go ask_transfer] Thanks. Shall I put you through?",
                                "[] Great, connecting you now."], ["sam@acme.example", "Sure"], events)
    assert conv.state.node == "ask_transfer" and not conv.state.ended
    assert "connecting" not in said[-1].lower()   # before the fix: "Great, connecting you now."
    assert "Shall I put you through?" in said[-1]
    assert any(e.get("type") == "handoff_claim_dropped" for e in events)


def test_a_dropped_hand_off_never_leaves_the_caller_with_silence():
    # A support step has no question of its own: with "Connecting you now." dropped and nothing
    # to ask, the caller heard nothing, turn after turn (after-fixes run, 2026-12-15).
    flow = _flow()
    flow["variables"][1]["question"] = ""
    conv, said = _run(flow, ["[] Hi. What's your email?", "[set email=sam@acme.example; go ask_transfer] Thanks. Shall I put you through?",
                             "[] Connecting you now.", "[] Connecting you now."], ["sam@acme.example", "Yes"])
    assert conv.state.node == "ask_transfer" and not conv.state.ended
    assert said[-1].strip() == conv.state.flow["rules"]["handoff_held"]


def test_a_real_transfer_and_an_offer_to_transfer_are_said_as_written():
    conv, said = _run(_flow(), ["[] Hi. What's your email?",
                                "[set email=sam@acme.example; go ask_transfer] Thanks. I can put you through to sales. Shall I put you through?",
                                "[set ok_transfer=yes; go sales] Great, connecting you now."], ["sam@acme.example", "Yes"])
    assert "I can put you through to sales. Shall I put you through?" in said[0]
    assert conv.state.ended == "sales" and "connecting you now" in said[1].lower()


def test_the_guard_can_be_turned_off():
    conv, said = _run(_flow(safety_nets={"drop_false_handoff": False}),
                      ["[] Hi. What's your email?", "[set email=sam@acme.example; go ask_transfer] Thanks. Shall I put you through?",
                       "[] Great, connecting you now."], ["sam@acme.example", "Sure"])
    assert "connecting you now" in said[-1].lower()


def test_what_counts_as_announcing_a_hand_off():
    for claim in ("Connecting you now.", "Let me transfer you to sales.", "I'm putting you through.",
                  "You're being transferred.", "I'll pass you over to the team.", "I’ll connect you with sales.",
                  "Transferring you to support now.", "You're connected, a person is joining now.",
                  "You’re connected to a person now.", "You're already connected to our support team.",
                  "You have been transferred to an agent.", "I'm passing this chat to a support specialist now.",
                  "Transferring your call now.", "I'll put this call through to the front desk."):
        assert claims_handoff(claim), claim
    for not_one in ("Shall I put you through?", "I'll connect you once I have your email.",
                    "I'm putting you down for Tuesday.", "Thanks for your patience.",
                    "I can put you through to sales.", "Our team connects you with an expert.",
                    "Great, you're connected to the internet now.", "You're connected.", "You are not connected yet.",
                    "Nobody is free right now, so you are not connected to a person.",
                    "Are you connected to a person?", "I'll pass your note on to the team.", "Our chat is saved for you."):
        assert not claims_handoff(not_one), not_one


# ---- 5. a yes to a read-back is not a yes to the next step's question ---------------------------------------

def _read_back_then_lookup() -> dict:
    """The email is read back; a code step (the owner lookup) runs; then the transfer is asked about."""
    flow = _flow()
    flow["variables"][0].update(confirm=True, confirm_question="That's {value}, right?")
    flow["nodes"][0] = {"id": "ask_email", "type": "conversation", "name": "Ask email",
                        "instruction": {"type": "prompt", "text": "Ask for their email."}, "collects": ["email"],
                        "edges": [{"to": "owner", "condition": {"type": "equation", "match": "all",
                                                                 "rules": [["email", "exists"]]}}]}
    flow["nodes"].insert(1, {"id": "owner", "type": "code", "name": "Find owner", "code": "result = {}\n",
                             "else_edge": {"to": "ask_transfer"}})
    flow["nodes"][2]["edges"].append({"to": "sales", "condition": {"type": "prompt",
                                                                   "text": "The caller said yes to being put through"}})
    return flow


def test_a_yes_to_a_read_back_does_not_transfer_from_the_next_step():
    # "Is that correct?" "Yes." The owner lookup ran, and the reply after it took that yes as consent to the
    # transfer: the call went to sales without asking (2026-12-15).
    conv, said = _run(_read_back_then_lookup(),
                      ["[] Hi. What's your email?", "[set email=sam@acme.example] That's sam@acme.example, right?",
                       "[confirm email; go owner] Thanks.", "[go sales] Great, sending you over to sales."],
                      ["sam@acme.example", "Yes."])
    assert not conv.state.ended and conv.state.node == "ask_transfer"   # before the fix: ended at sales
    assert "Shall I put you through?" in said[-1]


def test_the_reply_after_a_system_step_is_not_offered_another_system_step():
    # That reply cannot run it, so the call would sit in a step that never ran.
    flow = _read_back_then_lookup()
    flow["nodes"][1]["global"] = {"condition": "The caller asks who owns their account"}
    assert flow["nodes"][1]["type"] == "code"
    st = CallState(load_flow(flow), node="ask_transfer")
    exits = st.exits_after_system_step()
    assert "owner" not in exits and "sales" in exits


def test_the_reply_after_a_read_back_is_not_offered_the_steps_own_exits():
    st = CallState(load_flow(_read_back_then_lookup()), node="ask_email")
    st.apply_values([("set", "email", "sam@acme.example")])
    st.transition([("confirm", "email"), ("go", "owner")])
    st.node = "ask_transfer"
    assert "sales" not in st.exits_after_system_step()
    st.transition([])   # the next turn answers no read-back: the step's endings are exits again
    assert "sales" in st.exits_after_system_step()
