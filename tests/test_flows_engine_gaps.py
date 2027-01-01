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
from datetime import date, datetime, timezone

import pytest

from duet.flows.asking import Questions, wording
from duet.flows.conversation import FlowConversation
from duet.flows.flow_config import load_flow
from duet.flows.graph import DONE, CallState, Var, not_one_of_the_times, parse_notes, system_prompt
from duet.flows.graph_turn import claims_handoff
from duet.flows.mocks import mock_tool
from duet.flows.store import SqliteAgentStore, connect
from duet.flows.tools import is_optional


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


def _run(flow: dict, replies: list[str], caller: list[str], events: list | None = None, **more) -> tuple[FlowConversation, list[str]]:
    """The conversation after the caller's turns, and what the agent said on each of them."""
    def model(system, messages, m):
        reply = replies.pop(0) if replies else "[] Okay."

        async def gen():
            yield reply
        return gen()

    async def said(pieces):
        return "".join([p async for p in pieces])

    conv = FlowConversation(load_flow(flow), "voice", stream=model, **more)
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


def _hotel() -> dict:
    """A room is looked up, its price told in a step of its own, then booked with a yes. A booking is changed by its reference."""
    def tool(tid: str, reply: dict, fills: dict, **more) -> dict:
        return {"id": tid, "description": tid, "url": "https://example.com/x", "parameters": more.pop("parameters"),
                "response_variables": fills, "mock": {"default": reply}, **more}
    def done(var: str, to: str) -> list[dict]:
        return [{"to": to, "condition": {"type": "equation", "match": "all", "rules": [[var, "exists"]]}}]
    return {"id": "hotel", "name": "Hotel", "global_prompt": "Hotel.", "start_node_id": "need", "channels": ["voice", "chat"],
            "variables": [{"id": "room", "description": "The room", "type": "text", "question": "Which room?"},
                          {"id": "price", "description": "The price", "type": "text"},
                          {"id": "reference", "description": "The booking reference", "type": "text", "confirm": True,
                           "question": "What is the booking reference?"},
                          {"id": "guest", "description": "The guest", "type": "text"}],
            "tools": [tool("check", {"price": "220 dollars"}, {"price": "price"}, parameters={"room": "Room"}, changes=False),
                      tool("book", {"reference": "SG-1"}, {"reference": "reference"}, parameters={"room": "Room"},
                           ask_first=True, changes=True, question="Shall I book the {{room}} room?"),
                      tool("find", {"guest": "Ana"}, {"guest": "guest"}, parameters={"reference": "Reference"}, changes=False)],
            "nodes": [
                {"id": "need", "type": "conversation", "instruction": {"type": "prompt", "text": "Ask which room."}, "collects": ["room"],
                 "edges": [*done("room", "check_room"), {"to": "ask_reference", "condition": {"type": "prompt", "text": "They have a booking"}}]},
                {"id": "check_room", "type": "function", "tool": "check", "args": {"room": "{{room}}"}, "else_edge": {"to": "quote"}},
                {"id": "quote", "type": "conversation", "instruction": {"type": "prompt", "text": "Tell them the price: {{price}}."},
                 "always_edge": {"to": "book_room"}},
                {"id": "book_room", "type": "function", "tool": "book", "args": {"room": "{{room}}"}, "else_edge": {"to": "booked"}},
                {"id": "booked", "type": "conversation", "instruction": {"type": "prompt", "text": "Say it is booked."}, "edges": []},
                {"id": "ask_reference", "type": "conversation", "instruction": {"type": "prompt", "text": "Ask for the reference."},
                 "collects": ["reference"], "edges": done("reference", "find_it")},
                {"id": "find_it", "type": "function", "tool": "find", "args": {"reference": "{{reference}}"}, "else_edge": {"to": "found"}},
                {"id": "found", "type": "conversation", "instruction": {"type": "prompt", "text": "Say what was found."}, "edges": []}]}


def test_a_detail_a_step_asks_for_is_taken_though_a_tool_fills_it_too():
    # Booking returns a reference, changing a booking asks for one: it was thrown away and asked for 17 times (2026-12-31).
    conv, said = _run(_hotel(), ["[] Which room?", "[go ask_reference] What is your reference?",
                                  "[set reference=SG-4821] SG-4821, is that right?",
                                 "[confirm reference] One moment.", "[] I found it, Ana."], ["I have a booking", "SG-4821", "Yes"], tool=mock_tool)
    assert conv.state.vars["reference"].value == "SG-4821"
    assert conv.state.node == "found" and conv.state.vars["guest"].value == "Ana"


def test_what_only_a_tool_fills_is_still_not_the_callers_to_set():
    st = CallState(load_flow(_hotel()))
    st.store("price", "220 dollars")
    st.apply_values([("set", "price", "10 dollars")])
    assert st.vars["price"].value == "220 dollars"


def test_what_a_tool_gave_needs_no_read_back_though_a_step_asks_for_it_too():
    st = CallState(load_flow(_hotel()), channel="voice")
    st.store("reference", "SG-1")
    assert st.settled("reference") == "SG-1"


def test_the_yes_before_booking_is_asked_right_after_the_price():
    conv, said = _run(_hotel(), ["[] Which room?", "[set room=twin] Let me check.", "[] It is 220 dollars.",
                                  "[set book=yes] Booking it.", "[] It is booked."], ["A twin", "Yes please"], tool=mock_tool)
    assert said[-2].endswith("Shall I book the twin room?") and "220 dollars" in said[-2]
    assert conv.state.node == "booked" and conv.state.vars["reference"].value == "SG-1"    # one yes was enough


def test_a_no_to_the_question_after_the_price_books_nothing():
    conv, said = _run(_hotel(), ["[] Which room?", "[set room=twin] Let me check.", "[] It is 220 dollars.",
                                  "[set book=no] No problem."], ["A twin", "No, too much"], tool=mock_tool)
    assert conv.state.node == "quote" and conv.state.vars["reference"].value is None


def test_a_question_instead_of_a_yes_after_the_price_books_nothing_and_it_is_asked_again():
    conv, said = _run(_hotel(), ["[] Which room?", "[set room=twin] Let me check.", "[] It is 220 dollars.",
                                  "[set book=open; asked about breakfast; stay] Breakfast is included."], ["A twin", "Is breakfast included?"], tool=mock_tool)
    assert conv.state.vars["reference"].value is None
    assert "Breakfast is included" in said[-1] and said[-1].endswith("Shall I book the twin room?")


def test_a_reply_that_leaves_after_the_price_is_still_heard():
    flow = _hotel()
    flow["nodes"].append({"id": "desk", "type": "end", "say": "The desk can help.", "global": {"condition": "They need the desk"}})
    conv, said = _run(flow, ["[] Which room?", "[set room=twin] Let me check.", "[go desk] Shall the desk call you?"], ["A twin"], tool=mock_tool)
    assert conv.state.ended and said[-1].strip() and "Shall I book" not in said[-1]


def _asked_about(day: str, **rules) -> str:
    flow = _hotel()
    flow["tools"][1].update(parameters={"day": "Day"}, question="Shall I book {{day}}?")
    flow["nodes"][3]["args"] = {"day": "{{room}}"}
    asks = Questions(load_flow({**flow, "rules": rules}))
    asks.wait("book", {"day": day})
    assert asks.open["book"]["args"] == {"day": day}      # what is sent stays as it was
    return asks.text("book")


def test_a_date_in_the_question_is_written_as_people_say_it():
    assert _asked_about("2027-03-14") == "Shall I book Sunday, March 14, 2027?"


def test_anything_else_in_the_question_stays_as_it_is():
    assert _asked_about("Tuesday") == "Shall I book Tuesday?"
    assert _asked_about("2027-02-31") == "Shall I book 2027-02-31?"
    assert _asked_about("2027-03-14", ask_first="¿Confirmo? {request}") == "Shall I book 2027-03-14?"   # not an English agent


def test_a_global_condition_written_like_an_edges_is_read_as_its_sentence():
    # The model was shown "when {'type': 'prompt', 'text': ...}" for every way to a person (2026-12-31).
    flow = _hotel()
    flow["nodes"].append({"id": "desk", "type": "end", "say": "Bye.", "global": {"condition": {"type": "prompt", "text": "They need the desk"}}})
    prompt = system_prompt(CallState(load_flow(flow), node="need"))
    assert "when They need the desk" in prompt and "'type'" not in prompt
    store = SqliteAgentStore(connect(":memory:"))
    store.save("hotel", flow, "")
    assert store.get("hotel")["nodes"][-1]["global"]["condition"] == "They need the desk"    # what the builder shows


# ---- what the hard callers found (2026-12-31) ------------------------------------------------------------

def _dated() -> CallState:
    flow = _hotel()
    flow["variables"][0] = {"id": "room", "description": "The day they arrive, YYYY-MM-DD", "type": "text", "question": "Which day?"}
    return CallState(load_flow(flow), node="need")


@pytest.mark.parametrize("written", ["Wednesday 24 March", "2027-03-24", "24 March"])
def test_a_day_the_caller_got_wrong_is_not_put_right_for_them(monkeypatch, written):
    monkeypatch.setattr("duet.flows.graph._call_day", lambda st: date(2026, 12, 31))
    st = _dated()
    st.just_said = "Monday 24 March, please."          # a Wednesday
    st.apply_values([("set", "room", written)])
    assert not st.vars["room"].value and "Wednesday" in st.not_taken["room"][0]


@pytest.mark.parametrize("said, written", [("Wednesday 24 March", "2027-03-24"), ("the 24th then", "2027-03-24"),
                                           ("not Monday, Wednesday 24 March", "2027-03-24"), ("Not Monday 24 March, the 22nd", "2027-03-22")])
def test_a_day_the_caller_settled_is_taken(monkeypatch, said, written):
    monkeypatch.setattr("duet.flows.graph._call_day", lambda st: date(2026, 12, 31))
    st = _dated()
    st.just_said = said
    st.apply_values([("set", "room", written)])
    assert st.vars["room"].value == written


def test_a_step_refused_for_a_detail_names_it_to_the_model():
    # "for two nights", said first, was never noted: read again without being told what to look for, it was asked for at the end.
    flow = _hotel()
    flow["variables"].append({"id": "nights", "description": "How many nights", "type": "text", "question": "How many nights?"})
    need = flow["nodes"][0]
    need["collects"].append("nights")
    need["edges"][0]["condition"]["rules"].append(["nights", "exists"])
    prompts, replies = [], ["[] Which room?", "[stay] Lovely. Which room?", "[set room=twin; go check_room] Let me see.",
                            "[set nights=2; go check_room] Lovely.", "[] It is 220 dollars."]

    def model(system, messages, m):
        prompts.append(system)

        async def gen():
            yield replies.pop(0)
        return gen()

    async def said(pieces):
        return "".join([p async for p in pieces])
    conv = FlowConversation(load_flow(flow), "voice", stream=model, tool=mock_tool)
    for pieces in (conv.start, lambda: conv.send("We need two nights"), lambda: conv.send("A twin")):
        words = asyncio.run(said(pieces()))
    assert "It still needs: nights" in prompts[3]
    assert conv.state.vars["nights"].value == "2" and conv.state.node == "quote" and "How many nights" not in words


def test_words_for_this_step_are_not_said_when_the_call_is_handed_over_instead():
    # "Let me check what times we have on Monday. Sure, I'll pass you to our front desk now."
    flow = _hotel()
    flow["nodes"].append({"id": "desk", "type": "transfer", "destination": "+15550100142", "say": "I'll pass you to the desk."})
    flow["nodes"][4]["edges"] = [{"to": "desk", "condition": {"type": "equation", "match": "all", "rules": [["guest", "exists"]]}}]
    flow["nodes"][0]["edges"][1]["to"] = "booked"
    del flow["tools"][2], flow["nodes"][5:8]
    conv, said = _run(flow, ["[] Which room?", "[go booked] Anything else?", "[set guest=Ana; stay] Let me check that for you.",
                             "[] I'll pass you to the desk."], ["I have a booking", "Change the name to Ana"], tool=mock_tool)
    assert conv.state.node == "desk"
    assert "check" not in said[1] and "desk" in said[1]


def test_the_model_reads_what_each_tool_was_sent():
    # A double was looked up and only new dates were sent, and the caller was told they had the twin they asked for (2026-12-31).
    st = CallState(load_flow(_hotel()), node="booked")
    st.file_result({"tool": "check", "args": {"room": "double"}, "result": {"price": "220 dollars"}})
    st.file_result({"tool": "book", "args": {"room": "double"}, "result": {"reference": "SG-1"}, "sent_for": {}})
    prompt = system_prompt(st)
    assert "check (looked up with room=double)" in prompt
    assert "book (sent with room=double; this answer is about that alone" in prompt
    assert "Nothing was sent just now" not in system_prompt(st, recorded=True)
    st.file_result({"tool": "book", "args": {"room": "double"}, "result": {"reference": "SG-1"}, "sent_for": {}})
    assert "Nothing was sent just now: book had already answered" in system_prompt(st, recorded=True, said="One moment.")


def test_the_details_still_open_are_the_last_thing_the_model_reads():
    st = CallState(load_flow(_hotel()), node="need")
    st.apply_values([("set", "room", "twin")])
    last = system_prompt(st).rsplit("Still open: ", 1)[1]
    assert last.startswith("reference, guest.") or last.startswith("reference.")    # not the room, nor the price a tool looks up
    assert "Still open" not in system_prompt(st, recorded=True)


def test_two_numbers_for_one_detail_are_asked_about():
    flow = _hotel()
    flow["variables"].append({"id": "party", "description": "How many", "type": "number", "question": "How many?"})
    st = CallState(load_flow(flow), node="need")
    st.apply_values([("set", "party", "8"), ("set", "party", "10")])
    assert not st.vars["party"].value and "8 and 10" in st.not_taken["party"][0]
    st.apply_values([("set", "party", "10"), ("set", "party", "10")])
    assert st.vars["party"].value == "10" and "party" not in st.not_taken


def test_a_move_refused_for_a_detail_names_it_whatever_step_it_was_to():
    # "24 people, next month" was never noted, the next step refused, and "you're all set" said, with both still to ask (2026-12-31).
    flow = _hotel()
    flow["nodes"][0]["edges"][0]["to"] = "booked"       # a step that talks, not one the system runs
    flow["nodes"][4]["edges"] = [{"to": "check_room", "condition": {"type": "prompt", "text": "They want another"}}]
    prompts, replies = [], ["[] Which room?", "[set guest=Ana; go booked] You're all set.", "[set room=twin; go booked] It is booked."]

    def model(system, messages, m):
        prompts.append(system)

        async def gen():
            yield replies.pop(0)
        return gen()

    async def said(pieces):
        return "".join([p async for p in pieces])
    conv = FlowConversation(load_flow(flow), "voice", stream=model, tool=mock_tool)
    asyncio.run(said(conv.start()))
    words = asyncio.run(said(conv.send("The twin, for Ana")))
    assert "did not move to booked" in prompts[2] and "It still needs: room" in prompts[2]
    assert conv.state.node == "booked" and "all set" not in words


def _desk() -> dict:
    """A choice sends the caller to their bill or to a meter reading; each step that asks for something leads on by itself."""
    def tool(tid: str, params: list[str], reply: dict, **more) -> dict:
        return {"id": tid, "description": tid, "url": "https://example.com/x", "parameters": {p: p for p in params},
                "response_variables": {k: k for k in reply}, "mock": {"default": reply}, **more}
    def when(var: str, value: str, to: str) -> dict:
        return {"to": to, "condition": {"type": "equation", "match": "all", "rules": [[var, "==", value]]}}
    def step(sid: str, text: str, **more) -> dict:
        return {"id": sid, "type": "conversation", "instruction": {"type": "prompt", "text": text}, **more}
    def choice(vid: str, options: list[str], question: str) -> dict:
        return {"id": vid, "description": vid, "type": "enum", "options": options, "question": question}
    return {"id": "desk", "name": "Desk", "global_prompt": "Power desk.", "start_node_id": "menu", "channels": ["voice", "chat"],
            "variables": [choice("topic", ["bill", "reading"], "Is it about your bill or a reading?"),
                          {"id": "account", "description": "Account", "type": "text", "question": "What is your account number?"},
                          {"id": "reading", "description": "Reading", "type": "text", "question": "What does the meter say?"},
                          {"id": "months", "description": "Months", "type": "text", "question": "Over how many months?"},
                          choice("next", ["Payment plan", "Nothing else"], "What would you like to do next?"),
                          {"id": "balance", "description": "Balance", "type": "text"},
                          {"id": "status", "description": "Status", "type": "text"}],
            "tools": [tool("get_bill", ["account"], {"balance": "146 dollars"}, changes=False),
                      tool("submit", ["account", "reading"], {"status": "ok"}, changes=False)],
            "nodes": [step("menu", "Ask what it is about.", collects=["topic"],
                           edges=[when("topic", "bill", "ask_account"), when("topic", "reading", "ask_reading")]),
                      step("ask_account", "Ask for the account.", collects=["account"], always_edge={"to": "look_up"}),
                      {"id": "look_up", "type": "function", "tool": "get_bill", "args": {"account": "{{account}}"}, "else_edge": {"to": "tell"}},
                      step("tell", "Tell them the balance: {{balance}}.", collects=["next"],
                           edges=[when("next", "Payment plan", "plan"), when("next", "Nothing else", "bye")]),
                      step("plan", "Ask over how many months.", collects=["months"]),
                      step("ask_reading", "Ask for account and reading.", collects=["account", "reading"], always_edge={"to": "send"},
                           **{"global": {"condition": "They want to give a reading"}}),
                      {"id": "send", "type": "function", "tool": "submit", "args": {"account": "{{account}}", "reading": "{{reading}}"},
                       "else_edge": {"to": "sent"}},
                      step("sent", "Say it is in."),
                      {"id": "bye", "type": "end", "say": "Goodbye."}]}


def _tools(events: list) -> list[str]:
    return [e["tool"] for e in events if e["type"] == "tool"]


def test_an_always_edge_waits_until_the_step_has_its_details():
    events = []     # a bill was looked up with no account number (2026-12-31)
    conv, _ = _run(_desk(), ["[] Hi, what is it about?", "[set topic=bill; go ask_account] What is your account number?",
                             "[asked can you use my name; stay] I need the number, sorry."], ["My bill", "Can't you use my name?"], events, tool=mock_tool)
    assert conv.state.node == "ask_account" and _tools(events) == []
    assert "once this step's details are settled, the call moves on by itself: go look_up" in system_prompt(conv.state)


def test_an_always_edge_is_taken_at_once_when_everything_was_given_on_the_way_there():
    events = []     # "I've got the account number and the reading", and it was never sent
    conv, said = _run(_desk(), ["[] Hi, what is it about?", "[set account=12; set reading=04127; go ask_reading] Thanks.", "[] It is in."],
                      ["Log 04127 for account 12"], events, tool=mock_tool)
    assert _tools(events) == ["submit"] and conv.state.node == "sent" and "It is in." in said[-1]


def test_a_reply_after_a_lookup_that_said_nothing_yet_is_told_that_it_is_done():
    st = CallState(load_flow(_desk()), node="tell")
    assert "The system has done its part" not in system_prompt(st, recorded=True)
    st.ran = 1
    assert "The caller has heard nothing yet. The system has done its part" in system_prompt(st, recorded=True)


def test_an_earlier_choice_can_be_made_again_from_any_later_step():
    st = CallState(load_flow(_desk()))
    st.settle("menu")
    assert "in place of bill" not in system_prompt(st)      # still being made here
    st.transition([("set", "topic", "bill")])
    assert "in place of bill: set topic=reading" in system_prompt(st)
    dest, why = st.transition([("set", "topic", "reading"), ("set", "account", "12"), ("set", "reading", "04127")])
    assert (dest, why) == ("send", "correction")


def test_a_move_only_one_choice_leads_to_makes_that_choice():
    events = []     # "6 months": the plan was "being set up" for eleven turns
    conv, _ = _run(_desk(), ["[] Hi, what is it about?", "[set topic=bill; set account=12; go ask_account] One moment.",
                             "[] It is 146 dollars. Over 3 or 6 months?", "[set months=6; go plan] Six months it is."],
                   ["My bill, account 12", "6 months"], events, tool=mock_tool)
    assert conv.state.settled("next") == "Payment plan" and conv.state.node == "plan"


def test_a_move_never_answers_a_yes_or_no_for_the_caller():
    flow = _desk()
    flow["variables"][4]["options"] = ["yes", "no"]
    for edge, answer in zip(flow["nodes"][3]["edges"], ["yes", "no"]):
        edge["condition"]["rules"] = [["next", "==", answer]]
    assert CallState(load_flow(flow), node="tell").choice_taken([("go", "plan")]) is None


def test_the_steps_question_is_asked_when_the_last_reply_asked_nothing_either():
    _, said = _run(_desk(), ["[] Hi, what is it about?", "[stay] I am setting that up now.", "[stay] Thanks for waiting.",
                             "[stay] Nearly there."], ["Er, hello", "Okay", "Okay"])
    assert [s.endswith("Is it about your bill or a reading?") for s in said] == [False, True, False]


def test_a_step_reached_with_everything_given_is_asked_which_way_on_before_a_word_is_said():
    # "I'll log your repair", with nothing logged: only the caller's words could choose between its ways (2026-12-31).
    flow, events = _desk(), []
    node = next(n for n in flow["nodes"] if n["id"] == "ask_reading")
    node.pop("always_edge")
    node.update(edges=[{"to": "bye", "condition": {"type": "prompt", "text": "The meter is broken"}}], else_edge={"to": "send"})
    conv, said = _run(flow, ["[] Hi, what is it about?", "[set account=12; set reading=04127; go ask_reading] I'll log it.",
                             "[go send] One moment.", "[] It is in."], ["Log 04127 for account 12"], events, tool=mock_tool)
    assert _tools(events) == ["submit"] and "I'll log it" not in said[-1] and conv.state.node == "sent"


def test_a_step_a_result_leads_to_asks_afresh_for_what_was_just_sent():
    # A reading that looked wrong was sent again as it was.
    flow, events = _desk(), []
    flow["nodes"].append({"id": "again", "type": "conversation", "instruction": {"type": "prompt", "text": "Ask them to look again."},
                          "collects": ["reading"], "always_edge": {"to": "send_again"}})
    send = next(n for n in flow["nodes"] if n["id"] == "send")
    flow["nodes"].append({**send, "id": "send_again"})
    send["else_edge"] = {"to": "again"}
    conv, said = _run(flow, ["[] Hi, what is it about?", "[set account=12; set reading=99; go ask_reading] Thanks.", "[] Could you look again?",
                             "[set reading=42] Thanks.", "[] It is in."], ["Log 99 for account 12", "Oh, 42"], events, tool=mock_tool)
    assert said[0].endswith("Could you look again?")
    assert [e["args"]["reading"] for e in events if e["type"] == "tool"] == ["99", "42"] and conv.state.node == "sent"


def test_settled_details_that_lead_round_in_a_circle_end_at_a_question():
    flow = _desk()
    next(n for n in flow["nodes"] if n["id"] == "tell")["edges"][0]["to"] = "menu"
    flow["nodes"] = [n for n in flow["nodes"] if n["id"] != "plan"]
    st = CallState(load_flow(flow))
    st.settle("menu")
    st.nodes["look_up"] = {**st.nodes["ask_account"], "id": "look_up", "always_edge": {"to": "tell"}}     # settled as well
    dest, _ = st.transition([("set", "topic", "bill"), ("set", "account", "12"), ("set", "next", "Payment plan")])
    assert dest in ("menu", "ask_account", "look_up", "tell") and st.held == dest


@pytest.mark.parametrize("said, written, taken", [
    ("Sunday the 12th at 7:30", "2027-01-10", False), ("Sunday the 12th", "2027-01-12", False),
    ("Tuesday the 12th", "2027-01-12", True), ("Sunday the 12th", "2027-12-12", False), ("Sunday the 12th of December", "2027-12-12", True), ("Sunday, 10th", "2027-01-10", True),
    ("the 2nd floor, on Sunday", "2027-01-10", True), ("Sunday the 13th, in June", "2027-06-13", True)])
def test_a_day_named_without_its_month_is_the_day_written_down(said, written, taken):
    st = _dated()
    st.started, st.just_said = datetime(2027, 1, 1, 17, tzinfo=timezone.utc), said
    st.apply_values([("set", "room", written)])
    assert (st.vars["room"].value == written) is taken
    assert taken or "January 12 is a Tuesday" in st.not_taken["room"][0]


def test_what_they_asked_is_answered_before_the_question_for_a_yes():
    flow, events = _desk(), []
    flow["tools"][1].update(ask_first=True, question="Shall I submit {{reading}}?")
    conv, said = _run(flow, ["[] Hi, what is it about?", "[set account=12; go ask_reading] What does it say?",
                             "[set reading=01234; set asked ...=why the bill went up; go send] I'm sending it.", "[] That I can't see here."],
                      ["A reading for account 12", "01234. Why has my bill shot up?"], events, tool=mock_tool)
    assert said[-1] == "That I can't see here. Shall I submit 01234?" and _tools(events) == []
    assert parse_notes("[set asked ...=why the bill went up; stay] Hm.")[0][0] == ("asked", "why the bill went up")


def _twice(verdict: str) -> tuple[list[str], list]:
    """A room is booked, then the caller wants another one in its place."""
    flow, events = _hotel(), []
    conv, said = _run(flow, ["[] Which room?", "[set room=twin] Let me check.", "[] It is 220 dollars.", "[set book=yes] Booking it.", "[] It is booked.",
                             "[set room=double; go need] Checking.", verdict, *([] if "stays]" in verdict else ["[] It is 220 dollars.", verdict]),
                             "[set book=yes] Booking.", "[] It is booked."],
                      ["A twin", "Yes please", "Can you make that a double?", "Yes"], events, tool=mock_tool)
    return said, events


def test_a_second_request_says_first_that_the_one_before_stays():
    said, events = _twice("[ADDS] I can't change that one here, so it stays and this would be a second booking. Shall I?")
    assert said[2].endswith("I can't change that one here, so it stays and this would be a second booking. Shall I book the double room?")
    assert _tools(events).count("book") == 2


@pytest.mark.parametrize("verdict", ["[REPLACES] This changes it.", "[NOT DONE]", "[ADDS]", "nothing of the kind"])
def test_nothing_is_said_of_the_one_before_when_it_does_not_matter(verdict):
    said, _ = _twice(verdict)
    assert said[2].endswith("It is 220 dollars. Shall I book the double room?")


def _kiosk() -> dict:
    """"Anything else?" notes the menu choice the call began with, and that choice leads back to the lookup."""
    flow = _hotel()
    flow["variables"].append({"id": "want", "description": "What they want", "type": "enum", "options": ["price", "find"], "question": "What do you need?"})
    menu = [{"to": to, "condition": {"type": "equation", "match": "all", "rules": [["want", "==", want]]}} for want, to in (("price", "need"), ("find", "ask_reference"))]
    flow["nodes"].insert(0, {"id": "menu", "type": "conversation", "instruction": {"type": "prompt", "text": "Greet."}, "collects": ["want"], "edges": menu})
    flow["nodes"][3].update(instruction={"type": "prompt", "text": "Tell them the price, then ask if there is anything else."}, collects=["want"],
                            edges=[*menu, {"to": "book_room", "condition": {"type": "prompt", "text": "They want to book it"}}])
    del flow["nodes"][3]["always_edge"]
    flow["start_node_id"] = "menu"
    return flow


def test_anything_else_asks_anew_and_does_not_look_the_same_up_again():
    events = []
    conv, said = _run(_kiosk(), ["[] What do you need?", "[set want=price; set room=twin] Checking.", "[] It is 220 dollars. Anything else?",
                                 "[set want=find] Sure, what is your reference?"],
                      ["The price of a twin", "Find my booking"], events, tool=mock_tool)
    assert _tools(events) == ["check"] and said[0].count("220 dollars") == 1
    assert conv.run.state.node == "ask_reference"


def test_the_same_choice_with_something_new_is_looked_up():
    events = []
    _run(_kiosk(), ["[] What do you need?", "[set want=price; set room=twin] Checking.", "[] It is 220 dollars. Anything else?",
                    "[set room=double; go need] Checking.", "[] It is 220 dollars."],
         ["The price of a twin", "And a double?"], events, tool=mock_tool)
    assert _tools(events) == ["check", "check"]


def test_a_day_the_system_offered_is_never_refused():
    # 11 July 2027 is a Sunday. The council's list said Thursday, and it is their list.
    flow = _hotel()
    flow["tools"][0]["mock"]["default"] = {"price": "Thursday 11 July, Monday 15 July"}
    flow["variables"].append({"id": "day", "description": "The day", "type": "text", "question": "Which day?"})
    flow["nodes"][2].update(collects=["day"])
    for day, taken in (("Thursday 11 July", True), ("Thursday 13 July", False)):
        conv, _ = _run(flow, ["[] Which room?", "[set room=twin] Checking.", "[] Thursday 11 July or Monday 15 July?", f"[set day={day}] Thank you."],
                       ["A twin", day], tool=mock_tool)
        assert bool(conv.run.state.vars["day"].value) is taken


def _leaves(verdict: str, *more: str) -> tuple[FlowConversation, list[str], list]:
    flow, events = _hotel(), []
    flow["nodes"].append({"id": "bye", "type": "end", "say": "Goodbye.", "global": {"condition": "They are done"}})
    conv, said = _run(flow, ["[] Which room?", "[set room=twin] Let me check.", "[] It is 220 dollars.", "[set book=open; go bye] Bye.", verdict, *more],
                      ["A twin", "That's all, thanks", *(["That's all, thanks"] if more else [])], events, tool=mock_tool)
    return conv, said, events


def test_a_caller_who_takes_it_as_settled_is_asked_once_more():
    conv, said, events = _leaves("UNDONE")
    assert said[-1] == "Shall I book the twin room?" and conv.run.state.ended is None
    conv, said, events = _leaves("UNDONE", "[set book=open; go bye] Bye.")     # and then let go
    assert conv.run.state.ended == "bye" and "book" not in _tools(events)


def test_a_detail_noted_beside_the_goodbye_does_not_drop_the_question():
    """"Shall I cancel the appointment?", "nothing else, cheers": noted as what they wanted next, so nobody asked whether they
    took it as done. The call ended on "Of course", and nothing was cancelled."""
    flow, events = _hotel(), []
    flow["variables"].append({"id": "next", "description": "What they want next", "type": "text"})
    flow["nodes"].append({"id": "bye", "type": "end", "say": "Goodbye.", "global": {"condition": "They are done"}})
    conv, said = _run(flow, ["[] Which room?", "[set room=twin] Let me check.", "[] It is 220 dollars.", "[set book=open; set next=nothing; go bye] Bye.", "UNDONE"],
                      ["A twin", "nothing else, cheers"], events, tool=mock_tool)
    assert said[-1] == "Shall I book the twin room?" and conv.run.state.ended is None
    conv, _ = _run(flow, ["[] Which room?", "[set room=twin] Let me check.", "[] It is 220 dollars.", "[set book=open; set room=double; go bye] Bye.", "UNDONE"],
                   ["A twin", "a double, bye"], tool=mock_tool)      # about the room itself: that is something else said
    assert conv.run.state.ended == "bye"


@pytest.mark.parametrize("verdict", ["LEAVE", "", "no idea"])
def test_a_caller_who_leaves_it_is_let_go(verdict):
    conv, said, events = _leaves(verdict)
    assert conv.run.state.ended == "bye" and "book" not in _tools(events)


def test_a_change_the_system_cannot_make_is_not_offered_as_a_second_one():
    said, events = _twice("[stays] I can't change that one here, so it stays as it is. The desk can.")
    assert said[2].endswith("I can't change that one here, so it stays as it is. The desk can. ") and "Shall I" not in said[2]
    assert _tools(events) == ["check", "book"]      # nothing is looked up for it, and their "Yes" to that books nothing


def test_a_no_that_was_only_a_goodbye_is_asked_once_more():
    flow, events = _hotel(), []
    flow["nodes"].append({"id": "bye", "type": "end", "say": "Goodbye.", "global": {"condition": "They are done"}})
    for verdict, ended in (("UNDONE", None), ("LEAVE", "bye")):
        conv, said = _run(flow, ["[] Which room?", "[set room=twin] Let me check.", "[] It is 220 dollars.", "[set book=no; go bye] Bye.", verdict, "[set book=yes] Booking.", "[] Booked."],
                          ["A twin", "nice one, bye"], events, tool=mock_tool)
        assert conv.run.state.ended == ended and (ended or said[-1] == "Shall I book the twin room?")


def test_no_call_ends_on_an_answer_nobody_expected():
    flow = _hotel()
    flow["nodes"].append({"id": "bye", "type": "end", "say": "Goodbye."})
    flow["nodes"][4].update(edges=[{"to": "need", "condition": {"type": "prompt", "text": "They want another room"}}], else_edge={"to": "bye"})
    start = ["[] Which room?", "[set room=twin] Let me check.", "[] It is 220 dollars.", "[set book=yes] Booking.", "[] It is booked. Anything else?"]
    for wrote, ended in (("[stay] We are open at weekends.", None), ("[go bye] Thanks.", "bye")):
        conv, said = _run(flow, [*start, wrote], ["A twin", "Yes", "Are you open this weekend?"], tool=mock_tool)
        assert conv.run.state.ended == ended


@pytest.mark.parametrize("verdict, taken", [("GONE", False), ("FINE", True), ("", True)])
def test_a_day_gone_by_is_noted_only_where_it_can_be_one(verdict, taken):
    flow, events = _hotel(), []
    flow["variables"].append({"id": "day", "description": "The day, as YYYY-MM-DD", "type": "text", "question": "Which day?"})
    flow["nodes"][0].update(collects=["room", "day"])
    conv, said = _run(flow, ["[] Which room?", "[set day=2020-01-02] Thank you.", verdict, "[] That day has gone. Which day do you mean?"],
                      ["2 January 2020"], events, tool=mock_tool)
    assert bool(conv.run.state.vars["day"].value) is taken
    assert taken or "Thank you" not in said[-1]


def test_what_was_refused_is_nothing_to_change():
    flow, events = _hotel(), []
    flow["tools"][1]["mock"]["default"] = {"booked": False}
    _run(flow, ["[] Which room?", "[set room=twin] Let me check.", "[] It is 220 dollars.", "[set book=yes] Booking.", "[] That did not work.",
                "[set room=double; go need] Checking.", "[] It is 220 dollars."], ["A twin", "Yes", "A double then"], events, tool=mock_tool)
    assert "done_before" not in [e["type"] for e in events] and _tools(events) == ["check", "book", "check"]


def _quoted() -> dict:
    """The hotel, with no lookup, and a step before the booking that tells the price and asks for the guest's name."""
    flow = _hotel()
    flow["variables"].append({"id": "name", "description": "The caller's name", "type": "text", "question": "Your name?"})
    flow["nodes"][2].update(collects=["name"], instruction={"type": "prompt", "text": "Tell them the price, 220 dollars. Then ask for their name."},
                            edges=[{"to": "book_room", "condition": {"type": "equation", "match": "all", "rules": [["name", "exists"]]}}])
    flow["nodes"][2].pop("always_edge")
    flow["nodes"][0]["edges"][0]["to"] = "quote"
    flow["nodes"] = [n for n in flow["nodes"] if n["id"] != "check_room"]
    return flow


@pytest.mark.passed_steps
@pytest.mark.parametrize("told, heard", [("The twin is 220 dollars a night.", True), ("NOTHING", False), ("Nothing.", False),
                                         ("Shall I tell you the price?", False), ("", False)])
def test_what_a_passed_step_had_to_tell_is_told_before_the_yes(told, heard):
    events = []
    conv, said = _run(_quoted(), ["[] Which room?", "[set room=twin; set name=Ana] Let me check.", told], ["A twin, for Ana"],
                      events, tool=mock_tool)
    assert said[-1].endswith("Shall I book the twin room?")
    assert (told in said[-1] if heard else said[-1].split() == "Let me check. Shall I book the twin room?".split()), said
    assert ("told_passed" in [e["type"] for e in events]) is heard


@pytest.mark.passed_steps
def test_what_a_passed_step_told_is_told_again_only_when_it_changed():
    st = CallState(load_flow(_quoted()))
    st.vars["room"].value, st.passed_over = "twin", ["quote", "quote"]
    assert st.to_tell() == ["quote"]
    st.told = {"quote": {"room": "twin"}}
    assert st.to_tell() == []
    st.vars["room"].value = "double"
    assert st.to_tell() == ["quote"]
    st.told = {"quote": None}
    assert st.to_tell() == []


@pytest.mark.parametrize("value, description, taken", [
    ("next week", "The day; leave it empty until they have picked one single day", False),
    ("sometime next month", "One calendar day for the visit", False),
    ("next week Tuesday", "One calendar day for the visit", True),
    ("week of 2027-01-04", "One calendar day for the visit", True),
    ("tomorrow", "One calendar day for the visit", True),
    ("next week", "Which day or days suit them", True),
    ("next week", "One day, or next week when they do not mind", True),
])
def test_a_week_is_not_one_day(value, description, taken):
    flow = _hotel()
    flow["variables"].append({"id": "day", "description": description, "type": "text", "question": "Which day?"})
    flow["nodes"][0]["collects"] = ["room", "day"]
    st = CallState(load_flow(flow))
    st.apply_values([("set", "day", value)])
    assert bool(st.vars["day"].value) is taken and ("day" in st.not_taken) is not taken


@pytest.mark.parametrize("asked, answer, settled", [
    ("There are two. Shall I book the 11:00 am for you?", "Yes", True),
    ("There are two. Shall I book the 11:00 am for you?", "No", False),
    ("There are two. Shall I book the 11:00 am for you?", "Yes, but make it 12", False),
    ("I have 11:00 am. Which would you like?", "Yes", False),
    ("Would 11:00 am or 2:00 pm suit you?", "Yes", False),
])
def test_a_yes_to_the_very_value_is_its_read_back(asked, answer, settled):
    flow = _hotel()
    flow["variables"].append({"id": "time", "description": "The time", "type": "enum", "options": ["11:00 am", "2:00 pm"], "confirm": True,
                              "question": "What time?"})
    flow["nodes"][0].update(collects=["room", "time"], components=[{"type": "buttons", "fills": ["time"], "options": ["11:00 am", "2:00 pm"]}])
    st = CallState(load_flow(flow))
    st.node, st.just_asked, st.just_said = "need", asked, answer
    st.apply_values([("set", "time", "11:00 am")])
    assert (st.vars["time"].status == "done") is settled


@pytest.mark.passed_steps
def test_a_price_they_have_heard_is_not_told_again():
    conv, said = _run(_quoted(), ["[] Which room? They are 220 dollars.", "[set room=twin; set name=Ana] Let me check.", "The twin is 220 dollars."],
                      ["A twin, for Ana"], tool=mock_tool)
    assert "220" not in said[-1] and said[-1].endswith("Shall I book the twin room?")


@pytest.mark.parametrize("description, optional", [
    ("The dog size if the pet is a dog, otherwise leave blank.", True), ("The delivery address, or blank for pickup.", True), ("Leave this empty unless it is a dog", True), ("Optional note", True),
    ("The day; leave it empty until they have picked one", False), ("When they leave the house", False), ("The name", False)])
def test_what_may_be_left_blank_is_optional(description, optional):
    assert is_optional(description) is optional


def test_a_canned_reply_repeats_what_was_sent():
    tool = {"id": "book", "url": "https://example.com/x", "mock": {"default": {"slot": "{{slot}}", "more": [{"n": 1, "who": "{{name}}"}]}}}
    assert asyncio.run(mock_tool(tool, {"slot": "Friday"})) == {"slot": "Friday", "more": [{"n": 1, "who": ""}]}


def _two_ways() -> dict:
    """A menu with a branch that books and one that moves a booking, and a way back to the menu after each."""
    flow = _hotel()
    is_ = lambda var, value, to: {"to": to, "condition": {"type": "equation", "match": "all", "rules": [[var, "==", value]]}}
    flow["variables"].append({"id": "wants", "description": "What they want", "type": "enum", "options": ["book", "move"], "question": "Book or move?"})
    flow["tools"].append({**flow["tools"][1], "id": "move", "description": "Moves a booking to another room", "question": "Shall I move it to the {{room}} room?"})
    flow["nodes"] += [
        {"id": "menu", "type": "conversation", "instruction": {"type": "prompt", "text": "Ask what they want."}, "collects": ["wants"],
         "edges": [is_("wants", "book", "need"), is_("wants", "move", "move_to")]},
        {"id": "move_to", "type": "conversation", "instruction": {"type": "prompt", "text": "Ask which room instead."}, "collects": ["room"],
         "always_edge": {"to": "move_it"}},
        {"id": "move_it", "type": "function", "tool": "move", "args": {"room": "{{room}}"}, "else_edge": {"to": "booked"}}]
    flow["nodes"][4]["edges"] = [{"to": "menu", "condition": {"type": "prompt", "text": "They want something else"}}]
    flow["start_node_id"] = "menu"
    return flow


def test_a_change_goes_to_the_tool_that_makes_it_and_not_to_a_second_booking():
    events = []
    conv, said = _run(_two_ways(), ["[] Book or move?", "[set wants=book; set room=twin] Let me check.", "[] It is 220 dollars.", "[set book=yes] Booking.",
                                "[] It is booked.", "[set room=double; go need] I'll book that.", "[MADE, OTHER, MOVE]",
                                "[set wants=move; set room=double] Sure.", "[] Anything else?"],
                      ["Book a twin", "Yes", "Make that a double", "Yes"], events, tool=mock_tool)
    assert next(e for e in events if e["type"] == "change_by")["ways"] == ["set wants=move"]
    assert said[2].endswith("Shall I move it to the double room?") and "book that" not in said[2], said
    assert _tools(events).count("book") == 1


def test_the_same_question_is_not_asked_for_ever():
    seen = []

    def model(system, messages, m):
        seen.append("The call is not getting any further" in system)

        async def gen():
            yield "[stay] I can't look without it. What is your email?" if len(seen) < 4 else "[stay] I can't look without it, so that is as far as I get here."
        return gen()

    async def said(pieces):
        return "".join([p async for p in pieces])

    conv = FlowConversation(load_flow(_flow()), "voice", stream=model)
    asyncio.run(said(conv.start()))
    last = [asyncio.run(said(conv.send("outage"))) for _ in range(3)][-1]
    assert seen == [False, False, False, True]
    assert "?" not in last


@pytest.mark.passed_steps
def test_a_step_left_before_its_words_has_not_told_them():
    flow = _quoted()
    st = CallState(load_flow(flow))
    st.passed_over = []
    conv, said = _run(flow, ["[] Which room?", "[set room=twin; set name=Ana] Thanks.", "It costs 220 dollars."], ["A twin for Ana"], tool=mock_tool)
    assert "220" in said[-1] and conv.state.passed_over == []


@pytest.mark.parametrize("args, asked", [
    ({"pet": "cat", "size": "", "on": "555"}, "Shall I book the cat on 555?"),
    ({"pet": "dog", "size": "small", "on": "555"}, "Shall I book the small dog on 555?"),
    ({"pet": "cat", "size": "", "on": ""}, "Book: pet cat. Shall I?")])
def test_a_detail_left_blank_leaves_no_hole_in_the_question(args, asked):
    assert wording({"id": "book", "question": "Shall I book the {{size}} {{pet}} on {{on}}?"}, args, "{request}. Shall I?") == asked


def test_what_was_noted_says_which_branch_a_made_up_step_meant():
    flow = _two_ways()
    flow["variables"].append({"id": "why", "description": "Why they move", "type": "text", "question": "Why?"})
    flow["nodes"][-2]["collects"] = ["room", "why"]
    events = []
    conv, said = _run(flow, ["[] Book or move?", "[set wants=book] Which room?", "[set why=noise; go moving_desk] I have passed that on.", "[] Which room?"],
                      ["Book", "Move my old one instead, it is noisy"], events, tool=mock_tool)
    assert conv.state.node == "move_to" and "passed that on" not in said[-1], said


@pytest.mark.parametrize("value, found, none_of_them", [
    ("4:30 pm", "10:00 am, 2:00 pm, 6:15 pm", True), ("2 pm", "10:00 am, 2:00 pm, 6:15 pm", False), ("2:00 am", "2:00 pm", True),
    ("2 pm", "Tomorrow 1 to 3 pm", False), ("the afternoon", "10:00 am", False), ("after 4 pm", "6:15 pm", False),
    ("4:30", "10:00 am", False), ("4:30 pm", "", False), ("4:30 pm", "Monday and Tuesday", False)])
def test_a_time_that_is_none_of_those_found(value, found, none_of_them):
    assert not_one_of_the_times(value, found) is none_of_them


def test_a_time_from_an_earlier_list_is_not_booked_though_the_model_says_it_fits():
    flow = _hotel()
    flow["variables"].append({"id": "at_time", "description": "The time", "type": "text", "question": "Which time?"})
    flow["tools"][0]["mock"]["default"] = {"price": "10:00 am, 2:00 pm"}
    flow["nodes"][2].update(instruction={"type": "prompt", "text": "Offer {{price}}."}, collects=["at_time"])
    events = []
    conv, said = _run(flow, ["[] Which room?", "[set room=twin; set at_time=4:30 pm] Let me check.", "[set fits=yes] 4:30 works.",
                             "[] 4:30 is not free. 10:00 am or 2:00 pm?"], ["A twin at 4:30 pm"], events, tool=mock_tool)
    assert said[-1].endswith("10:00 am or 2:00 pm?") and "works" not in said[-1] and not conv.state.vars["at_time"].value


def test_a_step_that_only_tells_asks_for_the_yes_that_follows_it():
    flow = _hotel()
    flow["nodes"][0]["edges"][0]["to"] = "quote"        # no lookup: the step that tells is reached by the caller's words alone
    flow["nodes"] = [n for n in flow["nodes"] if n["id"] != "check_room"]
    flow["nodes"].append({"id": "bye", "type": "end", "say": "Goodbye.", "global": {"condition": "They are done"}})
    events = []
    conv, said = _run(flow, ["[] Which room?", "[set room=twin] A twin has two beds.", "[set book=yes] Booking.", "[] It is booked."],
                      ["A twin", "Yes"], events, tool=mock_tool)
    assert said[0].endswith("A twin has two beds. Shall I book the twin room?") and _tools(events) == ["book"]
    conv, said = _run(flow, ["[] Which room?", "[set room=twin] A twin has two beds. Is that all right?"], ["A twin"], tool=mock_tool)
    assert said[0].endswith("Is that all right?")      # it asked something itself: the yes is asked for in the next reply


def test_what_a_steps_buttons_list_is_what_it_shows():
    flow = _hotel()
    flow["variables"].append({"id": "at_time", "description": "The time", "type": "text", "question": "Which time?"})
    flow["nodes"][2].update(instruction={"type": "prompt", "text": "Offer the times."}, collects=["at_time"],
                            components=[{"type": "buttons", "fills": ["at_time"], "options": "{{price}}"}])
    st = CallState(load_flow(flow))
    assert st.shows(st.nodes["quote"]) == {"price"}


def test_a_reply_that_notes_where_the_call_goes_by_itself_is_still_said():
    """After the lookup the model told the price and noted the step that follows by itself, every time it was asked. Its words
    were dropped for it each time, and the caller heard "Sorry, I lost that. Could you say it again?" (2027-01-01)."""
    conv, said = _run(_hotel(), ["[] Which room?", "[set room=twin] Checking.", *["[go book_room] A twin is 220 dollars."] * 4],
                      ["A twin"], tool=mock_tool)
    assert said[0].endswith("A twin is 220 dollars. Shall I book the twin room?")


def _school() -> dict:
    """Lessons are booked with a name and a phone number. A learner running late says who and where they are, at any point."""
    def step(nid, collects, to, **more):
        return {"id": nid, "type": "conversation", "instruction": {"type": "prompt", "text": "Ask."}, "collects": collects,
                "else_edge": {"to": to}, **more}
    return {"id": "school", "name": "School", "global_prompt": "A driving school.", "start_node_id": "book", "channels": ["voice", "chat"],
            "variables": [{"id": v, "description": v, "type": "text", "question": f"What is the {v}?"} for v in ("name", "phone", "place")],
            "tools": [{"id": "tell", "description": "Tell the instructor", "url": "https://example.com/x",
                       "parameters": {"name": "Name", "place": "Place"}, "mock": {"default": {"ok": True}}}],
            "nodes": [step("book", ["name", "phone"], "done"),
                      step("late", ["name", "place"], "tell_step", **{"global": {"condition": "They are running late"}}),
                      {"id": "tell_step", "type": "function", "tool": "tell", "args": {"name": "{{name}}", "place": "{{place}}"},
                       "else_edge": {"to": "done"}},
                      {"id": "done", "type": "conversation", "instruction": {"type": "prompt", "text": "Say it is done."}, "edges": []}]}


def test_a_detail_given_for_the_first_time_corrects_nothing():
    """A caller left the booking step with nothing given, said they were running late, and gave a phone number with where they were.
    The booking step asks for a phone number too, so the call was taken back to it as if they had corrected one (2027-01-01)."""
    events = []
    _run(_school(), ["[go late] Where are you?", "[set name=Nia; set phone=5551234; set place=car park; go tell_step] One moment.", "[] Done."],
         ["I'm late for a lesson", "Nia, 5551234, in the car park"], events, tool=mock_tool)
    assert _tools(events) == ["tell"]


def test_a_request_with_everything_given_and_never_sent_is_named_to_the_model():
    """"Arriving late, and I left a fleece": one was sent, and the caller was told the other had been logged too (2027-01-01)."""
    st = CallState(load_flow(_school()))
    st.enter("book")
    assert st.not_sent_yet() == [] and "Asked for and not done" not in system_prompt(st)
    st.vars["name"], st.vars["place"] = Var("Nia", DONE), Var("car park", DONE)
    assert st.not_sent_yet() == [("Tell the instructor", ["go late"])]
    assert "- Tell the instructor Not sent. To do it: go late" in system_prompt(st)
    st.tool_results.append({"tool": "tell", "args": {"name": "Nia", "place": "car park"}, "result": {"ok": True}})
    assert st.not_sent_yet() == []


def test_a_step_after_a_job_is_told_what_to_do_with_a_second_request():
    st = CallState(load_flow(_hotel()))
    st.enter("need")
    assert "# After a job" not in system_prompt(st)
    st.enter("booked")
    assert "# After a job\nPeople ask for two things at once." in system_prompt(st)
    own = {**_hotel(), "rules": {"after_a_job": "One thing a call."}}       # the agent's own words for it
    st = CallState(load_flow(own))
    st.enter("booked")
    assert "# After a job\nOne thing a call." in system_prompt(st)


def test_the_reply_after_a_job_may_note_a_second_request_that_has_everything():
    """Told only to start with [], the model said "I'll log your lost property next", wrote no note, and nothing was logged."""
    flow = _school()
    flow["nodes"][0]["else_edge"] = {"to": "book_step"}
    flow["nodes"].insert(1, {"id": "book_step", "type": "function", "tool": "book", "args": {"name": "{{name}}", "phone": "{{phone}}"},
                             "else_edge": {"to": "done"}})
    flow["tools"].append({"id": "book", "description": "Book a lesson", "url": "https://example.com/x",
                          "parameters": {"name": "Name", "phone": "Phone"}, "mock": {"default": {"ok": True}}})
    events = []
    conv, said = _run(flow, ["[set name=Nia; set phone=5551234; set place=car park] One moment.", "[go late] And I will tell them."],
                      ["Book me in, Nia, 5551234, and tell my instructor I am in the car park"], events, tool=mock_tool)
    assert _tools(events) == ["book"] and conv.state.node == "late"
    st = CallState(load_flow(flow))
    st.enter("done")
    st.vars["name"], st.vars["place"] = Var("Nia", DONE), Var("car park", DONE)
    assert 'write [go late] instead of saying you will do it' in system_prompt(st, recorded=True)


def test_a_step_that_collects_details_is_not_handed_over_before_it_has_them():
    """Three steps that each collect details and always move on ran ahead of their own questions."""
    flow = _school()
    flow["nodes"][0]["always_edge"] = {"to": "late"}
    flow["nodes"][0].pop("else_edge", None)
    st = CallState(load_flow(flow))
    st.enter("book")
    assert st.hand_over() is None and st.node == "book"
    for v in st.cur()["collects"]:
        st.vars[v] = Var("x", DONE)
    assert st.hand_over() == "late"


def test_a_detail_given_again_for_a_new_job_does_not_go_back_to_the_job_that_was_left():
    """Find a booking by phone, give up, book a new one: the phone for the new one ran the old lookup again."""
    def step(nid, collects, to, **more):
        return {"id": nid, "type": "conversation", "instruction": {"type": "prompt", "text": "Ask."}, "collects": collects,
                "else_edge": {"to": to}, **more}
    flow = _school()
    flow["nodes"] = [step("find", ["phone"], "done"),
                     step("new", ["name"], "slot", **{"global": {"condition": "They want a new booking"}}),
                     step("slot", ["place"], "done"),
                     {"id": "done", "type": "conversation", "instruction": {"type": "prompt", "text": "Say it is done."}, "edges": []}]
    flow["start_node_id"], flow["tools"] = "find", []
    st = CallState(load_flow(flow))
    st.enter("find")
    st.transition([("set", "phone", "0000")])
    assert st.node == "done"
    st.transition([("go", "new")])
    assert st.node == "new" and st.job == "new"
    st.transition([("set", "name", "Tom")])
    assert st.node == "slot"
    _, why = st.transition([("set", "phone", "07444555666")])       # theirs, for the new booking
    assert why != "correction" and st.node == "slot" and st.vars["phone"].value == "07444555666"
    _, why = st.transition([("set", "name", "Tim")])                # a real correction, inside the job they are in
    assert why == "correction"


def test_going_back_to_the_start_of_a_job_with_a_later_steps_details_carries_on():
    """After a side question the model named the booking's first step and gave the time and name: the call was held there."""
    def step(nid, collects, to, **more):
        return {"id": nid, "type": "conversation", "instruction": {"type": "prompt", "text": "Ask."}, "collects": collects,
                "else_edge": {"to": to}, **more}
    flow = _school()
    flow["nodes"] = [step("new", ["name"], "slot", **{"global": {"condition": "They want a booking"}}),
                     step("slot", ["place"], "last"),
                     step("other", [], "new", **{"global": {"condition": "They ask about something we do not do"}}),
                     step("last", ["phone"], "done"),
                     {"id": "done", "type": "conversation", "instruction": {"type": "prompt", "text": "Say it is done."}, "edges": []}]
    flow["start_node_id"], flow["tools"] = "new", []
    st = CallState(load_flow(flow))
    st.enter("new")
    st.transition([("set", "name", "Ava")])
    st.transition([("go", "other")])
    assert st.node == "other"
    st.transition([("set", "place", "11 am"), ("go", "new")])
    assert st.node == "last"                       # not held at "new", and not at "slot": both have what they collect
    st = CallState(load_flow(flow))
    st.enter("new")
    st.transition([("set", "name", "Ava")])
    st.transition([("set", "place", "11 am")])
    st.transition([("go", "new")])                 # "can we start again?": nothing new given, so it stops there to ask
    assert st.node == "new"


def test_a_step_does_not_lead_to_a_lookup_that_needs_what_it_is_still_asking_for():
    flow = _school()
    flow["nodes"][0] = {"id": "book", "type": "conversation", "instruction": {"type": "prompt", "text": "Ask."},
                        "collects": ["name", "place"],
                        "edges": [{"id": "e", "to": "tell_step", "condition": {"type": "equation", "match": "all", "rules": [["name", "!=", "nobody"]]}}],
                        "else_edge": {"to": "done"}}
    st = CallState(load_flow(flow))
    st.enter("book")
    st.transition([("set", "name", "Nia")])
    assert st.node == "book"                 # the place is still to come, and the step ahead sends it
    st.transition([("set", "place", "car park")])
    assert st.node == "tell_step"
    st = CallState(load_flow(flow))
    st.enter("book")
    st.transition([("set", "name", "nobody")])
    assert st.node == "book"                 # and the other way out still waits for the step's details, as before


def test_a_way_noted_together_with_a_yes_is_taken_once_the_request_is_sent():
    """"Yes, book it, and I am running late": the way to the second thing was dropped with the yes."""
    flow = _school()
    flow["nodes"][0]["else_edge"] = {"to": "book_step"}
    flow["nodes"].insert(1, {"id": "book_step", "type": "function", "tool": "book", "args": {"name": "{{name}}", "phone": "{{phone}}"},
                             "else_edge": {"to": "done"}})
    flow["tools"].append({"id": "book", "description": "Book a lesson", "url": "https://example.com/x", "ask_first": True,
                          "parameters": {"name": "Name", "phone": "Phone"}, "mock": {"default": {"ok": True}}})
    events = []
    conv, said = _run(flow, ["[set name=Nia; set phone=5551234] Thanks.", "[set book=yes; go late] One moment.", "[] Booked."],
                      ["Book me in, Nia, 5551234", "Yes, and I am running late"], events, tool=mock_tool)
    assert _tools(events) == ["book"] and conv.state.node == "late"


def test_a_detail_the_next_step_asks_for_is_not_a_correction_of_an_earlier_step():
    """No booking under that number; "then ring me on this other one" is the call back's number, not a new lookup."""
    def step(nid, collects, to):
        return {"id": nid, "type": "conversation", "instruction": {"type": "prompt", "text": "Ask."}, "collects": collects,
                "else_edge": {"to": to}}
    flow = _school()
    flow["nodes"] = [step("find", ["phone"], "none"),
                     {"id": "none", "type": "conversation", "instruction": {"type": "prompt", "text": "Say none was found."},
                      "edges": [{"to": "ring", "condition": {"type": "prompt", "text": "They want a call back"}}]},
                     step("ring", ["name", "phone"], "done"),
                     {"id": "done", "type": "conversation", "instruction": {"type": "prompt", "text": "Say it is done."}, "edges": []}]
    flow["start_node_id"], flow["tools"] = "find", []
    st = CallState(load_flow(flow))
    st.enter("find")
    st.transition([("set", "phone", "0000")])
    assert st.node == "none"
    _, why = st.transition([("set", "name", "Leah"), ("set", "phone", "0499000000"), ("go", "ring")])
    assert why != "correction" and st.node == "done" and st.vars["phone"].value == "0499000000"
    st = CallState(load_flow(flow))
    st.enter("find")
    st.transition([("set", "phone", "0000")])
    _, why = st.transition([("set", "phone", "0499000000")])       # no step named: it is the number to look up
    assert why == "correction"


def test_a_move_to_a_real_step_that_cannot_be_reached_turns_at_the_earlier_choice():
    """"Jo is collecting, and I will be 20 minutes late": with the collection logged, the model noted the minutes and named the
    step that follows the late log. The call stayed where it was and nothing was logged."""
    def say(nid, edges=()):
        return {"id": nid, "type": "conversation", "instruction": {"type": "prompt", "text": "Say it is done."}, "edges": list(edges)}
    flow = _school()
    flow["variables"] += [{"id": "want", "description": "What they want", "type": "enum", "options": ["collect", "late"], "question": "What for?"},
                          {"id": "minutes", "description": "How late", "type": "text", "question": "How late?"}]
    flow["tools"] = [{"id": t, "description": t, "url": "https://example.com/x", "changes": True, "parameters": {p: p},
                      "mock": {"default": {"ok": True}}} for t, p in (("collect", "name"), ("late", "minutes"))]
    flow["nodes"] = [
        {"id": "menu", "type": "conversation", "instruction": {"type": "prompt", "text": "Ask."}, "collects": ["want"],
         "edges": [{"to": f"{w}_details", "condition": {"type": "equation", "match": "all", "rules": [["want", "==", w]]}} for w in ("collect", "late")]},
        {"id": "collect_details", "type": "conversation", "instruction": {"type": "prompt", "text": "Ask."}, "collects": ["name"], "else_edge": {"to": "collect_send"}},
        {"id": "collect_send", "type": "function", "tool": "collect", "args": {"name": "{{name}}"}, "else_edge": {"to": "collect_done"}},
        say("collect_done", [{"to": "menu", "condition": {"type": "prompt", "text": "They want something else"}}]),
        {"id": "late_details", "type": "conversation", "instruction": {"type": "prompt", "text": "Ask."}, "collects": ["minutes"], "else_edge": {"to": "late_send"}},
        {"id": "late_send", "type": "function", "tool": "late", "args": {"minutes": "{{minutes}}"}, "else_edge": {"to": "late_done"}},
        say("late_done")]
    flow["start_node_id"] = "menu"
    events = []
    conv, _ = _run(flow, ["[set want=collect] Who?", "[set name=Jo] One moment.", "[] Logged. How late?",
                          "[set minutes=20; go late_done] I'll log that.", "[] Logged."],
                   ["Jo is collecting and I'll be late", "Jo", "20 minutes"], events, tool=mock_tool)
    assert _tools(events) == ["collect", "late"] and conv.state.node == "late_done"


def test_a_detail_of_another_way_noted_with_no_move_at_a_step_that_asks_nothing_turns_there():
    """The same with no move written: "and the school car for my test", "yes, I have had ten hours", noted where the first
    request had just been done. "Your test car request is in" was said, and nothing was sent."""
    def say(nid, edges=()):
        return {"id": nid, "type": "conversation", "instruction": {"type": "prompt", "text": "Say it is done."}, "edges": list(edges)}
    flow = _school()
    flow["variables"] += [{"id": "want", "description": "What they want", "type": "enum", "options": ["collect", "late"], "question": "What for?"},
                          {"id": "minutes", "description": "How late", "type": "text", "question": "How late?"}]
    flow["tools"] = [{"id": t, "description": t, "url": "https://example.com/x", "changes": True, "parameters": {p: p},
                      "mock": {"default": {"ok": True}}} for t, p in (("collect", "name"), ("late", "minutes"))]
    flow["nodes"] = [
        {"id": "menu", "type": "conversation", "instruction": {"type": "prompt", "text": "Ask."}, "collects": ["want"],
         "edges": [{"to": f"{w}_details", "condition": {"type": "equation", "match": "all", "rules": [["want", "==", w]]}} for w in ("collect", "late")]},
        {"id": "collect_details", "type": "conversation", "instruction": {"type": "prompt", "text": "Ask."}, "collects": ["name"], "else_edge": {"to": "collect_send"}},
        {"id": "collect_send", "type": "function", "tool": "collect", "args": {"name": "{{name}}"}, "else_edge": {"to": "collect_done"}},
        say("collect_done", [{"to": "menu", "condition": {"type": "prompt", "text": "They want something else"}}]),
        {"id": "late_details", "type": "conversation", "instruction": {"type": "prompt", "text": "Ask."}, "collects": ["minutes"], "else_edge": {"to": "late_send"}},
        {"id": "late_send", "type": "function", "tool": "late", "args": {"minutes": "{{minutes}}"}, "else_edge": {"to": "late_done"}},
        say("late_done")]
    flow["start_node_id"] = "menu"
    events = []
    conv, _ = _run(flow, ["[set want=collect] Who?", "[set name=Jo] One moment.", "[] Logged. How late?",
                          "[set minutes=20; stay] I'll log that.", "[] Logged."],
                   ["Jo is collecting and I'll be late", "Jo", "20 minutes"], events, tool=mock_tool)
    assert _tools(events) == ["collect", "late"] and conv.state.node == "late_done"


def _two_requests() -> dict:
    """Two requests off one choice, each asking the name, each sending its own."""
    flow = _school()
    flow["variables"] += [{"id": "want", "description": "What they want", "type": "enum", "options": ["collect", "running late"], "question": "What for?"},
                          {"id": "word", "description": "Password", "type": "text", "question": "The password?"},
                          {"id": "minutes", "description": "How late", "type": "text", "question": "How late?"}]
    flow["tools"] = [{"id": t, "description": t, "url": "https://example.com/x", "changes": True, "parameters": {p: p},
                      "mock": {"default": {"ok": True}}} for t, p in (("collect", "name"), ("late", "minutes"))]
    ask = {"type": "conversation", "instruction": {"type": "prompt", "text": "Ask."}}
    flow["nodes"] = [
        {"id": "menu", **ask, "collects": ["want"],
         "edges": [{"to": f"{to}_details", "condition": {"type": "equation", "match": "all", "rules": [["want", "==", w]]}}
                   for w, to in (("collect", "collect"), ("running late", "late"))]},
        {"id": "collect_details", **ask, "collects": ["name"], "else_edge": {"to": "collect_word"}},
        {"id": "collect_word", **ask, "collects": ["word"], "else_edge": {"to": "collect_send"}},
        {"id": "collect_send", "type": "function", "tool": "collect", "args": {"name": "{{name}}"}, "else_edge": {"to": "done"}},
        {"id": "late_details", **ask, "collects": ["name", "minutes"], "else_edge": {"to": "late_send"}},
        {"id": "late_send", "type": "function", "tool": "late", "args": {"minutes": "{{minutes}}"}, "else_edge": {"to": "done"}},
        {"id": "done", "type": "conversation", "instruction": {"type": "prompt", "text": "Say it is done."}, "edges": []}]
    flow["start_node_id"] = "menu"
    return flow


def test_a_detail_noted_again_as_it_stands_beside_a_step_that_does_not_exist_turns_the_call_nowhere():
    """"Car", noted a second time with a made-up step, took a tow being booked for tomorrow to the breakdown steps: they ask
    what the vehicle is too, and a detail of another way used to be enough."""
    events = []
    conv, _ = _run(_two_requests(), ["[] What for?", "[set want=collect] Who?", "[set name=Jo] Thanks.", "[] The password?",
                                     "[set name=Jo; go check_it] One moment.", "[set word=kite] One moment.", "[] Logged."],
                   ["Jo is collecting", "Jo", "kite"], events, tool=mock_tool)
    assert not [e for e in events if e["type"] == "turn_worked_out"] and _tools(events) == ["collect"]


@pytest.mark.parametrize("named", ["late_details", "late_send", "Running late"])
def test_a_move_that_names_another_way_of_an_earlier_choice_turns_there(named):
    """"Yes, cancel it": the model named the step that "Cancel a job" leads to, from the middle of a booking. The move was
    refused, "I'll cancel the tow booked under 1111" was said, and nothing was cancelled."""
    events = []
    conv, _ = _run(_two_requests(), ["[] What for?", "[set want=collect] Who?", "[set name=Jo] Thanks.", "[] The password?",
                                     f"[go {named}] One moment.", "[] How late?", "[set minutes=20] One moment.", "[] Logged."],
                   ["Jo is collecting", "Jo", "no, I'm late", "20 minutes"], events, tool=mock_tool)
    assert _tools(events) == ["late"] and conv.state.vars["want"].value == "running late"


def test_a_goodbye_noted_beside_a_detail_of_another_way_given_for_the_first_time_turns_there():
    """"11:30 am", for the tow still to book, noted with go goodbye where the cancellation had just been done: the call
    ended on "I'll now set up a tow for tomorrow". A goodbye with nothing new beside it is one."""
    flow = _two_requests()
    flow["nodes"][-1]["else_edge"] = {"to": "bye"}
    flow["nodes"].append({"id": "bye", "type": "end", "say": "Bye."})
    start = ["[] What for?", "[set want=collect] Who?", "[set name=Jo] Thanks.", "[] The password?", "[set word=kite] One moment.", "[] Logged."]
    events = []
    conv, _ = _run(flow, start + ["[set minutes=20; go bye] I'll log that too. Bye.", "[] Logged."],
                   ["Jo is collecting", "Jo", "kite", "and I'll be 20 minutes late"], events, tool=mock_tool)
    assert _tools(events) == ["collect", "late"]
    events = []
    conv, _ = _run(flow, start + ["[set name=Jo; go bye] Bye."], ["Jo is collecting", "Jo", "kite", "that's all"], events, tool=mock_tool)
    assert _tools(events) == ["collect"] and conv.state.node == "bye"


@pytest.mark.parametrize("next_notes, sent", [("[set minutes=20] One moment.", ["collect", "late"]), ("[go bye] Bye.", ["collect"])])
def test_another_way_noted_together_with_a_yes_is_taken_with_their_next_words(next_notes, sent):
    """"Yes, cancel it, and I still need a tow tomorrow": the choice was changed at once while the cancellation ran, so it said
    one way and the call stood in the other. The tow was never booked, and once the call went to the breakdown steps. A
    plain goodbye after it is still one."""
    flow = _two_requests()
    flow["tools"][0]["ask_first"] = True
    flow["nodes"][-1]["else_edge"] = {"to": "bye"}
    flow["nodes"].append({"id": "bye", "type": "end", "say": "Bye."})
    events = []
    conv, _ = _run(flow, ["[] What for?", "[set want=collect] Who?", "[set name=Jo] Thanks.", "[] The password?", "[set word=kite] One moment.",
                          "[] Shall I log it?", "[set collect=yes; go late_details] One moment.", "[] Logged. How late?", next_notes,
                          "[] Logged too.", "[] Anything else?"],
                   ["Jo is collecting", "Jo", "kite", "yes, and I'll be late too", "20 minutes"], events, tool=mock_tool)
    kept = [e.get("kept") for e in events if e["type"] == "turn_worked_out"]
    assert _tools(events) == sent and kept == ([None, True] if len(sent) == 2 else [None])


def test_two_options_of_one_choice_noted_together_are_done_one_after_the_other():
    """"Cancel my tow, and I need one for tomorrow": both options were noted, the last won, and the cancellation was
    forgotten in 4 of 10. The first is taken; the other waits until that is done, through the steps that still ask."""
    events = []
    conv, _ = _run(_two_requests(), ["[] What for?", "[set want=collect; set want=running late; set name=Jo] One moment.", "[] The password?",
                                     "[set word=kite] One moment.", "[] Logged.", "[] Sure.", "[] How late?",
                                     "[set minutes=20] One moment.", "[] Logged too.", "[] Anything else?"],
                   ["Jo is collecting and I'll be late", "kite", "ok", "20 minutes"], events, tool=mock_tool)
    assert _tools(events) == ["collect", "late"] and [e["type"] for e in events].count("second_want_kept") == 1
    st = conv.state
    assert not st.second_want([("set", "want", "collect"), ("set", "want", "collect")]) and not st.second_want([("set", "want", "collect")])


def test_a_second_reply_that_names_the_step_that_has_just_run_is_said():
    """After the lookup ran, the model named it once more in front of "I found your appointment with Dana". Read as a
    move to a step that runs something, the words were thrown away each time and the caller heard the line for a lost
    turn."""
    events = []
    conv, said = _run(_two_requests(), ["[] What for?", "[set want=collect] Who?", "[set name=Jo] Thanks.", "[] The password?",
                                        "[set word=kite] One moment.", "[set word=kite; go collect_send] Logged for Jo."],
                      ["Jo is collecting", "Jo", "kite"], events, tool=mock_tool)
    assert "Logged for Jo." in said[-1] and not [e for e in events if e["type"] == "second_reply_held"]


@pytest.mark.parametrize("verdict, pressed", [("GOING", False), ("HERE", True)])
def test_the_question_of_a_step_is_not_pressed_on_a_caller_who_is_going(verdict, pressed):
    """"Bye" after "take care" got "Goodbye. Who is it for?": the step's question, added because the agent had stopped asking.
    It is still added for a caller who is waiting."""
    judged = []

    def model(system, messages, m):
        reply = "[] Take care."
        if system.startswith("You see the end of a conversation"):
            judged.append(messages[-1]["content"])
            reply = verdict
        elif not any(x["role"] == "user" for x in messages):
            reply = "[] What for?"
        elif messages[-1]["content"] == "collecting":
            reply = "[set want=collect] Who is it for?"

        async def gen():
            yield reply
        return gen()

    async def said(pieces):
        return "".join([p async for p in pieces])

    conv = FlowConversation(load_flow(_two_requests()), "voice", stream=model, tool=mock_tool)
    conv.turn.second_look = ""
    asyncio.run(said(conv.start()))
    asyncio.run(said(conv.send("collecting")))
    first = asyncio.run(said(conv.send("never mind")))      # put aside once: they were asked, and gave nothing
    conv.turn.second_look = "reader"
    last = asyncio.run(said(conv.send("bye")))
    assert "?" not in first and len(judged) == 1 and ("?" in last) == pressed


def test_a_lookup_of_the_way_they_left_is_not_run_again_for_a_detail_changed_on_the_other():
    """A phone number changed while booking a new tow ran the lookup of the cancellation they had finished with: "shall I
    cancel RL-4821?" was asked of a job nobody had named. On its own way it is still looked up again."""
    flow = _two_requests()
    flow["variables"].append({"id": "found", "description": "What was found", "type": "text"})
    flow["tools"].append({"id": "find", "description": "find", "url": "https://example.com/x", "parameters": {"name": "name"},
                          "response_variables": {"found": "found"}, "mock": {"default": {"found": "a bag"}}})
    flow["nodes"][2]["else_edge"] = {"to": "collect_find"}
    flow["nodes"].insert(3, {"id": "collect_find", "type": "function", "tool": "find", "args": {"name": "{{name}}"}, "else_edge": {"to": "collect_send"}})
    st = CallState(load_flow(flow))
    for vid, value in {"want": "running late", "name": "Jo", "word": "kite"}.items():
        st.store(vid, value)
    st.store("found", "a bag", ["name"])
    st.visited, st.node = ["menu", "collect_details", "collect_word", "collect_find", "collect_send", "done", "late_details"], "late_details"
    st.apply_values([("set", "name", "Joan")])
    assert not st.vars["found"].value and st.lost_lookup() is None
    st.node = "done"
    assert st.lost_lookup() == "collect_find"


def test_a_move_that_names_a_step_both_ways_lead_to_turns_the_call_nowhere():
    events = []
    conv, _ = _run(_two_requests(), ["[] What for?", "[set want=collect] Who?", "[set name=Jo; go done] Thanks.", "[] The password?"],
                   ["Jo is collecting", "Jo"], events, tool=mock_tool)
    assert conv.state.vars["want"].value == "collect" and not [e for e in events if e["type"] == "turn_worked_out"]


def test_words_that_are_no_date_are_not_taken_for_a_detail_declared_as_a_full_date():
    """"Next work day" was noted as the day and a job was booked for it. "Tomorrow" is turned into a date and taken."""
    flow = _school()
    flow["variables"].append({"id": "day", "description": "the day they want, stored as YYYY-MM-DD", "type": "text", "question": "Which day?"})
    flow["nodes"][0]["collects"] = ["day"]
    st = CallState(load_flow(flow))
    st.enter("book")
    st.apply_values([("set", "day", "next work day")])
    assert not st.vars["day"].value and "no date" in st.not_taken["day"][0]
    st.apply_values([("set", "day", "tomorrow")])
    assert st.vars["day"].value[:2] == "20" and "day" not in st.not_taken


def test_a_step_further_on_named_with_a_detail_of_this_step_missing_is_asked_for_again_and_told_which():
    """"Make it a builder skip", "yes, go ahead": the model named the booking step and left out its own check of the new
    size, which this step collects. It was never told, said "I'll book it, your order will be confirmed shortly", and
    nothing was booked."""
    flow = _school()
    flow["variables"] = [{"id": "size", "description": "size", "type": "text", "question": "Which size?"},
                         {"id": "fits", "description": "Whether the waste fits the size: you judge it", "type": "enum", "options": ["yes", "no"]},
                         {"id": "name", "description": "name", "type": "text", "question": "Your name?"}]
    flow["tools"] = [{"id": "book", "description": "Book the skip", "url": "https://example.com/x", "parameters": {"size": "Size", "name": "Name"},
                      "mock": {"default": {"ok": True}}}]
    flow["nodes"] = [
        {"id": "basics", "type": "conversation", "instruction": {"type": "prompt", "text": "Ask."}, "collects": ["size", "fits"],
         "edges": [{"to": "who", "condition": {"type": "equation", "match": "all", "rules": [["fits", "==", "yes"]]}}]},
        {"id": "who", "type": "conversation", "instruction": {"type": "prompt", "text": "Ask."}, "collects": ["name"], "else_edge": {"to": "book_step"}},
        {"id": "book_step", "type": "function", "tool": "book", "args": {"size": "{{size}}", "name": "{{name}}"}, "else_edge": {"to": "done"}},
        {"id": "done", "type": "conversation", "instruction": {"type": "prompt", "text": "Say it is done."}, "edges": []}]
    flow["start_node_id"] = "basics"
    events, told = [], []

    def model(system, messages, m):
        told.append(system)
        first = not any("It still needs: fits" in s for s in told)
        reply = ("[] Hi." if not any(x["role"] == "user" for x in messages) else
                 "[set size=mini; set name=Leon; go book_step] I'll book it." if first else
                 "[set size=mini; set name=Leon; set fits=yes; go who] One moment." if conv.state.node == "basics" else "[] It is booked.")

        async def gen():
            yield reply
        return gen()

    async def said(pieces):
        return "".join([p async for p in pieces])

    conv = FlowConversation(load_flow(flow), "voice", stream=model, tool=mock_tool)
    conv.run.on_event = events.append
    asyncio.run(said(conv.start()))
    asyncio.run(said(conv.send("a mini, I'm Leon")))
    assert _tools(events) == ["book"] and conv.state.node == "done"


def _claims(verdict: str, again: str = "[] I still need your name for that.") -> tuple[list[str], list]:
    """A booking the caller has not said yes to, the model told so, and its words checked before they are said."""
    flow, events, asked = _hotel(), [], []

    def model(system, messages, m):
        asked.append(system)
        judged = verdict if messages and any(w in messages[-1]["content"] for w in ("booked", "processed")) else "FINE"
        reply = (judged if system.startswith("You check one reply") else again if "# Your last words were not said" in system else
                 "[] Which room?" if not any(x["role"] == "user" for x in messages) else
                 "[set room=twin] Let me check." if messages[-1]["role"] == "user" else "[] Great, that's booked for you.")

        async def gen():
            yield reply
        return gen()

    async def said(pieces):
        return "".join([p async for p in pieces])

    conv = FlowConversation(load_flow(flow), "voice", stream=model, tool=mock_tool)
    conv.turn.claim_check = "reader"
    conv.run.on_event = events.append
    asyncio.run(said(conv.start()))
    return [asyncio.run(said(conv.send("A twin, and book it")))], events


def test_words_that_say_it_is_done_when_it_is_not_are_written_again():
    said, events = _claims("CLAIMS")
    assert "booked for you" not in said[0] and "I still need your name" in said[0]
    assert any(e["type"] == "claim_held" for e in events) and "book" not in _tools(events)


def test_words_that_say_it_again_the_second_time_are_not_said_either():
    said, events = _claims("CLAIMS", "[] It is being processed now.")
    assert "booked" not in said[0] and "processed" not in said[0] and [e.get("twice") for e in events if e["type"] == "claim_held"] == [None, True]


def test_words_that_claim_nothing_are_said_as_written():
    said, events = _claims("FINE")
    assert not any(e["type"] == "claim_held" for e in events) and "Great, that's booked for you." in said[0]
