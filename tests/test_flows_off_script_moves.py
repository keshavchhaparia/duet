"""What moves a call when the caller does not follow the flow (experiments/off_script, second round): a hand-off next to a
correction, details that belong to another branch, a step walked through again, notes written a little wrong."""

import json

import pytest

from duet.flows.flow_config import load_flow
from duet.flows.graph import CallState, note_ops, system_prompt
from tests.test_flows_off_script import Call, flow, has, step

SAYS_SO = {"type": "prompt", "text": "the caller says so"}


# ---- notes ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("notes, ops", [
    ("set team_size=18, timeline=this month; go contact", [("set", "team_size", "18"), ("set", "timeline", "this month"), ("go", "contact")]),
    ("set pet=She, set issue=off her food; stay", [("set", "pet", "She"), ("set", "issue", "off her food")]),
    ("set item=A1; unused=yes; go look", [("set", "item", "A1"), ("set", "unused", "yes"), ("go", "look")]),
    ("set day=Tuesday, stay", [("set", "day", "Tuesday")]),
    # A comma inside a value ends nothing.
    ("set address=12 Rowan Close, Elmwood; stay", [("set", "address", "12 Rowan Close, Elmwood")]),
    ("set reason=I was away, so set it back", [("set", "reason", "I was away, so set it back")]),
])
def test_a_note_ends_where_the_next_detail_begins(notes, ops):
    assert note_ops(notes) == ops


# ---- a hand-off beside a correction ----------------------------------------------------------------------------------

def clinic(**globals_):
    return load_flow({
        "id": "vet", "name": "Vet", "global_prompt": "You are Sam.", "start_node_id": "issue",
        "variables": [{"id": v, "description": v, "question": f"{v}?"} for v in ("issue", "species", "phone", "slot")],
        "nodes": [step("issue", "Ask what is wrong.", ["issue", "species"], else_edge={"to": "phone"}),
                  step("phone", "Ask for the number.", ["phone"], [("offer", has("phone"))]),
                  step("offer", "Offer times.", ["slot"], [("done", has("slot"))]),
                  {"id": "done", "type": "end", "say": "Booked."},
                  {"id": "vet_on_call", "type": "transfer", "say": "Putting you through.", "destination": "x", "global": {"condition": "it is urgent"}},
                  step("faq", "Answer.", **{"global": {"condition": "a question", "go_back_when": "answered"}})]})


def at_phone(st: CallState) -> CallState:
    st.settle("issue")
    st.transition([("set", "issue", "itchy"), ("set", "species", "dog"), ("go", "phone")])
    assert st.node == "phone"
    return st


def test_a_hand_off_the_caller_needs_now_is_not_held_up_by_the_detail_that_changed():
    st = at_phone(CallState(clinic()))
    assert st.transition([("set", "issue", "he can't pee"), ("go", "vet_on_call")]) == ("vet_on_call", "global")
    assert st.vars["issue"].value == "he can't pee"      # whoever takes over gets what is true now


def test_a_question_on_the_side_still_waits_for_the_correction():
    st = at_phone(CallState(clinic()))
    assert st.transition([("set", "issue", "limping"), ("go", "faq")])[1] == "correction"


# ---- a step gone back to, with all it asks for known --------------------------------------------------------------------

def test_a_corrected_detail_walks_on_through_an_else_edge():
    st = at_phone(CallState(clinic()))
    st.transition([("set", "phone", "5550142"), ("go", "offer")])
    dest, why = st.transition([("set", "species", "cat"), ("set", "slot", "9 am")])
    assert (dest, why) == ("done", "correction")         # before: stopped at "issue" until the caller spoke again


def test_a_step_the_caller_could_leave_another_way_is_not_walked_through():
    agent = clinic()
    next(n for n in agent["nodes"] if n["id"] == "issue")["edges"].append({"id": "p", "to": "faq", "condition": SAYS_SO})
    st = CallState(agent)
    st.settle("issue")
    st.vars["issue"].value, st.vars["issue"].status = "itchy", "done"
    st.vars["species"].value, st.vars["species"].status = "dog", "done"
    assert st.settle("issue") == "issue"


# ---- the step the caller's details belong to ------------------------------------------------------------------------------

def plumber():
    return load_flow({
        "id": "plumber", "name": "Plumber", "global_prompt": "You are Sam.", "start_node_id": "need",
        "variables": [{"id": v, "description": v, "question": f"{v}?"} for v in ("address", "slot")],
        "nodes": [step("need", "Ask what they need.", edges=[("urgent", SAYS_SO), ("routine", SAYS_SO)]),
                  step("urgent", "Ask the address.", ["address"], [("done", has("address"))]),
                  step("routine", "Offer times.", ["slot"], [("where", has("slot"))]),
                  step("where", "Ask the address.", ["address"], [("done", has("address"))]),
                  {"id": "done", "type": "end", "say": "Bye."}]})


def test_details_of_another_branch_do_not_pull_the_call_into_this_one():
    st = CallState(plumber())
    st.settle("need")
    assert st.transition([("set", "address", "Fairhaven"), ("set", "slot", "Tuesday afternoon")]) == ("need", "stay")


def test_a_detail_only_one_step_asks_for_next_still_moves_the_call_there():
    st = CallState(plumber())
    st.settle("need")
    assert st.transition([("set", "slot", "Tuesday")])[1] == "implied" and st.node == "where"


def test_a_detail_every_branch_asks_for_does_not_pick_one():
    st = CallState(plumber())
    st.settle("need")
    assert st.transition([("set", "address", "14 Lark Close, Elmwood")]) == ("need", "stay")


# ---- what counts as given -------------------------------------------------------------------------------------------------

def table() -> dict:
    return load_flow({
        "id": "table", "name": "Table", "global_prompt": "You are Sam.", "start_node_id": "when",
        "variables": [{"id": "time", "description": "the time"}, {"id": "size", "description": "how many people", "type": "number"},
                      {"id": "pick", "description": "the time they chose"}],
        "nodes": [step("when", "Ask the time and how many.", ["time", "size"], [("offer", {"type": "equation", "match": "all", "rules": [["time", "exists"], ["size", "exists"]]})]),
                  step("offer", "Offer other times.", ["pick"], [("done", has("pick")), ("when", SAYS_SO)]),
                  {"id": "done", "type": "end", "say": "Bye."}]})


def test_the_same_time_said_again_is_an_answer_and_moves_the_call_on():
    st = CallState(table())
    st.settle("when")
    assert st.transition([("set", "time", "7 pm"), ("set", "size", "2"), ("go", "offer")])[0] == "offer"
    assert st.transition([("set", "time", "7 pm"), ("go", "when")])[0] == "offer"


def test_sent_back_with_nothing_given_the_step_asks_again():
    st = CallState(table())
    st.settle("when")
    st.transition([("set", "time", "7 pm"), ("set", "size", "2"), ("go", "offer")])
    assert st.transition([("go", "when")])[0] == "when"


@pytest.mark.parametrize("said, kept", [("4, maybe 5", None), ("18 or 22", None), ("10 to 15", None), ("4", "4"), ("four", "four"),
                                        ("1,200", "1,200"), ("12k a month", "12k a month"), ("(415) 555-0142", "(415) 555-0142")])
def test_a_number_detail_takes_one_number(said, kept):
    st = CallState(table())
    st.settle("when")
    st.transition([("set", "size", said)])
    assert st.vars["size"].value == kept


# ---- a choice made before the times were known -----------------------------------------------------------------------------

async def test_a_choice_is_kept_as_the_system_writes_it():
    call = Call(flow())
    await call.start("[] Hi. Which day?")
    said = await call.say("Tuesday, some time in the afternoon", "[set day=Tuesday; set time=the afternoon; go look] Sure.", "[set fits=yes; set time=2 pm]")
    assert "Booked for 2 pm." in said and call.conv.state.vars["time"].value == "2 pm"


@pytest.mark.parametrize("offers", ["Offer {{open_times}}.", "Offer the times in open_times."])
async def test_a_time_picked_for_one_day_is_not_carried_over_to_another(offers):
    raw = flow()
    text = json.dumps(raw).replace("Offer {{slots}}.", offers).replace('"slots"', '"open_times"')
    agent = json.loads(text)
    agent["variables"].append({**agent["variables"][0], "id": "name", "question": "Your name?"})
    agent["tools"][0]["response_variables"] = {"open_times": "slots"}
    next(n for n in agent["nodes"] if n["id"] == "offer")["edges"][0]["to"] = "who"
    agent["nodes"].append(step("who", "Ask the name.", ["name"], [("done", has("name"))]))
    call = Call(load_flow(agent))
    await call.start("[] Hi. Which day?")
    await call.say("Thursday", "[set day=Thursday; go look] Sure.", "[stay] 9 am or 2 pm?")
    await call.say("9", "[set time=9 am; go who] Your name?")
    await call.say("Actually, Friday", "[set day=Friday; stay] Sure.", "[stay] 9 am or 2 pm on Friday?")
    assert call.conv.state.node == "offer" and call.conv.state.vars["time"].value is None


def test_a_time_tapped_goes_with_its_day_and_one_given_with_the_new_day_stays():
    st = CallState(flow())
    st.settle("ask_day")
    st.transition([("set", "day", "Thursday")])
    st.store("slots", "9 am or 2 pm", ["day"], lasts=True)
    st.settle("offer")
    st.submit({"time": "9 am"})
    st.apply_values([("set", "day", "Friday")])
    assert st.vars["time"].value is None and st.vars["slots"].value    # what was found lasts here: it may be a booking
    st.apply_values([("set", "day", "Monday"), ("set", "time", "2 pm")])
    assert st.vars["time"].value == "2 pm"


# ---- back from a question on the side ---------------------------------------------------------------------------------------

async def test_the_greeting_is_not_asked_for_again_after_an_aside():
    agent = load_flow({
        "id": "shop", "name": "Shop", "global_prompt": "You are Sam.", "start_node_id": "greet", "variables": [],
        "nodes": [{"id": "greet", "type": "conversation", "instruction": {"type": "static_text", "text": "Hi, this is Sam."}, "collects": [],
                   "edges": [{"id": "b", "to": "bye", "condition": SAYS_SO}]},
                  step("faq", "Answer.", **{"global": {"condition": "a question", "go_back_when": "answered"}}),
                  {"id": "bye", "type": "end", "say": "Bye."}]})
    call = Call(agent)
    call.replies = []
    assert "Hi, this is Sam." in "".join([p async for p in call.conv.start()])
    await call.say("Where do I park?", "[go faq] Behind the building. Is that all you need?")
    assert call.conv.state.node == "faq"      # it asked something, so the answer to that comes first
    assert "never say it again" in system_prompt(call.conv.state)
    assert await call.say("Thanks", "[go back] You're welcome!") == "You're welcome!"      # one request, no second greeting
    await call.say("And the bus?", "[go faq] Line 4 stops outside.")
    assert call.conv.state.node == "greet"    # answered, and nothing asked: back by itself


async def test_a_caller_who_gave_everything_before_asking_a_question_is_not_left_where_the_question_began():
    agent = load_flow({
        "id": "sales", "name": "Sales", "global_prompt": "You are Sam.", "start_node_id": "greet",
        "variables": [{"id": v, "description": v, "question": f"{v}?"} for v in ("need", "size", "email")],
        "nodes": [step("greet", "Ask what they need.", ["need"], [("qualify", has("need"))]),
                  step("qualify", "Ask the size.", ["size"], [("contact", has("size"))]),
                  step("contact", "Ask the email.", ["email"], [("done", has("email"))]),
                  step("faq", "Answer.", **{"global": {"condition": "a question", "go_back_when": "answered"}}),
                  {"id": "done", "type": "end", "say": "Thanks."}]})
    st = CallState(agent)
    st.settle("greet")
    st.transition([("set", "need", "rotas"), ("set", "size", "9"), ("go", "faq")])
    assert st.node == "faq"
    assert st.transition([("go", "greet")]) == ("contact", "back")      # named, not "go back": stayed in the greeting for good


def test_a_second_request_after_the_first_is_done_takes_the_call_to_it():
    from duet.flows.templates import instantiate
    st = CallState(load_flow(instantiate("receptionist", "t", "T")))
    for vid, value in {"intent": "cancel", "booking_ref": "APT-1042", "cancel_confirmed": "yes", "cancel_done": "yes"}.items():
        st.store(vid, value)
    st.visited = ["greet", "ask_ref", "confirm_cancel"]
    st.settle("cancelled")
    assert not st.ended
    assert st.transition([("set", "intent", "book"), ("set", "service", "follow-up")]) == ("get_name", "correction")


def test_the_setup_check_names_a_call_that_ends_the_moment_a_job_is_done():
    from duet.flows.assistant.lint import lint
    from duet.flows.templates import instantiate
    agent = instantiate("receptionist", "t", "T")
    assert not [f for f in lint(agent) if "cut off" in f]
    assert not [f for f in lint(agent) if "no way out" in f]      # the FAQ returns by itself
    next(n for n in agent["nodes"] if n["id"] == "cancelled").update(type="end", say="Done.")
    assert [f for f in lint(agent) if "cut off" in f and "cancel" in f]


def booked_call() -> CallState:
    from duet.flows.templates import instantiate
    st = CallState(load_flow(instantiate("receptionist", "t", "T")), channel="chat")
    for vid, value in {"intent": "book", "caller_name": "Dana Bell", "phone": "5550142", "service": "check-up",
                       "preferred_date": "Thursday 31 December", "appointment_time": "11:30 am"}.items():
        st.store(vid, value)
    st.store("day_open", "yes", ["preferred_date", "service"])
    st.store("available_slots", "9:00 am or 11:30 am", ["preferred_date", "service"])
    st.store("booking_id", "APT-2051")
    st.visited = ["greet", "get_name", "ask_service", "check_slots", "offer_time", "new_or_move", "book"]
    st.settle("booked")
    return st


def test_a_time_that_was_not_offered_is_not_taken_at_a_later_step_either():
    """"No, 10:00 am please", said when asked for a yes at the step after the times: it was asked back as the time to
    book, with 9:00, 10:30 and 2:00 free."""
    st = booked_call()
    assert not st.offers("appointment_time") and st.found_options("appointment_time", set()) == ["9:00 am", "11:30 am"]
    st.apply_values([("set", "appointment_time", "10 am")])
    assert st.vars["appointment_time"].value == "11:30 am"
    st.apply_values([("set", "appointment_time", "9")])
    assert st.vars["appointment_time"].value == "9:00 am"


def test_a_name_taken_in_the_step_that_offers_the_times_stays_when_the_day_changes():
    """The time was picked from that day's list and goes with the day. The name and the phone number taken in the same
    step were dropped with it, and the caller was asked for both again."""
    from duet.flows.templates import instantiate
    agent = instantiate("receptionist", "t", "T")
    offer = next(n for n in agent["nodes"] if n["id"] == "offer_time")
    offer["collects"] = [*offer["collects"], "caller_name"]
    st = CallState(load_flow(agent), channel="voice")
    st.store("preferred_date", "Thursday 31 December")
    st.store("available_slots", "9:00 am or 11:30 am", ["preferred_date"])
    st.visited, st.node = ["greet", "offer_time"], "offer_time"
    st.apply_values([("set", "appointment_time", "11:30"), ("set", "caller_name", "Dana Bell")])
    assert st.drop_dependents({"preferred_date"}) >= {"appointment_time"}
    assert st.vars["caller_name"].value == "Dana Bell" and not st.vars["appointment_time"].value


def test_a_day_changed_after_the_booking_is_never_booked_a_second_time_unasked():
    st = booked_call()
    assert st.transition([("set", "preferred_date", "Friday 1 January")])[0] == "check_slots"
    assert not st.vars["appointment_time"].value          # the old time was for the old day
    st.store("day_open", "yes", ["preferred_date", "service"])
    st.settle("offer_time")
    assert st.transition([("set", "appointment_time", "9:00 am"), ("go", "new_or_move")])[0] == "move_or_another"
    assert st.transition([("set", "change_booked", "move it")])[0] == "move_new"


def test_another_appointment_is_booked_when_that_is_what_they_want():
    st = booked_call()
    st.settle("move_or_another")
    assert st.transition([("set", "change_booked", "book another")])[0] == "book"


def test_a_yes_to_cancelling_one_appointment_is_not_a_yes_to_cancelling_the_next():
    st = booked_call()
    for vid, value in {"intent": "cancel", "booking_ref": "APT-1042", "cancel_confirmed": "yes"}.items():
        st.store(vid, value)
    st.settle("cancelled")
    st.transition([("set", "booking_ref", "APT-1050")])
    assert not st.vars["cancel_confirmed"].value


async def test_a_caller_who_does_not_have_a_detail_is_not_asked_for_it_in_every_reply():
    call = Call(clinic())
    call.conv.state.settle("phone")
    assert "phone?" in await call.say("Hm, let me see.", "[stay] Take your time.")
    assert await call.say("I don't have it to hand.", "[stay] That's fine.") == "That's fine."
    assert "phone?" in await call.say("Uh.", "[stay]")                       # never silence
    await call.say("It's for a dog, 5550142.", "[set species=dog; stay] A dog, got it.")
    assert call.conv.state.pressed in (None, "phone?")


async def test_what_was_asked_last_is_known_when_the_call_is_picked_up_again():
    from duet.flows.conversation import FlowConversation
    call = Call(clinic())
    call.conv.state.settle("phone")
    await call.say("Hm.", "[stay] Take your time.")
    saved = call.conv.snapshot()
    assert saved["pressed"] == "phone?"
    assert FlowConversation.restore(clinic(), saved, stream=call.conv.turn.stream).state.pressed == "phone?"
    saved.pop("pressed")                                                      # a call saved before this was kept
    assert FlowConversation.restore(clinic(), saved, stream=call.conv.turn.stream).state.pressed is None


# ---- a choice the caller named that the notes left out ------------------------------------------------------------------

def offering(confirm=False):
    agent = flow(confirm)
    next(n for n in agent["nodes"] if n["id"] == "offer")["components"] = [
        {"id": "times", "type": "buttons", "fills": ["time"], "options": "{{slots}}", "title": "Open times", "on": "chat"}]
    return load_flow(agent)      # again, for the component's defaults


async def test_a_time_the_caller_named_is_kept_when_the_notes_left_it_out():
    call = Call(offering())
    await call.start("[] Hello.")
    said = await call.say("Tuesday, 2 pm", "[set day=Tuesday; go look] Sure.", "[set fits=yes; set time=2 pm]")
    assert "Booked for 2 pm." in said
    assert "Which of those times?" not in said


async def test_a_time_they_named_to_rule_it_out_is_let_go():
    call = Call(offering())
    await call.start("[] Hello.")
    said = await call.say("Tuesday, anything but 2 pm", "[set day=Tuesday; go look] Sure.", "[set fits=no] Then 9 am?")
    assert not call.conv.state.ended and call.conv.state.vars["time"].value is None
    assert "Then 9 am?" in said


@pytest.mark.parametrize("words", ["Tuesday, 12 pm", "Tuesday, 9 am or 2 pm", "Tuesday"])
async def test_no_time_is_taken_from_words_that_do_not_name_one_of_those_shown(words):
    call = Call(offering())
    await call.start("[] Hello.")
    await call.say(words, "[set day=Tuesday; go look] Sure.", "[] I have 9 am or 2 pm. Which one?")
    assert call.conv.state.vars["time"].value is None


async def test_a_named_time_that_needs_a_read_back_still_gets_one():
    call = Call(offering(confirm=True))
    await call.start("[] Hello.")
    said = await call.say("Tuesday, 2 pm", "[set day=Tuesday; go look] Sure.", "[set fits=yes; set time=2 pm] 2 pm, right?")
    assert not call.conv.state.ended and "2 pm, right?" in said


@pytest.mark.parametrize("template, at, to", [("receptionist", "get_name", "front_desk"), ("receptionist", "ask_ref", "front_desk"),
                                              ("order_status", "ask_order", "team"), ("lead_intake", "contact", "sales_person")])
def test_a_starter_has_a_way_on_for_a_caller_without_the_detail(template, at, to):
    from duet.flows.templates import instantiate
    st = CallState(load_flow(instantiate(template, "t", "T")))
    st.settle(at)
    assert st.transition([]) == (at, "stay")            # not having it yet moves nothing by itself
    assert st.transition([("go", to)])[0] == to


# ---- the last words of a call -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("replies", [["[go bye] It is booked, reference B-42."],                      # another ending
                                     ["[go look] It is booked, reference B-42."]])                    # the step that has just run: said at once
async def test_an_ending_is_said_whatever_step_its_note_names(replies):
    raw = json.loads(json.dumps(flow()))
    raw["nodes"] = [n for n in raw["nodes"] if n["id"] not in ("done", "offer")] + [
        {"id": "done", "type": "end", "say": "Say it is booked, with the reference.", "say_type": "prompt"},
        {"id": "bye", "type": "end", "say": "Bye.", "global": {"condition": "the caller says goodbye"}}]
    next(n for n in raw["nodes"] if n["id"] == "look")["edges"][0]["to"] = "done"
    call = Call(load_flow(raw))
    await call.start("[] Hi. Which day?")
    said = await call.say("Tuesday, thanks, bye", "[set day=Tuesday; go look] Sure.", *replies)
    assert call.conv.ended["id"] == "done" and "reference B-42" in said
