"""Three ways a call went wrong on callers nobody had tuned for (experiments/off_script, 2026-12-30). Scripted replies."""

import copy

import pytest

from duet.flows.flow_config import load_flow
from duet.flows.graph import CallState
from experiments.off_script.agents import load
from tests.test_flows_off_script import Call, flow
from tests.test_flows_off_script_setups import play


# ---- a move to a step that does not exist ------------------------------------------------------------------------

async def test_words_for_a_step_that_does_not_exist_are_not_said_and_the_model_is_asked_again():
    call = Call(flow())
    await call.start("[] Hi. Which day?")
    said = await call.say("The afternoon", "[go get_slots] I'll check our slots.", "[stay] Which day would that be?")
    assert said == "Which day would that be?" and "go get_slots: there is no such step" in call.prompts[-1]
    await call.say("Hm", "[stay] Any day you like?")
    assert "no such step" not in call.prompts[-1]


async def test_a_second_invented_step_is_not_asked_about_for_ever():
    call = Call(flow())
    await call.start("[] Hi. Which day?")
    said = await call.say("Hm", "[go one] Checking.", "[go two] I'll let you know.", "[] Which day suits you?")
    assert said == "Which day suits you?" and "Nothing is being looked up" in call.prompts[-1]
    assert "there is no such step" not in call.prompts[-1]


async def test_a_detail_that_takes_the_call_on_makes_up_for_the_wrong_name():
    call = Call(flow())
    await call.start("[] Hi. Which day?")
    said = await call.say("Tuesday", "[set day=Tuesday; go get_slots] Sure.", "[] 9 am or 2 pm?")
    assert call.conv.state.node == "offer" and "9 am or 2 pm?" in said


# The replies of two real calls, word for word: the times were "being checked" for ten turns, and nothing was booked.
ABOUT_DAD = ["[set patient_name=Raj Patel; set caller_name=Mina Patel; set visit_type=whitening; set preferred_day=Thursday; go ask_whose_file] Sure.",
             "[set asker_name=Mina Patel; go find_patient] Thanks."]
ON_FILE = {"patient_lookup": {"patient": {"found": "yes", "last_visit": "2026-06-14", "dentist": "Dr. Okafor"}},
           "check_availability": {"slots": "9:30 am, 2:15 pm or 4:00 pm"}}
CHECKING = "[set appointment_time=2:15 pm; go get_slots] Got it, let me check if 2:15 pm is free for you this Thursday."
AFTERNOON = "[set preferred_day=Thursday; set visit_type=whitening; set caller_name=Mina Patel; go get_slots] I'll check our slots."


@pytest.mark.parametrize("reply", [CHECKING, AFTERNOON])
async def test_made_up_twice_the_step_is_worked_out_from_what_the_caller_gave(reply):
    conv, _ = await play("dental", *ABOUT_DAD, (reply, reply, "[stay] Which of those times?"), answers=ON_FILE)
    ran = [r["tool"] for r in conv.state.tool_results]
    assert "check_availability" in ran and "book_appointment" not in ran
    assert conv.state.node == "offer_time"


async def test_with_nothing_given_no_step_is_guessed():
    conv, _ = await play("dental", *ABOUT_DAD, ("[go get_slots] Checking.", "[go get_slots] Checking.", "[] Which day?"), answers=ON_FILE)
    assert conv.state.node == "patient_on_file"


@pytest.mark.parametrize("agent, step, given, way", [
    ("dental", "patient_on_file", "appointment_time", "get_name"),
    ("plumbing", "understand_need", "service_address", None),      # asked for by the emergency way and the routine one
])
def test_a_way_is_taken_only_when_no_other_asks_for_the_same(agent, step, given, way):
    state = CallState(load(agent), "chat")
    assert state.way_towards(state.nodes[step], {given}) == way


# ---- a week is not a day -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("said, taken", [("next week sometime", False), ("Tuesday 12 January", True), ("2027-01-12", True)])
async def test_a_detail_with_a_date_picker_takes_a_date(said, taken):
    conv, _ = await play("receptionist", "[set intent=reschedule; set booking_ref=1042; go ask_ref] Sure.")
    conv.state.apply_values([("set", "preferred_date", said)])
    assert (conv.state.vars["preferred_date"].value == said) is taken


# ---- an answer to an offer nobody has made -----------------------------------------------------------------------

async def test_wanting_to_cancel_is_no_answer_to_the_offer_that_comes_first():
    conv, _ = await play("gym", "[] Hi.", "[set cancellation_decision=cancel_anyway; set member_number=7777; set dob=03/05/1994; "
                                          "go cancel_verify] Sure.")
    assert conv.state.node == "cancel_offer" and conv.state.vars["cancelled"].value is None


async def test_a_time_given_early_is_still_compared_with_the_times_found():
    raw = copy.deepcopy(flow())
    next(v for v in raw["variables"] if v["id"] == "time")["depends_on"] = ["slots"]
    call = Call(load_flow(raw))
    await call.start("[] Hi. Which day?")
    await call.say("Tuesday at 9", "[set day=Tuesday; set time=9 am; go look] Sure.", "[set fits=yes; set time=9 am]")
    assert call.conv.ended["id"] == "done"
