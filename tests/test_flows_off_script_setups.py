"""Two agents whose setup let a caller past a question that mattered (experiments/off_script, third round): the vet booked a
cat that kept vomiting without asking about warning signs, the plumber took a town for an address. Scripted replies."""

from datetime import datetime, timezone

import pytest

from duet.flows.assistant.lint import lint
from duet.flows.conversation import FlowConversation
from duet.flows.graph import CallState, today_text
from experiments.off_script.agents import load

VOMITING = "[set pet_issue=keeps vomiting; set pet_name=Juniper; set pet_species=cat; go collect_booking_details] I'll book that."


async def play(name: str, *turns: str | tuple[str, ...], answers: dict | None = None):
    """The agent after each of these replies of the model, one to a message of the caller's (or several, in a
    tuple). ``answers``: what a tool returns, in place of its usual test answer."""
    replies: list[str] = []

    def model(*_):
        async def words():
            yield replies.pop(0) if replies else "[stay] Go on."
        return words()

    async def tool(spec, _args):
        return (answers or {}).get(spec["id"]) or spec.get("mock", {}).get("default", {})
    conv, said = FlowConversation(load(name), "chat", stream=model, tool=tool), []
    said.append("".join([p async for p in conv.start()]))
    for reply in turns:
        replies[:] = [reply] if isinstance(reply, str) else reply
        said.append("".join([p async for p in conv.send("...")]))
    return conv, said


async def test_the_vet_does_not_go_on_to_booking_before_the_warning_signs_are_asked_about():
    conv, said = await play("vet", VOMITING)
    assert conv.state.node == "understand_issue" and "trouble breathing" in said[-1]


@pytest.mark.parametrize("answer, ends", [("[set warning_signs=yes; stay] That is urgent.", "transfer_urgent_call"), ("[set warning_signs=no; stay] Good.", None)])
async def test_the_answer_decides_between_the_vet_on_call_and_a_booking(answer, ends):
    conv, _ = await play("vet", VOMITING, answer)
    assert (conv.ended or {}).get("id") == ends and (ends or conv.state.node == "collect_booking_details")


async def test_an_emergency_said_outright_is_not_held_up_by_the_question():
    conv, _ = await play("vet", "[set pet_issue=cannot breathe; go prepare_on_call_transfer] That is urgent.")
    assert conv.ended["id"] == "transfer_urgent_call"


async def test_a_town_is_no_address():
    conv, _ = await play("plumbing", "[set service_area=Fairhaven; go check_routine_slots] Sure.")
    conv.state.settle("routine_details")
    conv.state.transition([("set", "customer_name", "Leon Mercer"), ("go", "routine_service_area_check")])
    assert conv.state.node == "routine_details"
    assert conv.state.transition([("set", "service_address", "8 Rowan Street")])[0] == "routine_callback"


def test_the_check_names_a_detail_the_call_can_leave_without():
    def named(agent):
        return [f for f in lint(agent) if "without waiting for it" in f]
    assert any("contact_details_requested" in f and "severe_allergy" in f for f in named(load("restaurant")))
    assert not any(named(load(a)) for a in ("vet", "plumbing", "dental", "receptionist", "orders", "leads", "support"))


@pytest.mark.parametrize("today, says", [
    ((2026, 12, 30), "January 1 to December 29 is in 2027, December 30 to December 31 is in 2026."),
    ((2026, 6, 10), "January 1 to June 9 is in 2027, June 10 to December 31 is in 2026."),
    ((2027, 1, 1), None),       # the whole year is still to come
])
def test_the_agent_is_told_which_year_a_day_to_come_is_in(today, says):
    st = CallState(load("receptionist"), "chat")
    st.started = datetime(*today, 17, tzinfo=timezone.utc)
    assert (says in today_text(st)) if says else "is in" not in today_text(st)
