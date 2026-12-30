"""A rule's target may be a real false or 0, as the build assistant and a JSON file write them, not only "false" or "0"."""

import pytest

from duet.flows.graph import CallState, Var
from experiments.off_script.agents import load
from tests.test_flows_off_script_setups import play


def state(**values):
    st = CallState(load("gym"), "chat")
    for vid, value in values.items():
        st.vars[vid] = Var(value, "done")
    return st


@pytest.mark.parametrize("value, op, target, passes", [
    ("False", "==", False, True), ("no", "==", False, True), ("True", "==", False, False),
    ("False", "!=", False, False), ("True", "!=", False, True), ("False", "==", "false", True),
])
def test_a_yes_or_no_detail_is_compared_with_a_real_false(value, op, target, passes):
    st = state(freeze_eligible=value)
    assert st.holds({"rules": [["freeze_eligible", op, target]]}) is passes


@pytest.mark.parametrize("value, op, target, passes", [
    ("2", ">", 0, True), ("0", ">", 0, False), ("0", "<=", 0, True), ("0", "==", 0, True), ("2", "==", 0, False), ("2", "!=", 0, True),
])
def test_a_number_is_compared_with_a_real_zero(value, op, target, passes):
    st = state(requested_months=value)
    assert st.holds({"rules": [["requested_months", op, target]]}) is passes


def test_a_member_who_cannot_freeze_is_told_so_not_that_they_could_not_be_found():
    st = state(member_number="8888", dob="14/09/1991", lookup_found="True", freeze_eligible="False")
    assert st.way_out(st.nodes["freeze_lookup"], None, True) == "freeze_ineligible"


async def test_a_changed_kind_of_appointment_is_sent_with_the_move():
    conv, _ = await play("receptionist", "[set intent=reschedule; set booking_ref=1042; set service=follow-up; go ask_ref] Sure.")
    move = conv.state.nodes["move"]
    assert conv.state.vars["service"].value == "follow-up" and move["args"]["service"] == "{{service}}"
