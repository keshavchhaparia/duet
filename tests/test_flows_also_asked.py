"""A question asked in the same message as what the system then does ("9 am, and can I park there?") is answered in front of
the step's set line, which knows nothing of it (experiments/off_script, 2026-12-30). Scripted replies."""

import copy

from duet.flows.flow_config import load_flow
from duet.flows.graph import note_ops
from tests.test_flows_off_script import Call, flow


def booked_after_the_lookup(**step):
    raw = copy.deepcopy(flow())
    raw["nodes"] = [n for n in raw["nodes"] if n["id"] not in ("offer", "done")]
    next(n for n in raw["nodes"] if n["id"] == "look")["edges"][0]["to"] = "booked"
    raw["nodes"].append({"id": "booked", "type": "conversation", "instruction": {"type": "static_text", "text": "You're booked."},
                         "edges": [], **step})
    return load_flow(raw)


async def say(*replies, agent=None):
    call = Call(agent or booked_after_the_lookup())
    await call.start("[] Hi. Which day?")
    return call, await call.say("Tuesday, and can I park there?", *replies)


async def test_the_answer_comes_before_the_set_line():
    call, said = await say("[set day=Tuesday; asked parking; go look] Sure.", "[] Yes, behind the building.")
    assert said.endswith("Yes, behind the building. You're booked.")
    assert "also asked: parking" in call.prompts[-1] and "The step you are in" not in call.prompts[-1]


async def test_with_nothing_else_asked_the_model_is_not_asked_again():
    _, said = await say("[set day=Tuesday; go look] Sure.")      # Call fails if a second reply is wanted
    assert said.endswith("You're booked.")


async def test_the_answer_asks_nothing_and_moves_nothing():
    call, said = await say("[set day=Tuesday; asked parking; go look] Sure.", "[go desk] Behind the building. Shall I put you through?")
    assert said.endswith("Behind the building. You're booked.") and "put you through" not in said
    assert call.conv.state.node == "booked" and not call.conv.ended


async def test_a_reply_with_nothing_to_add_leaves_the_line_alone():
    _, said = await say("[set day=Tuesday; asked parking; go look] Sure.", "[]")
    assert said.count("You're booked.") == 1


async def test_the_last_words_of_a_call_wait_for_the_answer_too():
    agent = booked_after_the_lookup(type="end", say="You're booked. Bye.")
    call, said = await say("[set day=Tuesday; asked parking; go look] Sure.", "[] Behind the building.", agent=agent)
    assert said.endswith("Behind the building. You're booked. Bye.") and call.conv.ended


def test_what_was_asked_is_read_as_the_model_writes_it():
    assert note_ops("set a=1; asked WHAT=where to park; go b") == [("set", "a", "1"), ("asked", "where to park"), ("go", "b")]
    assert note_ops("set reason=asked us to call") == [("set", "reason", "asked us to call")]
