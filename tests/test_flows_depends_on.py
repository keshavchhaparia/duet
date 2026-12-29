"""``depends_on``: a value given for details that have since changed is dropped, so it is asked for or looked up again.

Found by the change-of-mind scenarios (experiments/change_of_mind, 2026-12-26). The engine went back to the right
step after a correction but kept everything given for the old value: a yes to Friday booked Monday unasked, and
"that didn't help" about one router skipped the troubleshooting of another. The model's replies are scripted."""

import asyncio
import copy
import json

import pytest

from duet.flows.conversation import FlowConversation
from duet.flows.flow_config import ConfigError, load_flow, resolve
from duet.flows.graph import CallState


def _eq(to: str, *rules) -> dict:
    return {"to": to, "condition": {"type": "equation", "match": "all", "rules": [list(r) for r in rules]}}


FLOW = {
    "id": "depends", "name": "Depends", "global_prompt": "You book visits.", "start_node_id": "ask_day", "channels": ["voice", "chat"],
    "variables": [
        {"id": "name", "description": "name", "question": "Your name?"},
        {"id": "day", "description": "day", "question": "Which day?"},
        {"id": "times", "description": "open times", "depends_on": ["day"]},
        {"id": "ok", "description": "yes once they agree", "type": "enum", "options": ["yes"], "question": "Shall I book it?",
         "depends_on": ["day", "times"]},
        {"id": "ref", "description": "reference"}],
    "tools": [{"id": "check", "description": "Open times.", "url": "http://localhost:9/x", "parameters": {"day": "day"},
               "response_variables": {"times": "times"}},
              {"id": "book", "description": "Books.", "url": "http://localhost:9/x", "parameters": {"day": "day"},
               "response_variables": {"ref": "ref"}}],
    "nodes": [
        {"id": "ask_day", "type": "conversation", "collects": ["name", "day"], "instruction": {"type": "prompt", "text": "Ask."},
         "edges": [_eq("check", ["name", "exists"], ["day", "exists"])]},
        {"id": "check", "type": "function", "tool": "check", "args": {"day": "{{day}}"}, "edges": [_eq("agree", ["times", "exists"])],
         "else_edge": {"to": "down"}, "failure_edge": {"to": "down"}},
        {"id": "down", "type": "conversation", "instruction": {"type": "prompt", "text": "Say it is down."},
         "edges": [{"to": "check", "condition": {"type": "prompt", "text": "they want another try"}}]},
        {"id": "agree", "type": "conversation", "collects": ["ok"], "instruction": {"type": "prompt", "text": "Ask to book."},
         "edges": [_eq("book", ["ok", "==", "yes"])]},
        {"id": "book", "type": "function", "tool": "book", "args": {"day": "{{day}}"}, "edges": [_eq("done", ["ref", "exists"])],
         "else_edge": {"to": "down"}},
        {"id": "done", "type": "conversation", "instruction": {"type": "prompt", "text": "Say it is booked."},
         "edges": [{"to": "bye", "condition": {"type": "prompt", "text": "they are done"}}]},
        {"id": "bye", "type": "end", "say": "Bye."}]}


def _play(flow: dict, replies: list[str], caller: list[str], down_on=()) -> tuple[FlowConversation, list[tuple]]:
    calls = []

    def model(system, messages, m):
        reply = replies.pop(0) if replies else "[] Is that right?"

        async def gen():
            yield reply
        return gen()

    async def tool(t, args):
        calls.append((t["id"], args.get("day")))
        if (t["id"], args.get("day")) in down_on:
            return {"error": "timeout"}
        return {"times": f"3 pm on {args['day']}"} if t["id"] == "check" else {"ref": "BK-1"}

    async def go():
        conv = FlowConversation(load_flow(flow), "chat", stream=model, tool=tool)
        async for _ in conv.start():
            pass
        for text in caller:
            async for _ in conv.send(text):
                pass
        return conv
    return asyncio.run(go()), calls


START = ["[] Your name and day?", "[set name=Asha; set day=Friday] Okay.", "[] Friday at 3 is open. Shall I book it?"]


def test_a_yes_given_with_a_change_is_not_a_yes_to_the_change():
    conv, calls = _play(FLOW, [*START, "[set ok=yes; set day=Monday] Okay.", "[] Monday at 3 is open. Shall I book it?"],
                        ["Asha, Friday", "Yes, but make it Monday"])
    assert calls == [("check", "Friday"), ("check", "Monday")]   # looked up again, nothing booked
    assert conv.state.node == "agree" and conv.state.settled("ok") is None
    assert conv.state.settled("name") == "Asha" and conv.state.settled("day") == "Monday"   # what still holds is kept


def test_a_change_after_a_booking_is_agreed_to_again():
    replies = [*START, "[set ok=yes] Okay.", "[] Booked. Anything else?", "[set day=Monday] Okay.", "[] Monday at 3 is open. Shall I move it?"]
    conv, calls = _play(FLOW, replies, ["Asha, Friday", "Yes", "Sorry, Monday"])
    assert calls == [("check", "Friday"), ("book", "Friday"), ("check", "Monday")]
    assert conv.state.node == "agree" and conv.state.settled("ref") == "BK-1"   # the booking itself does not depend on the day


def test_a_failed_second_lookup_does_not_leave_the_first_ones_result():
    conv, _ = _play(FLOW, [*START, "[set day=Monday] Okay.", "[] The system is not answering."], ["Asha, Friday", "Monday instead"],
                    down_on=[("check", "Monday")])
    assert conv.state.node == "down" and conv.state.settled("times") is None


def test_a_detail_given_in_the_same_message_as_the_change_is_kept():
    flow = copy.deepcopy(FLOW)
    flow["variables"].append({"id": "slot", "description": "time", "depends_on": ["day"]})
    st = CallState(load_flow(flow), channel="chat")
    st.apply_values([("set", "day", "Friday"), ("set", "slot", "3 pm")])
    assert st.settled("slot") == "3 pm"
    st.apply_values([("set", "day", "Monday"), ("set", "slot", "10 am")])   # "Monday at 10": the time is about Monday
    assert st.settled("slot") == "10 am"
    st.apply_values([("set", "day", "Tuesday")])
    assert st.settled("slot") is None


def test_the_same_value_again_or_a_rejection_and_submits_and_chains():
    st = CallState(load_flow(FLOW), channel="chat")
    st.apply_values([("set", "day", "Friday")])
    st.store("times", "3 pm")
    st.apply_values([("set", "ok", "yes")])
    st.apply_values([("set", "day", "friday")])          # the same day said again changes nothing
    assert st.settled("ok") == "yes" and st.settled("times") == "3 pm"
    st.submit({"day": "Monday"})                          # picked on screen: the same rule
    assert st.settled("ok") is None and st.settled("times") is None
    st.store("times", "10 am")
    st.apply_values([("set", "ok", "yes")])
    st.apply_values([("wrong", "day")])                   # rejected with no new value
    assert st.settled("ok") is None and st.settled("times") is None


def test_a_changed_system_value_drops_the_yes_that_was_given_for_it():
    flow = copy.deepcopy(FLOW)
    flow["variables"][3]["depends_on"] = ["times"]
    conv, calls = _play(flow, [*START, "[set ok=yes] Okay.", "[] Booked. Anything else?"], ["Asha, Friday", "Yes"])
    assert calls[-1] == ("book", "Friday")
    conv.state.store("times", "a different time")
    conv.state.drop_dependents({"times"})
    assert conv.state.settled("ok") is None


def test_without_depends_on_nothing_is_dropped():
    flow = copy.deepcopy(FLOW)
    for v in flow["variables"]:
        v.pop("depends_on", None)
    _, calls = _play(flow, [*START, "[set ok=yes; set day=Monday] Okay.", "[] Booked."], ["Asha, Friday", "Yes, but make it Monday"])
    assert calls[-1] == ("book", "Monday")


def test_depends_on_is_checked():
    for bad, words in ((["dya"], "unknown variable 'dya'"), (["ok"], "itself"), ("day", "list")):
        flow = copy.deepcopy(FLOW)
        flow["variables"][3]["depends_on"] = bad
        with pytest.raises(ConfigError, match=words):
            load_flow(flow)


def test_the_shipped_dental_agent_offers_the_new_days_times_when_told():
    """In the repo's own dental agent, a time and a new day in two messages asked the booking system for the old
    time on the new day. With the time tied to the day it is offered the new day's times instead."""
    raw = json.loads(resolve("bright_smile_dental_mm").read_text())
    next(v for v in raw["variables"] if v["id"] == "available_slots")["depends_on"] = ["preferred_day", "visit_type"]
    next(v for v in raw["variables"] if v["id"] == "appointment_time")["depends_on"] = ["preferred_day", "visit_type"]
    st = CallState(load_flow(raw), node="offer_time", channel="voice", visited=["ask_visit", "offer_time"])
    st.submit({"visit_type": "cleaning", "preferred_day": "Tuesday", "caller_name": "Maria"})
    st.store("available_slots", "9:30 am")
    st.apply_values([("set", "appointment_time", "9:30 am")])
    st.transition([("set", "preferred_day", "Wednesday")])
    assert st.node == "check_slots"
    st.store("available_slots", "11:00 am")
    assert st.settle(st.after_run(st.cur())) == "offer_time" and st.vars["appointment_time"].value is None
