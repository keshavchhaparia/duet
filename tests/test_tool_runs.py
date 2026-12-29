"""ToolRuns (duet/flows/tool_runs.py) on its own, then the flow engine on top of it: a tool that changes something
outside is sent once, survives the caller cutting in, and an answer that never came is neither done nor failed.

Before, cutting in cancelled the request and walked the call back, so the same booking was sent again."""

import asyncio
import copy
import json

import pytest

from duet.flows import tool_runs
from duet.flows.flow_config import ConfigError, load_flow
from duet.flows.graph import system_prompt
from duet.flows.tool_runs import ToolRuns
from tests.flow_script import Script, eq, when

BOOK = {"id": "book", "url": "http://localhost:9/x", "headers": {"X-Shop": "1"}, "changes": True}
LOOK = {"id": "look", "url": "http://localhost:9/x", "headers": {}, "changes": False}


class Desk:
    """A booking desk that answers when told to. ``sent``: what reached it, with the key it came under."""

    def __init__(self, *answers):
        self.answers, self.sent, self.arrived, self.go = list(answers), [], asyncio.Event(), asyncio.Event()

    async def __call__(self, tool, args):
        self.sent.append((tool["id"], dict(args), tool["headers"].get("Idempotency-Key")))
        self.arrived.set()
        await self.go.wait()
        answer = self.answers.pop(0) if self.answers else {"ref": "BK-1"}
        if isinstance(answer, Exception):
            raise answer
        return answer


async def _cut_in(runs: ToolRuns, desk: Desk, args: dict, tool=BOOK) -> None:
    waiting = asyncio.ensure_future(runs.run(tool, args))
    await desk.arrived.wait()
    waiting.cancel()
    await asyncio.gather(waiting, return_exceptions=True)


# ---- on its own ------------------------------------------------------------------------------------

@pytest.mark.parametrize("first, again", [(2, "2"), (2.0, 2), (" 2 ", "2"), (True, "true"), ("June 14", "June 14 ")])
async def test_a_value_written_another_way_is_the_same_request(first, again):
    desk = Desk()
    desk.go.set()
    runs = ToolRuns("c1", desk)
    await runs.run(BOOK, {"people": first})
    assert runs.done("book", {"people": again}) and await runs.run(BOOK, {"people": again}) == {"ref": "BK-1"}
    assert [args for _, args, _ in desk.sent] == [{"people": first}], "sent as it was given"


async def test_values_that_only_look_alike_are_different_requests():
    desk = Desk()
    desk.go.set()
    runs = ToolRuns("c1", desk)
    for value in ("2", "02", 2.5, "no", ["2"]):
        await runs.run(BOOK, {"people": value})
    assert len(desk.sent) == 5


async def test_the_same_request_written_another_way_does_not_overlap_itself():
    desk = Desk()
    runs = ToolRuns("c1", desk)
    await _cut_in(runs, desk, {"people": 2})
    assert runs.overlapping("book", {"people": "2"}) == [] and len(runs.overlapping("book", {"people": 3})) == 1
    desk.go.set()
    await runs.settle()


async def test_the_same_change_is_sent_once_and_its_answer_used_again():
    desk = Desk()
    desk.go.set()
    runs = ToolRuns("c1", desk)
    first = await runs.run(BOOK, {"day": "Friday", "n": 1})
    again = await runs.run(BOOK, {"n": 1, "day": "Friday"})     # the order of the arguments is not a difference
    assert first == again == {"ref": "BK-1"} and len(desk.sent) == 1
    await runs.run(BOOK, {"day": "Monday", "n": 1})
    assert len(desk.sent) == 2 and desk.sent[0][2] != desk.sent[1][2]
    assert await runs.settle() == []                             # nothing the conversation has not seen
    assert BOOK["headers"] == {"X-Shop": "1"}                    # the flow's own tool is untouched


async def test_the_key_is_per_conversation_tool_and_arguments():
    keys = []
    for conversation, tool, args in [("c1", BOOK, {"d": 1}), ("c1", BOOK, {"d": 1}), ("c2", BOOK, {"d": 1}),
                                     ("c1", {**BOOK, "id": "move"}, {"d": 1}), ("c1", BOOK, {"d": 2})]:
        desk = Desk()
        desk.go.set()
        await ToolRuns(conversation, desk).run(tool, args)
        keys.append(desk.sent[0][2])
    assert keys[0] == keys[1] and len(set(keys)) == 4


async def test_a_lookup_is_sent_every_time_without_a_key_and_is_cancelled_with_the_turn():
    desk = Desk()
    runs = ToolRuns("c1", desk)
    await _cut_in(runs, desk, {}, LOOK)
    desk.go.set()
    await runs.run(LOOK, {})
    await runs.run(LOOK, {})
    assert [k for *_, k in desk.sent] == [None] * 3 and await runs.settle() == [] and runs.snapshot() == []


async def test_cutting_in_does_not_cancel_a_change_and_its_answer_is_handed_over_once():
    desk = Desk()
    runs = ToolRuns("c1", desk)
    await _cut_in(runs, desk, {"day": "Friday"})
    desk.go.set()
    assert await runs.settle() == [{"tool": "book", "args": {"day": "Friday"}, "about": {}, "result": {"ref": "BK-1"}}]
    assert await runs.settle() == [] and len(desk.sent) == 1
    assert await runs.run(BOOK, {"day": "Friday"}) == {"ref": "BK-1"} and len(desk.sent) == 1


async def test_a_slow_answer_does_not_hold_the_next_reply_up_for_long(monkeypatch):
    monkeypatch.setattr(tool_runs, "SETTLE_MS", 10)
    desk = Desk()
    runs = ToolRuns("c1", desk)
    await _cut_in(runs, desk, {"day": "Friday"})
    assert await runs.settle() == [] and [r["args"] for r in runs.unanswered()] == [{"day": "Friday"}]
    joined = asyncio.ensure_future(runs.run(BOOK, {"day": "Friday"}))   # asked for again: waits for the one on its way
    await asyncio.sleep(0)
    desk.go.set()
    assert await joined == {"ref": "BK-1"} and len(desk.sent) == 1 and await runs.settle() == [] == runs.unanswered()


async def test_a_failure_or_no_answer_can_be_sent_again_under_the_same_key():
    desk = Desk({"error": "HTTP 500"}, {"error": "timeout", "unknown": True}, ConnectionResetError("gone"), {"ref": "BK-1"})
    desk.go.set()
    runs = ToolRuns("c1", desk)
    results = [await runs.run(BOOK, {}) for _ in range(5)]
    assert results[0] == {"error": "HTTP 500"} and results[1]["unknown"]
    assert results[2]["unknown"] and "ConnectionResetError" in results[2]["error"]    # a tool that raises: it was sent
    assert results[3] == results[4] == {"ref": "BK-1"}
    assert len(desk.sent) == 4 and len({k for *_, k in desk.sent}) == 1


async def test_a_restored_conversation_remembers_what_it_sent():
    desk = Desk()
    desk.go.set()
    runs = ToolRuns("c1", desk)
    await runs.run(BOOK, {"day": "Friday"})
    again = ToolRuns("c1", desk, json.loads(json.dumps(runs.snapshot())))
    assert await again.run(BOOK, {"day": "Friday"}) == {"ref": "BK-1"} and len(desk.sent) == 1 and await again.settle() == []


async def test_restored_while_in_flight_it_joins_the_request_or_says_the_answer_is_unknown():
    desk = Desk()
    runs = ToolRuns("c1", desk)
    await _cut_in(runs, desk, {"day": "Friday"})
    saved = json.loads(json.dumps(runs.snapshot()))
    here = ToolRuns("c1", desk, saved)                         # the same server: the request is still running
    desk.go.set()
    assert [r["result"] for r in await here.settle()] == [{"ref": "BK-1"}]
    await asyncio.sleep(0)
    elsewhere = ToolRuns("c1", desk, saved)                    # another server, or after a restart
    [late] = await elsewhere.settle()
    assert late["result"]["unknown"] and len(desk.sent) == 1
    await elsewhere.run(BOOK, {"day": "Friday"})
    assert desk.sent[0][2] == desk.sent[1][2]                  # sent again, under the key it had


async def test_an_answer_in_after_the_cut_is_in_the_snapshot():
    desk = Desk()
    runs = ToolRuns("c1", desk)
    await _cut_in(runs, desk, {})
    desk.go.set()
    await asyncio.sleep(0.01)
    [late] = await ToolRuns("c1", desk, json.loads(json.dumps(runs.snapshot()))).settle()
    assert late["result"] == {"ref": "BK-1"}


# ---- in a flow ---------------------------------------------------------------------------------------

FLOW = {
    "id": "visits", "name": "Visits", "global_prompt": "You book visits.", "start_node_id": "agree", "channels": ["voice", "chat"],
    "safety_nets": {"hold_words_before_fixed_line": False},
    "variables": [
        {"id": "day", "description": "day", "question": "Which day?", "start_value": "Friday"},
        {"id": "status", "description": "what the desk said about that day", "depends_on": ["day"]},
        {"id": "ref", "description": "reference"}],
    "tools": [{"id": "book", "description": "Books.", "url": "http://localhost:9/x", "parameters": {"day": "day"}, "ask_first": True, "question": "Shall I book {{day}}?",
               "response_variables": {"ref": "ref", "status": "status"}}],
    "nodes": [
        {"id": "agree", "type": "conversation", "collects": ["day"], "instruction": {"type": "prompt", "text": "Ask for the day."},
         "edges": [eq("book", ["day", "exists"])]},
        {"id": "book", "type": "function", "tool": "book", "args": {"day": "{{day}}"}, "speak_during": "One moment.",
         "edges": [eq("done", ["ref", "exists"])], "else_edge": {"to": "trouble"}, "failure_edge": {"to": "trouble"}},
        {"id": "done", "type": "conversation", "instruction": {"type": "static_text", "text": "Booked, {{ref}}."},
         "edges": [when("bye", "they are done")]},
        {"id": "trouble", "type": "conversation", "instruction": {"type": "static_text", "text": "That didn't work, nothing is booked."},
         "edges": [when("book", "they want another try")]},
        {"id": "bye", "type": "end", "say": "Bye."}]}
YES = "[set book=yes] Great."


async def _at_the_yes(desk, flow=FLOW) -> Script:
    s = Script(flow, {"book": lambda args: desk({"id": "book", "headers": {}}, args)}, "voice")
    assert (await s.start("[] Hi.")).endswith("Shall I book Friday?")
    return s


async def test_cut_off_before_it_is_sent_the_question_is_asked_again_and_it_is_sent_once():
    """They cut in on their own yes: it may be to take it back."""
    desk = Desk()
    desk.go.set()
    s = await _at_the_yes(desk)
    s.replies = [YES]
    pieces = s.conv.send("Yes")
    async for _ in pieces:
        break                                            # cut in on "Great.", before the step runs
    await pieces.aclose()
    s.conv.interrupted()
    assert s.st.node == "agree" and s.calls == []
    assert await s.say("Sorry, go on", "[] Okay.") == "Okay. Shall I book Friday?" and s.calls == []
    assert (await s.say("Yes", YES)).endswith("Booked, BK-1.") and len(s.calls) == 1


async def test_cut_off_in_flight_it_is_not_sent_again_and_the_next_reply_knows():
    desk = Desk()
    s = await _at_the_yes(desk)
    await s.cut_off("Yes", YES, until=desk.arrived)
    assert s.st.node == "agree"
    desk.go.set()
    said = await s.say("Hello?", "[] I'm here.")
    assert "BK-1" in s.prompts[-1]                        # settled before the reply was asked for
    assert said == "I'm here. Booked, BK-1." and s.kinds().count("tool") == 1 and len(s.calls) == 1 and s.st.node == "done"
    assert len(s.st.tool_results) == 1                    # one booking, not listed twice


async def test_still_in_flight_the_next_turn_waits_for_the_same_request(monkeypatch):
    monkeypatch.setattr(tool_runs, "SETTLE_MS", 10)
    desk = Desk()
    s = await _at_the_yes(desk)
    await s.cut_off("Yes", YES, until=desk.arrived)
    asyncio.get_running_loop().call_later(0.05, desk.go.set)
    said = await s.say("Hello?", "[] I'm here.")
    assert "no answer yet" in s.prompts[-1] and said.endswith("Booked, BK-1.") and len(s.calls) == 1


async def test_a_day_changed_while_the_old_booking_is_in_flight(monkeypatch):
    """The desk now holds Friday. The state says so, and nothing about Friday is taken as said about Monday."""
    monkeypatch.setattr(tool_runs, "SETTLE_MS", 10)
    desk = Desk({"ref": "BK-1", "status": "Friday is yours"}, {"ref": "BK-2", "status": "Monday is yours"})
    s = await _at_the_yes(desk)
    await s.cut_off("Yes", YES, until=desk.arrived)
    said = await s.say("Wait, Monday", "[set day=Monday] Okay.")
    assert said == "Okay. Shall I book Monday?" and len(s.calls) == 1        # the yes to Friday is not one to Monday
    desk.go.set()
    await s.say("What about Friday then?", "[] Friday went through.")
    assert "sent with day=Friday" in s.prompts[-1] and "another day than" in s.prompts[-1]
    assert s.st.settled("ref") == "BK-1" and s.st.settled("status") is None and s.st.node == "agree"
    said = await s.say("Yes, Monday too", YES)
    assert said.endswith("Booked, BK-2.") and [a["day"] for _, a in s.calls] == ["Friday", "Monday"]


async def test_an_opening_cut_off_in_a_step_the_system_runs_runs_it_on_the_next_turn():
    flow = copy.deepcopy(FLOW)
    flow["start_node_id"] = "book"
    flow["tools"][0].update(ask_first=False, changes=True)
    flow["nodes"][4:] = [{"id": "again", "type": "conversation", "instruction": {"type": "prompt", "text": "Greet."}, "global": {
        "condition": "never"}, "edges": [when("agree", "always")]}, *flow["nodes"][4:]]
    desk = Desk()
    s = Script(flow, {"book": lambda args: desk({"id": "book", "headers": {}}, args)}, "voice")
    opening = asyncio.ensure_future(s.start())
    await desk.arrived.wait()
    opening.cancel()
    await asyncio.gather(opening, return_exceptions=True)
    s.conv.interrupted()
    desk.go.set()
    assert await s.say("Hello?") == "Booked, BK-1." and len(s.calls) == 1


async def test_cut_off_after_success_it_is_not_sent_again():
    desk = Desk()
    desk.go.set()
    s = await _at_the_yes(desk)
    s.replies = [YES]
    pieces = s.conv.send("Yes")
    async for piece in pieces:
        if "Booked" in piece:
            break
    await pieces.aclose()
    s.conv.interrupted()
    assert s.st.settled("ref") == "BK-1" and s.st.node == "done"
    assert await s.say("Sorry?", "[] It's booked, BK-1.") == "It's booked, BK-1." and len(s.calls) == 1


async def test_no_answer_is_never_announced_as_done_or_failed():
    desk = Desk({"error": "timeout", "unknown": True}, {"ref": "BK-1"})
    desk.go.set()
    s = await _at_the_yes(desk)
    said = await s.say("Yes", YES, "[] I sent it but got no answer, so I can't tell yet. Shall I try again?")
    assert s.st.node == "trouble" and "nothing is booked" not in said and said.endswith("Shall I try again?")
    assert "may or may not have gone through" in s.prompts[-1] and s.st.flow["rules"]["tool_unknown"] in s.prompts[-1]
    assert s.st.flow["rules"]["tool_failed"] not in s.prompts[-1]
    assert (await s.say("Yes, again", "[go book] Sure.")).endswith("Booked, BK-1.")
    assert len(set(s.keys)) == 1 and s.keys[0] and len(s.keys) == 2


async def test_a_plain_failure_still_says_the_steps_own_line():
    desk = Desk({"error": "HTTP 500"})
    desk.go.set()
    s = await _at_the_yes(desk)
    assert (await s.say("Yes", YES)).endswith("That didn't work, nothing is booked.")


async def test_a_lookup_that_got_no_answer_is_a_plain_failure():
    flow = copy.deepcopy(FLOW)
    flow["tools"][0]["ask_first"] = False
    desk = Desk({"error": "timeout", "unknown": True})
    desk.go.set()
    s = Script(flow, {"book": lambda args: desk({"id": "book", "headers": {}}, args)}, "voice")
    assert (await s.start()).endswith("That didn't work, nothing is booked.")


async def test_a_restored_conversation_does_not_book_again():
    desk = Desk()
    s = await _at_the_yes(desk)
    await s.cut_off("Yes", YES, until=desk.arrived)
    saved = json.loads(json.dumps(s.conv.snapshot()))
    desk.go.set()
    again = Script(FLOW, {"book": lambda args: desk({"id": "book", "headers": {}}, args)}, saved=saved)
    assert again.conv.conversation_id == s.conv.conversation_id
    assert (await again.say("Hello?", "[] Hi.")).endswith("Booked, BK-1.") and len(desk.sent) == 1


async def test_a_tool_called_by_the_model_follows_the_same_rules():
    flow = copy.deepcopy(FLOW)
    flow["nodes"][0] = {"id": "agree", "type": "conversation", "tools": ["book"], "instruction": {"type": "prompt", "text": "Book it."},
                        "edges": [when("book", "never")]}
    flow["tools"][0].update(ask_first=False, changes=True)
    desk = Desk()
    s = Script(flow, {"book": lambda args: desk({"id": "book", "headers": {}}, args)}, "voice")
    await s.start("[] Hi.")
    await s.cut_off("Book Friday", '[call book {"day": "Friday"}] One moment.', until=desk.arrived)
    desk.go.set()
    await s.say("Hello?", '[call book {"day": "Friday"}] One moment.', "[] Booked, BK-1.")
    assert len(s.calls) == 1 and s.st.settled("ref") == "BK-1"


# ---- a turn undone because no model answered --------------------------------------------------------------

def _model_speaks_after() -> dict:
    """The step after the booking has no set line, so its reply is a model request, which can fail."""
    flow = copy.deepcopy(FLOW)
    for n in flow["nodes"]:
        if n["id"] in ("done", "trouble"):
            n["instruction"] = {"type": "prompt", "text": "Say how it went."}
    return flow


async def test_rewinding_does_not_undo_a_booking_that_went_out():
    desk = Desk()
    desk.go.set()
    s = await _at_the_yes(desk, _model_speaks_after())
    await s.fail("Yes", YES)
    assert s.st.node == "agree"            # the turn is undone
    assert [m["role"] for m in s.conv.messages] == ["assistant"]
    saved = json.loads(json.dumps(s.conv.snapshot()))
    for again in (s, Script(_model_speaks_after(), {"book": lambda args: desk({"id": "book", "headers": {}}, args)}, saved=saved)):
        said = await again.say("Did that go through?", "[] Yes, your reference is BK-1.")
        assert "BK-1" in again.prompts[-1] and again.st.settled("ref") == "BK-1"    # known, and its values are back
        assert said.startswith("Yes, your reference is BK-1.")
        await again.say("Yes, book it", YES)
        assert again.st.node == "done" and len(desk.sent) == 1
        assert len(again.st.tool_results) == 1


async def test_rewinding_while_the_booking_is_on_its_way(monkeypatch):
    monkeypatch.setattr(tool_runs, "SETTLE_MS", 10)
    desk = Desk()
    s = await _at_the_yes(desk, _model_speaks_after())
    await s.cut_off("Yes", YES, until=desk.arrived)
    await s.fail("Hello?")
    assert s.conv.turn.runs.unanswered()
    await s.fail("Anyone?")
    assert "no answer yet" in s.prompts[-1]
    desk.go.set()
    said = await s.say("Hello?", "[] I'm here.", "[] It's booked, BK-1.")
    assert said.endswith("It's booked, BK-1.") and len(desk.sent) == 1 and s.st.settled("ref") == "BK-1"


async def test_an_answer_taken_in_a_turn_that_is_undone_is_handed_over_again():
    desk = Desk()
    s = await _at_the_yes(desk, _model_speaks_after())
    await s.cut_off("Yes", YES, until=desk.arrived)
    desk.go.set()
    await s.fail("Hello?")                                                # settled, then the model failed
    assert s.st.settled("ref") is None
    await s.say("Hello?", "[] I'm here.", "[] It's booked, BK-1.")
    assert s.st.settled("ref") == "BK-1" and len(desk.sent) == 1


async def test_rewinding_an_unknown_result_keeps_it_unknown():
    desk = Desk({"error": "timeout", "unknown": True}, {"ref": "BK-1"})
    desk.go.set()
    s = await _at_the_yes(desk, _model_speaks_after())
    await s.fail("Yes", YES)
    said = await s.say("Is it booked?", "[] I can't tell, the desk never answered.")
    assert "may or may not have gone through" in s.prompts[-1] and s.st.flow["rules"]["tool_unknown"] in s.prompts[-1]
    assert said.startswith("I can't tell") and s.st.settled("ref") is None
    await s.say("Then book it", YES, "[] Booked.")
    assert s.st.settled("ref") == "BK-1" and len(set(s.keys)) == 1 and len(s.keys) == 2     # the same request again


async def test_a_day_said_in_the_undone_turn_is_not_taken_from_the_booking():
    """The day came and was booked in one turn, then undone: the booking stands, and what day the caller wants now is
    theirs to say."""
    flow = _model_speaks_after()
    flow["variables"][0]["start_value"] = ""
    flow["tools"][0].update(ask_first=False, changes=True)
    desk = Desk({"ref": "BK-1", "status": "ok"})
    desk.go.set()
    s = Script(flow, {"book": lambda args: desk({"id": "book", "headers": {}}, args)}, "voice")
    await s.start("[] Which day?")
    await s.fail("Friday", "[set day=Friday; go book] Sure.")
    await s.say("Hello?", "[] Hi.")
    assert s.st.settled("ref") == "BK-1" and s.st.settled("status") is None and s.st.settled("day") is None
    assert "sent with day=Friday" in s.prompts[-1]
    await s.say("Friday", "[set day=Friday; go book] Sure.", "[] Booked.")
    assert len(desk.sent) == 1 and s.st.settled("status") == "ok"


# ---- what the model and the log see ---------------------------------------------------------------------

async def test_what_the_caller_said_stays_out_of_the_log(monkeypatch):
    from loguru import logger
    lines: list[str] = []
    sink = logger.add(lines.append, level="DEBUG")
    try:
        s = await _at_the_yes(Desk())
        await s.say("Zanzibar", "[set day=Zanzibar] Okay.")
        assert "set day" in "".join(lines) and "Zanzibar" not in "".join(lines)
        monkeypatch.setenv("DUET_LOG_TOOL_DATA", "on")
        await s.say("Zanzibar2", "[set day=Zanzibar2] Okay.")
        assert "Zanzibar2" in "".join(lines)
    finally:
        logger.remove(sink)


async def test_the_page_closing_is_the_conversations_to_know():
    s = await _at_the_yes(Desk())
    s.conv.open_screen()
    s.conv.close_screen()
    assert not s.st.screen_open and s.events[-1]["type"] == "screen" and s.events[-1]["open"] is False


async def test_being_told_of_an_interruption_with_nothing_to_stop_changes_nothing():
    s = await _at_the_yes(Desk())
    before = copy.deepcopy(s.conv.snapshot())
    s.conv.interrupted()
    assert s.conv.snapshot() == before


def test_a_change_stays_in_the_prompt_however_many_lookups_follow():
    from duet.flows.graph import CallState
    st = CallState(load_flow(FLOW), node="agree")
    st.tool_results = [{"tool": "book", "args": {"day": "Friday"}, "result": {"ref": "BK-1"}, "sent_for": {"day": "Friday"}},
                       *({"tool": "look", "args": {}, "result": {"n": i}} for i in range(9))]
    prompt = system_prompt(st)
    assert "BK-1" in prompt and '{"n": 8}' in prompt and '{"n": 3}' not in prompt


def test_changes_is_true_or_false():
    flow = copy.deepcopy(FLOW)
    flow["tools"][0].update(ask_first=False, changes="yes")
    with pytest.raises(ConfigError, match="changes"):
        load_flow(flow)
