"""One switch on a tool, "ask_first": whatever leads to it, nothing is sent until the customer has said yes to exactly
what is about to be sent. In a flow here; a prompt agent's side is in test_prompt_agent.py, over the same asking.py."""

import asyncio
import copy
import json
from datetime import datetime, timezone

import pytest

from duet.flows import tool_runs
from duet.flows.asking import wording
from duet.flows.assistant.lint import lint
from duet.flows.flow_config import ConfigError, load_flow
from tests.flow_script import Script, eq, when

# All an author makes: a step that asks for the date, a step that books with the switch on, an ending.
RENT = {
    "id": "rent", "name": "Camera rental", "global_prompt": "You rent out cameras.", "start_node_id": "ask", "channels": ["voice", "chat"],
    "variables": [{"id": "back_on", "description": "the day the camera comes back", "question": "Which day will you bring it back?"}],
    "tools": [{"id": "book_camera", "description": "Books it.", "url": "http://localhost:9/x", "parameters": {"until": "the day it comes back"},
               "ask_first": True}],
    "nodes": [
        {"id": "ask", "type": "conversation", "collects": ["back_on"], "instruction": {"type": "prompt", "text": "Find out the day."},
         "else_edge": {"to": "book"}},
        {"id": "book", "type": "function", "tool": "book_camera", "args": {"until": "{{back_on}}"}, "else_edge": {"to": "done"}},
        {"id": "done", "type": "end", "say": "You're all set until {{back_on}}. Goodbye."}]}
JUNE_13 = "Book camera: until June 13. Shall I go ahead?"
YES = "[set book_camera=yes] Great."

# With a price looked up for the date, a worded question, and a way out for a no.
QUOTED = copy.deepcopy(RENT)
QUOTED["variables"] += [{"id": "price", "description": "price in rupees"}]
QUOTED["tools"][0].update(question="Until {{until}} for {{price}} rupees. Shall I go ahead?", parameters={"until": "day", "price": "rupees"})
QUOTED["tools"] += [{"id": "quote", "description": "Prices it.", "url": "http://localhost:9/x", "parameters": {"until": "day"},
                     "response_variables": {"price": "price"}}]
QUOTED["nodes"][0].update(else_edge={"to": "quote"}, edges=[when("bye", "they don't want it")])
QUOTED["nodes"][1]["args"]["price"] = "{{price}}"
QUOTED["nodes"] += [{"id": "quote", "type": "function", "tool": "quote", "args": {"until": "{{back_on}}"}, "else_edge": {"to": "book"}},
                    {"id": "bye", "type": "end", "say": "No problem. Nothing is booked."}]


def _flow(base=RENT, **tool) -> dict:
    flow = copy.deepcopy(base)
    flow["tools"][0].update(tool)
    return flow


LEAVES = _flow()
LEAVES["nodes"][0]["edges"] = [when("bye", "they don't want it")]
LEAVES["nodes"].append({"id": "bye", "type": "end", "say": "Nothing is booked."})


async def _price(args):
    return {"price": int(args["until"].split()[-1]) * 100}


def _booked(s: Script) -> list:
    return [args for tool, args in s.calls if tool == "book_camera"]


async def _asked(flow=RENT, channel="chat", **more) -> Script:
    s = Script(flow, {"book_camera": {"ref": "R-1"}, "quote": _price}, channel, **more)
    await s.start("[] Hi. Which day?")
    said = await s.say("till June 13", "[set back_on=June 13; go book] Nice.")
    assert said.endswith("Shall I go ahead?") and _booked(s) == [] and s.st.node == "ask"
    return s


# ---- the whole of it -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("channel", ["chat", "voice"])
async def test_ticking_the_box_is_enough(channel):
    s = await _asked(channel=channel)
    assert s.conv.messages[-1]["content"] == JUNE_13 and len(s.prompts) == 2       # no extra model call
    said = await s.say("Yes please", YES)
    assert _booked(s) == [{"until": "June 13"}] and s.keys[-1]                               # sent once, under a key
    assert said.endswith("You're all set until June 13. Goodbye.") and s.conv.ended


async def test_the_model_is_told_what_was_asked_and_how_to_say_what_they_answered():
    s = await _asked()
    await s.say("Hm", "[] Take your time.")
    before, now = s.prompts[1], s.prompts[2]
    assert "asks the caller for their yes itself" in before and "set book_camera=" not in before
    assert JUNE_13 in now and all(f"set book_camera={said}" in now for said in ("yes", "no", "open"))
    assert "go book (" not in now                         # the way there is the yes, not a go


async def test_a_side_question_is_answered_and_the_question_asked_again():
    s = await _asked()
    said = await s.say("Is there parking?", "[set book_camera=open] Yes, right outside. Shall I book it then?")
    assert said == f"Yes, right outside. {JUNE_13}"        # one question, and it is code's
    await s.say("Yes", YES)
    assert len(_booked(s)) == 1


async def test_a_no_goes_back_to_the_conversation():
    s = await _asked()
    said = await s.say("No, too long", "[set book_camera=no] No problem. Which day suits you better?")
    assert said == "No problem. Which day suits you better?" and s.st.node == "ask" and _booked(s) == []
    said = await s.say("June 11", "[set back_on=June 11] Sure.")
    assert said == "Sure. Book camera: until June 11. Shall I go ahead?"
    await s.say("Yes", YES)
    assert _booked(s) == [{"until": "June 11"}]


@pytest.mark.parametrize("words, notes, booked", [
    ("Yes please", "[set back_on=June 13; go bye] All set! Your camera will be ready.", True),
    ("Yes please", "All set! Your camera will be ready.", True), ("Yes please", "[set book_camera=yes All set! Your camera", True),
    ("No, too expensive", "[set back_on=June 13; go bye] No problem. Goodbye!", False)])
async def test_a_model_that_leaves_the_answer_out_is_asked_for_it_before_a_word_is_said(words, notes, booked):
    """Both seen live. Where the call goes next says nothing: the same way out was written after a yes and after a no."""
    s = await _asked(LEAVES)
    verdict = f"[set book_camera={'yes' if booked else 'no; go bye'}] Right."
    said = await s.say(words, notes, verdict)
    # A no with a goodbye is looked at once more, in case it was only a goodbye.
    assert (any("said none of these" in p for p in s.prompts) or "=yes All" in notes) and len(s.prompts) == (4 if booked else 5)
    assert "All set! Your" not in said and "Goodbye!" not in said and "Shall I" not in said
    assert len(_booked(s)) == booked and s.conv.ended


# As it was run live: the last detail leads straight to the request over an equation edge, and a no has a way out beside it.
STRAIGHT = {
    "id": "rent", "name": "Camera rental", "start_node_id": "ask", "channels": ["voice", "chat"],
    "global_prompt": "You are Mira at Fern Street Cameras, which rents cameras. A camera is 400 rupees a day, picked up today, June 10. "
                     "Be brief and warm.", "llm": {"model": "gpt-4.1"},
    "variables": [{"id": "back_on", "description": "the day the camera comes back", "question": "Which day will you bring it back?"}],
    "tools": [{"id": "book_camera", "description": "Books the camera", "url": "https://shop.example/book", "ask_first": True,
               "parameters": {"until": "the day it comes back"}}],
    "nodes": [
        {"id": "ask", "type": "conversation", "name": "Dates", "collects": ["back_on"],
         "instruction": {"type": "prompt", "text": "Find out which day they bring the camera back. Answer their questions."},
         "edges": [{"id": "e1", "to": "book_it", "condition": {"type": "equation", "rules": [["back_on", "exists"]]}},
                   {"id": "e2", "to": "bye", "condition": {"type": "prompt", "text": "they do not want the camera"}}]},
        {"id": "book_it", "type": "function", "name": "Book", "tool": "book_camera", "args": {"until": "{{back_on}}"}, "edges": [],
         "else_edge": {"id": "e3", "to": "done"}},
        {"id": "done", "type": "end", "name": "Done", "say": "You're all set until {{back_on}}. Goodbye."},
        {"id": "bye", "type": "end", "name": "Bye", "say": "No problem. Nothing is booked. Goodbye."}]}
JUNE_11 = "Book camera: until June 11. Shall I go ahead?"


async def _straight() -> Script:
    s = Script(STRAIGHT, {"book_camera": {"ref": "R-1"}})
    await s.start("[] Hi! Which day?")
    assert (await s.say("Camera until June 11 please", "[set back_on=June 11] Sure.")).endswith(JUNE_11)
    return s


@pytest.mark.parametrize("words, heard", [("", "No problem. Nothing is booked. Goodbye."), (" That's fine, bye!", "That's fine, bye!")])
async def test_a_no_takes_the_way_out_though_the_day_still_leads_to_the_booking(words, heard):
    s = await _straight()
    said = await s.say("No, too expensive", f"[set book_camera=no; go bye]{words}")
    assert said == heard and s.conv.ended["id"] == "bye" and _booked(s) == []


async def test_after_a_no_the_same_request_is_not_asked_about_by_itself():
    s = await _straight()
    assert await s.say("No, too expensive", "[set book_camera=no] I see.") == "I see."
    back = Script(STRAIGHT, saved=json.loads(json.dumps(s.conv.snapshot())))
    assert await back.say("Is it heavy?", "[] Not at all.") == "Not at all."
    assert await s.say("Is it heavy?", "[] Not at all.") == "Not at all."
    assert '"no" (settled)' in s.prompts[-1] and "go book_it (" not in s.prompts[-1]


@pytest.mark.parametrize("notes", ["[set book_camera=yes] Sure.", "[go book_it] Sure."])
async def test_a_person_who_wants_it_after_all_is_asked_once_more(notes):
    s = await _straight()
    await s.say("No, too expensive", "[set book_camera=no] I see.")
    assert (await s.say("Oh well, book it", notes)).endswith(JUNE_11) and _booked(s) == []
    await s.say("Yes", YES)
    assert _booked(s) == [{"until": "June 11"}] and s.conv.ended["id"] == "done"


@pytest.mark.parametrize("notes", ["[set back_on=June 12] Sure.", "[set book_camera=no; set back_on=June 12] Sure."])
async def test_a_changed_day_after_a_no_is_another_question(notes):
    s = await _straight()
    if "=no" not in notes:
        await s.say("No, too expensive", "[set book_camera=no] I see.")
    assert (await s.say("Till June 12 then", notes)).endswith("Book camera: until June 12. Shall I go ahead?")


async def test_a_day_picked_on_the_website_is_asked_about_and_the_yes_counts():
    """The reply after the event may not leave for an ending: it ends with the question, and the call stays with it."""
    s = Script(STRAIGHT, {"book_camera": {"ref": "R-1"}})
    await s.start("[] Hi! Which day?")
    s.replies += ["[go bye] Goodbye!", "[] Right."]
    said = await s.listen(s.conv.event("day_picked", {"back_on": "June 11"}))
    assert said.endswith(JUNE_11) and "Goodbye" not in said and s.st.node == "ask"
    await s.say("Yes", YES)
    assert _booked(s) == [{"until": "June 11"}]


@pytest.mark.parametrize("words, said", [
    ("Battery included. Book camera: until June 11.", "Battery included."),
    ("Battery included. Just to be sure\u2014book camera: until June 11.", "Battery included."),
    ("Ok. June 1 is fine.", "Ok. June 1 is fine.")])
async def test_what_the_question_says_is_not_said_twice(words, said):
    s = Script(STRAIGHT)
    await s.start("[] Hi! Which day?")
    assert await s.say("June 11", f"[set back_on=June 11] {words}") == f"{said} {JUNE_11}"


async def test_every_prompt_names_the_day_the_call_started():
    s = Script(STRAIGHT)
    s.st.started = datetime(2026, 6, 10, 23, 30, tzinfo=timezone.utc)
    await s.start("[] Hi! Which day?")
    await s.say("June 11", "[set back_on=June 11] Sure.")
    assert all("Today is Wednesday, June 10, 2026" in p for p in s.prompts)
    assert '"June 12" stays "June 12"' in s.prompts[-1]


async def test_a_model_that_leaves_the_answer_out_twice_does_not_end_the_call_on_it():
    s = await _asked(LEAVES)
    said = await s.say("Yes please", "[go bye] All set!", "[go bye] All set! Goodbye.")
    assert said == JUNE_13 and not s.conv.ended and len(s.prompts) == 4


async def test_the_natural_way_to_note_a_no_is_read():
    s = await _asked(LEAVES)
    said = await s.say("No, too expensive", "[set book_camera=no; go bye] No problem.")
    assert s.conv.ended and "Shall I" not in said and _booked(s) == [] and len(s.prompts) == 4


async def test_a_person_who_asks_for_someone_else_need_not_answer_first():
    flow = _flow()
    flow["nodes"].append({"id": "human", "type": "transfer", "say": "Putting you through.", "destination": "+15550100",
                          "global": {"condition": "they want a person"}})
    s = await _asked(flow)
    await s.say("Can I talk to a person?", "[go human] Of course.")
    assert s.st.ended == "human" and len(s.prompts) == 3


async def test_an_opening_is_one_request():
    s = Script(RENT)
    await s.start("[] Hi.")
    assert len(s.prompts) == 1 and "second_reply" not in s.kinds()


async def test_a_no_that_ends_it_takes_the_way_out():
    s = await _asked(QUOTED)
    said = await s.say("No, leave it", "[set book_camera=no; go bye] No problem at all.")
    assert s.st.ended == "bye" and _booked(s) == [] and "Shall I" not in said


@pytest.mark.parametrize("notes", ["[set back_on=June 15]", "[set book_camera=yes; set back_on=June 15]", "[set book_camera=no; set back_on=June 15; go book]"])
async def test_a_change_is_asked_about_with_the_new_details(notes):
    s = await _asked(QUOTED)
    said = await s.say("Yes, but make it June 15", f"{notes} Okay.")
    # Priced again too, and in a chat its words wait for the price.
    assert _booked(s) == [] and said == "Until June 15 for 1500 rupees. Shall I go ahead?"
    await s.say("Yes", YES)
    assert _booked(s) == [{"until": "June 15", "price": "1500"}]


async def test_a_change_that_reaches_the_step_by_the_models_choice_is_asked_about_too():
    flow = _flow()
    flow["nodes"][0].update(else_edge=None, edges=[when("book", "they gave the day")])
    s = await _asked(flow)
    assert (await s.say("June 15 rather", "[set back_on=June 15] Okay.")).endswith("until June 15. Shall I go ahead?")


# ---- no way around it ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("notes", ["[go book]", "[go done]", "[]", "[set something_else=yes]", "[set book_camera=maybe]", "[confirm back_on; go book]"])
async def test_nothing_else_counts_as_the_yes(notes):
    s = await _asked()
    said = await s.say("yes go ahead", f"{notes} Great, let's get that booked for you!", "[] Sure.")
    assert _booked(s) == [] and said.endswith(JUNE_13)      # never a promise and silence: the question again


async def test_a_yes_before_the_question_is_not_one():
    s = Script(RENT)
    await s.start("[] Hi.")
    said = await s.say("June 13, and yes, just do it", "[set back_on=June 13; set book_camera=yes; go book] Sure.")
    assert _booked(s) == [] and said.endswith(JUNE_13)


async def test_a_price_that_moves_after_the_question_is_asked_about_again():
    s = await _asked(QUOTED)
    s.st.store("price", "1450")
    said = await s.say("Yes", "[set book_camera=yes] Great.")
    assert _booked(s) == [] and said.endswith("Shall I go ahead?")


@pytest.mark.parametrize("channel", ["chat", "voice"])
async def test_a_tool_the_model_calls_waits_too(channel):
    flow = _flow()
    flow["nodes"] = [{**flow["nodes"][0], "tools": ["book_camera"], "else_edge": None, "edges": [when("done", "it is booked")]}, flow["nodes"][2]]
    s = Script(flow, {"book_camera": {"ref": "R-1"}}, channel)
    await s.start("[] Hi.")
    call = '[set back_on=June 13; call book_camera {"until": "June 13"}] One moment.'
    assert await s.say("June 13", call) == JUNE_13 and _booked(s) == []
    assert (await s.say("June 14", '[call book_camera {"until": "June 14"}] Sure.')).endswith("until June 14. Shall I go ahead?")
    assert await s.say("Yes", YES, "[] It's booked, R-1.") == "Great. It's booked, R-1." and _booked(s) == [{"until": "June 14"}]
    # calling it again with the same arguments, once they answered, is the other way to say it
    t = Script(flow, {"book_camera": {"ref": "R-1"}}, channel)
    await t.start("[] Hi.")
    await t.say("June 13", call)
    await t.say("Yes", '[call book_camera {"until": "June 13"}] Great.', "[] Done.")
    assert _booked(t) == [{"until": "June 13"}]


async def test_what_the_website_reports_is_not_the_customers_yes():
    s = await _asked()
    s.replies = [YES]
    said = await s.listen(s.conv.event("page_opened"))
    assert _booked(s) == [] and said.endswith(JUNE_13)


async def test_a_card_number_is_not_read_out_in_the_question():
    s = Script(RENT)
    await s.start("[] Hi.")
    said = await s.say("4111 1111 1111 1111", "[set back_on=4111 1111 1111 1111; go book] Sure.")
    assert "Shall I" not in said and s.calls == []


# ---- what is missing is asked for first ------------------------------------------------------------------------

UNPRICED = _flow(parameters={"until": "day", "price": "rupees"})
UNPRICED["variables"] += [{"id": "price", "description": "total price, 400 a day"}]
UNPRICED["nodes"][1]["args"]["price"] = "{{price}}"


@pytest.mark.parametrize("collects", [["back_on"], ["back_on", "price"]])
async def test_a_value_the_model_said_and_never_noted_is_asked_of_it_once_more(collects):
    """Real models said "that's 1200 rupees, shall I book it?" and noted only the date."""
    flow = copy.deepcopy(UNPRICED)
    flow["nodes"][0]["collects"] = collects
    s = Script(flow, {"book_camera": {}})
    await s.start("[] Hi.")
    said = await s.say("June 13", "[set back_on=June 13; sum 3*400=1200; go book] That's 1200 rupees. Shall I book it?", "[set price=1200; go book] That's 1200 rupees.")
    assert said == "Book camera: until June 13, price 1200. Shall I go ahead?"
    assert "price (total price, 400 a day)" in s.prompts[-1] and len(s.prompts) == 3
    await s.say("Yes", YES)
    assert _booked(s) == [{"until": "June 13", "price": "1200"}]


async def test_a_value_only_the_customer_knows_is_asked_for():
    flow = copy.deepcopy(UNPRICED)
    flow["variables"][1].update(id="name", description="their name", question="What's your name?")
    flow["nodes"][1]["args"] = {"until": "{{back_on}}", "price": "{{name}}"}
    s = Script(flow, {"book_camera": {}})
    await s.start("[] Hi.")
    said = await s.say("June 13", "[set back_on=June 13] Sure.", "[] Sure.")
    assert said == "Sure. What's your name?" and s.calls == []
    assert (await s.say("Asha", "[set name=Asha] Thanks.")).endswith("Shall I go ahead?")


async def test_what_the_tool_can_do_without_is_not_asked_for():
    flow = copy.deepcopy(UNPRICED)
    flow["tools"][0]["parameters"]["price"] = "rupees (optional)"
    s = await _asked(flow)
    assert s.conv.messages[-1]["content"].endswith(JUNE_13)


# ---- a question they did not hear was not asked --------------------------------------------------------------------

async def test_a_question_cut_off_while_it_is_said_was_not_asked():
    s = Script(RENT, {"book_camera": {}}, "voice")
    await s.start("[] Hi.")
    s.replies = ["[set back_on=June 13; go book] Sure."]
    pieces = s.conv.send("June 13")
    async for piece in pieces:
        if "until" in piece:
            break
    await pieces.aclose()
    s.conv.interrupted()
    assert (await s.say("Yes yes", YES)).endswith(JUNE_13) and _booked(s) == []
    await s.say("Yes!", YES)
    assert len(_booked(s)) == 1


@pytest.mark.parametrize("heard, booked", [("Nice. Book camera: until", 0), ("Nice. Book camera until June 13 shall I go ahead", 1)])
async def test_a_shell_that_knows_what_was_heard_can_say_so_after_the_turn(heard, booked):
    s = await _asked(channel="voice")
    s.conv.interrupted(heard)
    await s.say("Yes", YES)
    assert len(_booked(s)) == booked


async def test_the_question_survives_a_snapshot_and_a_rewind():
    s = await _asked()
    saved = json.loads(json.dumps(s.conv.snapshot()))
    again = Script(RENT, {"book_camera": {}}, saved=saved)
    await again.say("Yes", YES)
    assert len(_booked(again)) == 1
    await s.fail("Yes")
    assert _booked(s) == []
    await s.say("Yes", YES)
    assert len(_booked(s)) == 1


# ---- one change at a time -----------------------------------------------------------------------------------------

async def test_a_second_change_waits_until_the_customer_knows_of_the_first(monkeypatch):
    monkeypatch.setattr(tool_runs, "SETTLE_MS", 10)
    arrived, go = asyncio.Event(), asyncio.Event()

    async def desk(args):
        if not arrived.is_set():
            arrived.set()
            await go.wait()
        return {"ref": f"R-{args['until']}"}
    s = Script(RENT, {"book_camera": desk}, "voice")
    await s.start("[] Hi.")
    await s.say("June 13", "[set back_on=June 13; go book] Sure.")
    await s.cut_off("Yes", YES, until=arrived)
    assert (await s.say("No wait, June 12", "[set back_on=June 12] Sure.")).endswith("until June 12. Shall I go ahead?")
    said = await s.say("Yes", YES, "[] June 13 has no answer yet.")
    assert len(_booked(s)) == 1 and said == "June 13 has no answer yet. Book camera: until June 12. Shall I go ahead?"
    go.set()
    said = await s.say("Yes", YES, "[] June 13 went through.")       # said before they heard of June 13
    assert len(_booked(s)) == 1 and said.startswith("June 13 went through.") and said.endswith("Shall I go ahead?")
    await s.say("Yes, both", YES)
    assert [a["until"] for a in _booked(s)] == ["June 13", "June 12"]


async def test_on_its_own_a_tool_is_sent_one_request_at_a_time():
    slow, sent = asyncio.Event(), []

    async def desk(tool, args):
        sent.append(args["n"])
        await slow.wait()
        return {"n": args["n"]}
    runs = tool_runs.ToolRuns("c", desk)
    book = {"id": "book", "headers": {}, "changes": True}
    both = [asyncio.ensure_future(runs.run(book, {"n": n})) for n in (1, 2)]
    await asyncio.sleep(0.01)
    assert sent == [1] and [r["args"] for r in runs.unanswered()] == [{"n": 1}]
    slow.set()
    assert await asyncio.gather(*both) == [{"n": 1}, {"n": 2}] and sent == [1, 2]


# ---- what a tool returned is out of date once its arguments change ---------------------------------------------------

async def test_a_looked_up_value_goes_with_what_it_was_looked_up_with():
    s = await _asked(QUOTED)
    assert s.st.settled("price") == "1300"
    s.st.apply_values([("wrong", "back_on")])
    assert s.st.settled("price") is None
    # what a booking returned stays: without its reference the next request would be another booking, not a change of it
    booked = await _asked(_flow(QUOTED, response_variables={"ref": "ref"}) | {"variables": [*QUOTED["variables"], {"id": "ref", "description": "x"}]})
    await booked.say("Yes", YES)
    booked.st.apply_values([("wrong", "back_on")])
    assert booked.st.settled("ref") == "R-1" and booked.st.settled("price") is None
    s.st.vars["price"].value, s.st.vars["price"].status = "900", "done"     # said by them, not looked up
    s.st.sources.pop("price", None)
    s.st.apply_values([("set", "back_on", "June 20")])
    assert s.st.settled("price") == "900"


# ---- the question, and what an author can get wrong --------------------------------------------------------------------

@pytest.mark.parametrize("tool, args, says", [
    ({"id": "cancel_visit"}, {}, "Cancel visit. Shall I go ahead?"),
    ({"id": "book"}, {"day": "Friday", "bike_size": 54, "note": ""}, "Book: day Friday, bike size 54. Shall I go ahead?"),
    ({"id": "book", "question": "Book {{day}} for {{people}}?"}, {"day": "Friday", "people": 0}, "Book Friday for 0?"),
    ({"id": "book", "question": "Book {{day}} for {{people}}?"}, {"day": "Friday"}, "Book: day Friday. Shall I go ahead?")])   # never a gap
def test_the_question_is_made_from_what_would_be_sent(tool, args, says):
    assert wording({"question": "", **tool}, args, "{request}. Shall I go ahead?") == says


def test_the_agents_own_language():
    s = Script({**RENT, "rules": {"ask_first": "{request}. ¿Sigo adelante?"}})
    assert s.st.questions.rule == "{request}. ¿Sigo adelante?"


@pytest.mark.parametrize("tool, words", [({"ask_first": "Shall I?"}, "ask_first must be true or false"),
                                         ({"question": "For {{cost}}?"}, "mentions {{cost}}")])
def test_mistakes_are_named(tool, words):
    with pytest.raises(ConfigError, match=words):
        load_flow(_flow(**tool))


def test_a_flow_cannot_open_with_a_request_that_waits():
    flow = _flow()
    flow["start_node_id"] = "book"
    flow["nodes"][0]["global"] = {"condition": "always"}
    with pytest.raises(ConfigError, match="put a conversation step before it"):
        load_flow(flow)


def test_asking_first_is_all_an_author_sets():
    assert load_flow(RENT)["tools"][0]["changes"] is True
    assert not any("book_camera" in f and "mock" not in f for f in lint(RENT))
    assert any("does not say until" in f for f in lint(_flow(question="Shall I book it?")))


def test_yes_and_true_are_the_same_answer_to_a_yes_or_no_detail():
    flow = _flow()
    flow["variables"].append({"id": "member", "description": "is a member", "type": "boolean"})
    flow["nodes"][0].update(collects=["back_on", "member"], edges=[eq("done", ["member", "==", "yes"])])
    s = Script(flow)
    for value, holds in (("yes", True), ("true", True), ("no", False), ("False", False)):
        s.st.vars["member"].value, s.st.vars["member"].status = value, "done"
        assert (s.st.way_out(s.st.nodes["ask"], None, True) == "done") is holds


def test_confirm_is_true_or_false():
    flow = _flow()
    flow["variables"][0]["confirm"] = "never"      # a word, so it would mean yes
    with pytest.raises(ConfigError, match="confirm must be true or false"):
        load_flow(flow)
