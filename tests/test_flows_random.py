"""Generated conversations against the flow engine (flow_fuzz.py has the rules and how one is made), and the defects they
found, each as a test of its own in its shortest form.

A longer run: ``DUET_FUZZ_CONVERSATIONS=5000 DUET_FUZZ_FIRST=20000 pytest tests/test_flows_random.py``. A failure prints
its smallest form and the ``play(Plan(...))`` that replays it."""

from __future__ import annotations

import asyncio
import json
import os
from collections import Counter

import pytest
from flow_fuzz import Plan, check, smaller
from flow_script import Script, eq, when

from duet.flows import agents
from duet.flows.prompt_turn import Call

CONVERSATIONS = int(os.getenv("DUET_FUZZ_CONVERSATIONS", "240"))
FIRST = int(os.getenv("DUET_FUZZ_FIRST", "0"))


def test_generated_conversations_keep_every_rule():
    seen, sent = Counter(), Counter()
    for seed in range(FIRST, FIRST + CONVERSATIONS):
        out = check(Plan(seed))
        assert not out.broken, "\n" + smaller(out).report()
        seen.update(out.play.seen)
        sent.update(one.tool for one in out.play.world.sent)
    if CONVERSATIONS >= 100:   # a generator that stopped reaching the hard parts would pass too
        assert sent["book"] >= CONVERSATIONS / 4 and seen["cut"] >= CONVERSATIONS / 20


def test_a_plan_always_plays_the_same_way():
    first, again = check(Plan(7)), check(Plan(7))
    assert first.play.lines == again.play.lines


# ---- defects found so and fixed, each in its shortest form ------------------------------------------

def talk(nid: str, text: str = "Talk about it.", static: bool = False, **more) -> dict:
    return {"id": nid, "type": "conversation", "instruction": {"type": "static_text" if static else "prompt", "text": text}, **more}


def tool(tid: str, params: list[str], fills: dict, **more) -> dict:
    return {"id": tid, "description": tid, "url": f"https://studio.example/{tid}", "parameters": {p: p for p in params},
            "response_variables": fills, **more}


ASKS = {"ask_first": True, "question": "Shall I book {{day}} at {{time}} for {{price}}?"}


def studio(**nodes: dict) -> dict:
    """Day, price (looked up), time, booking, which asks first. ``nodes``: what to change in a step, by its id."""
    def var(vid: str, question: str = "", **more) -> dict:
        return {"id": vid, "description": vid, "question": question, **more}

    flow = {
        "id": "studio", "name": "Studio", "global_prompt": "You book the studio.", "channels": ["voice", "chat"], "start_node_id": "ask_day",
        "variables": [var("day", "Which day?"), var("time", "What time?", depends_on=["day"]), var("price", depends_on=["day"]),
                      var("ref", depends_on=["day", "time"]), var("topic")],
        "tools": [tool("quote", ["day"], {"price": "price"}), tool("book", ["day", "time", "price"], {"ref": "ref"}, **ASKS),
                  tool("ticket", ["topic"], {}, changes=True)],
        "nodes": [
            talk("ask_day", collects=["day"], tools=["ticket"], edges=[eq("quote", ["day", "exists"])]),
            {"id": "quote", "type": "function", "tool": "quote", "args": {"day": "{{day}}"},
             "edges": [eq("ask_time", ["price", "exists"])], "else_edge": {"to": "no_quote"}},
            talk("no_quote", edges=[when("ask_day", "try again")]),
            talk("ask_time", collects=["time"], edges=[eq("agree", ["time", "exists"])]),
            talk("agree", edges=[when("book", "they want it"), when("declined", "they do not want it")]),
            {"id": "book", "type": "function", "tool": "book", "args": {v: "{{" + v + "}}" for v in ("day", "time", "price")},
             "else_edge": {"to": "booked"}, "failure_edge": {"to": "refused"}},
            talk("booked", "Booked for {{day}}.", True, edges=[when("bye", "they are done")]),
            talk("refused", "That booking was refused.", True, edges=[when("agree", "try again"), when("bye", "leave it")]),
            {"id": "bye", "type": "end", "say": "Goodbye."}, {"id": "declined", "type": "end", "say": "Fine, leaving it there."},
            talk("faq", **{"global": {"condition": "they ask about the studio", "go_back_when": "answered"}}),
            {"id": "human", "type": "transfer", "say": "Putting you through.", "destination": "+15550100",
             "global": {"condition": "they want a person"}}]}
    for node in flow["nodes"]:
        node.update(nodes.get(node["id"], {}))
    return flow


def studio_by_call(*ways: dict) -> dict:
    """The same, with the booking sent by the model's own call instead of by a step. ``ways``: more ways out of that step."""
    flow = studio(agree={"tools": ["book"], "edges": [eq("booked", ["ref", "exists"]), *ways, when("declined", "they do not want it")]})
    flow["nodes"] = [n for n in flow["nodes"] if n["id"] not in ("book", "refused")]
    return flow


QUOTE, BOOK = {"price": "40"}, {"ref": "R1"}
CALL_BOOK = '[call book {"day": "Friday", "time": "10", "price": "40"}]'


def script(flow: dict | None = None, channel: str = "chat", **answers) -> Script:
    return Script(flow or studio(), {"quote": QUOTE, "book": BOOK, **answers}, channel)


def days(s: Script, tool: str) -> list[str]:
    return [args["day"] for name, args in s.calls if name == tool]


async def at_the_time(s: Script) -> None:
    await s.start("[] Which day?")
    assert await s.say("Friday", "[set day=Friday] Right.", "[] What time?")
    assert s.st.node == "ask_time"


async def at_the_question(s: Script) -> None:
    await at_the_time(s)
    await s.say("10", "[set time=10] Good.")
    assert "Shall I book Friday at 10 for 40?" in await s.say("okay", CALL_BOOK if "book" not in s.st.nodes else "[go book] Right.")


async def cut_off_in_the_lookup(s: Script, words: str, *replies: str) -> None:
    at_work = asyncio.Event()

    async def slow(args):
        at_work.set()
        await asyncio.sleep(60)
    s.answers["quote"] = slow
    await s.cut_off(words, *replies, until=at_work)
    s.replies.clear()
    s.answers["quote"] = {"price": "50"}


def test_a_noted_price_does_not_keep_the_old_days_price():
    async def go():
        s = script()
        await at_the_question(s)
        s.answers["quote"] = {"error": "HTTP 503"}
        said = await s.say("make it Monday at 11", "[set day=Monday; set time=11; set price=45] Sure.", "[] I could not get a price.")
        assert "Monday at 11 for 40" not in said
        assert s.st.values().get("price") is None
    asyncio.run(go())


def test_a_noted_reference_does_not_make_the_new_day_look_booked():
    async def go():
        s = script(studio_by_call())
        await at_the_question(s)
        await s.say("yes", '[set book=yes] Okay.", CALL_BOOK + " Okay.', "[] Done.")
        said = await s.say("make it Monday at 11", "[set day=Monday; set time=11; set ref=R1] Sure.", "[] Sure.")
        s.replies.clear()
        assert days(s, "book") == ["Friday"]
        assert "Booked for Monday" not in said + await s.say("okay?", "[]", "[] Yes.")
    asyncio.run(go())


def test_a_change_with_unreadable_arguments_is_not_sent():
    async def go():
        s = script()
        await s.start("[] Which day?")
        await s.say("the heating is broken", '[call ticket {"topic": "heating",}] One moment.', "[] Done.")
        assert ("ticket", {}) not in s.calls
    asyncio.run(go())


def test_an_app_event_that_changes_the_day_looks_the_price_up_again():
    async def go():
        s = script()
        await at_the_question(s)
        s.replies = ["[] Monday then.", "[] Monday then."]
        await s.listen(s.conv.event("day_picked", {"day": "Monday"}))
        s.replies.clear()
        await s.say("at 11", "[set time=11] Sure.", "[] Sure.")
        assert days(s, "quote") == ["Friday", "Monday"]
    asyncio.run(go())


def test_a_new_day_and_time_together_look_the_price_up_again():
    async def go():
        s = script()
        await at_the_question(s)
        await s.say("another day please", "[wrong day; go ask_day] Sure, which day?")
        await s.say("Monday at 11", "[set day=Monday; set time=11] Right.", "[] Right.")
        assert days(s, "quote") == ["Friday", "Monday"]
    asyncio.run(go())


def test_a_lookup_cut_off_after_a_change_is_made_again():
    async def go():
        s = script()
        await at_the_question(s)
        await cut_off_in_the_lookup(s, "make it Monday", "[set day=Monday; go ask_day] Sure.")
        await s.say("and at 11", "[set time=11] Right.", "[] Right.")
        await s.say("hello?", "[] Yes.", "[] Yes.")
        assert days(s, "quote") == ["Friday", "Monday", "Monday"]
    asyncio.run(go())


def test_trying_the_same_day_again_looks_it_up_again():
    async def go():
        s = script(quote={"error": "HTTP 503"})
        await s.start("[] Which day?")
        await s.say("Friday", "[set day=Friday] Right.", "[] No price. Try again?")
        await s.say("yes", "[go ask_day] Sure, which day?")
        s.replies.clear()
        await s.say("Friday", "[set day=Friday] Okay.", "[] Okay.")
        assert days(s, "quote") == ["Friday", "Friday"]
    asyncio.run(go())


def test_a_change_after_cutting_in_on_a_hand_off_does_not_hang_up():
    async def go():
        s = script()
        await at_the_question(s)
        s.replies = ["[go human] Sure."]
        turn = s.conv.send("a person please")
        async for _ in turn:
            break
        await turn.aclose()
        s.conv.interrupted()
        await s.say("no wait, make it Monday", "[set day=Monday; go ask_day] Of course.", "[] Monday, sure.")
        assert s.st.node == "ask_time" and s.conv.ended is None
    asyncio.run(go())


def test_a_cut_off_way_back_from_an_aside_can_be_taken_again():
    async def go():
        s = script()
        await s.start("[] Which day?")
        await s.say("Friday. Is there parking?", "[set day=Friday; go faq] There is.")
        await cut_off_in_the_lookup(s, "great", "[go back] Sure.")
        await s.say("sorry, go on", "[go back] Sure.", "[] What time?")
        assert s.st.node != "faq"
    asyncio.run(go())


def test_coming_back_to_a_booking_without_an_answer_does_not_call_it_refused():
    async def go():
        s = script(book={"error": "ReadTimeout", "unknown": True})
        await at_the_question(s)
        assert "refused" not in await s.say("yes", "[set book=yes] Okay.", "[] I have no answer on that yet.")
        await s.say("is there parking?", "[go faq] There is.")
        assert "refused" not in await s.say("right, thanks", "[go back]", "[] Still no answer.")
    asyncio.run(go())


def test_a_reply_without_words_is_asked_for_again():
    async def go():
        s = script()
        await s.start("[] Which day?")
        assert await s.say("is there parking?", "[go faq]", "[] There is.")
    asyncio.run(go())


def test_unclosed_notes_after_a_booking_do_not_leave_silence():
    async def go():
        s = script(studio(booked={"instruction": {"type": "prompt", "text": "Say it is booked."}}))
        await at_the_question(s)
        assert await s.say("yes", "[set book=yes]", "[set ref=R1 You are booked for Friday.", "[] You are booked for Friday.")
    asyncio.run(go())


def test_a_bracket_among_the_words_does_not_end_unclosed_notes():
    async def go():
        s = script()
        await s.start("[] Which day?")
        await s.say("Friday", "[set day=Friday\nOpen [Settings] now.", "[] What time?")
        assert days(s, "quote") in ([], ["Friday"])
    asyncio.run(go())


def test_a_tap_moves_the_call_on_after_a_restore_too():
    async def go():
        async def tapped(restored: bool) -> list[str]:
            s = script()
            await at_the_question(s)
            await s.tap({"day": "Monday"}, "Monday, got it.")   # no notes, so nothing has moved yet
            if restored:
                s = Script(studio(), s.answers, saved=json.loads(json.dumps(s.conv.snapshot())))
            s.replies, s.calls = [], []
            await s.say("so?", "[] Right.", "[] Right.")
            return days(s, "quote")
        assert await tapped(restored=True) == await tapped(restored=False) == ["Monday"]
    asyncio.run(go())


def test_a_booking_is_not_announced_when_the_day_changed():
    async def go():
        s = script()
        await at_the_question(s)
        said = await s.say("yes but make it Monday", "[set book=yes; set day=Monday; go book] I'm booking that for you now.", "[] What time?")
        assert "booking that" not in said
    asyncio.run(go())


def test_a_failed_lookup_that_leads_back_to_the_question_does_not_raise():
    async def go():
        s = script(studio(quote={"failure_edge": {"to": "ask_day"}}), quote={"error": "HTTP 503"})
        await s.start("[] Which day?")
        assert await s.say("Friday", "[set day=Friday] Right.", "[] No price for Friday.")
    asyncio.run(go())


# About asking first (duet/flows/asking.py).

def test_a_yes_books_when_the_step_can_also_go_back_to_the_day():
    async def go():
        flow = studio_by_call(when("ask_day", "they want another day"))
        flow["nodes"].insert(0, talk("greet", edges=[when("ask_day", "they want to book")]))
        flow["start_node_id"] = "greet"
        s = script(flow)
        await s.start("[] Hello.")
        await s.say("Friday at 10 please", "[set day=Friday; set time=10; go ask_day] Sure.", "[] That is free.")
        assert "Shall I book" in await s.say("book it", CALL_BOOK)
        await s.say("yes", "[set book=yes] Okay.", "[] Okay.")
        assert days(s, "book") == ["Friday"]
    asyncio.run(go())


def test_an_earlier_request_repeated_while_another_waits_for_its_yes_does_not_raise():
    async def go():
        flow = studio()
        flow["tools"][2] = tool("ticket", ["topic"], {}, ask_first=True, question="Shall I report {{topic}}?")
        s = script(flow)
        await s.start("[] Which day?")
        await s.say("the heating is broken", '[call ticket {"topic": "heating"}] Sure.')
        await s.say("yes", "[set ticket=yes] Okay.", "[] Reported.")
        s.replies.clear()
        assert "Shall I report keys?" in await s.say("and the keys are lost", '[call ticket {"topic": "keys"}] Sure.')
        await s.say("did the heating go through?", '[call ticket {"topic": "heating"}] Sure.', "[] It did.")
    asyncio.run(go())


def test_an_argument_nobody_was_asked_about_is_not_sent():
    async def go():
        s = script(studio_by_call())
        await at_the_time(s)
        await s.say("10", "[set time=10] Good.")
        said = await s.say("book it", CALL_BOOK.replace('"}]', '", "nights": "3"}]'))
        await s.say("yes", "[set book=yes] Okay.", "[] Done.")
        assert "3" in said or all("nights" not in args for _, args in s.calls)
    asyncio.run(go())


@pytest.mark.parametrize("answer", ["[set book=yes\nLovely.", '[set book=no; call ticket {"topic": "heating"}\nI will report that.', "set book=yes"])
def test_an_answer_without_its_brackets_is_not_spoken(answer):
    async def go():
        s = script()
        await at_the_question(s)
        assert "book=" not in await s.say("well", answer, "[] Okay.")
    asyncio.run(go())


def test_notes_without_brackets_are_not_spoken_when_the_model_is_asked_again():
    async def go():
        s = script(studio(ask_time={"edges": [when("book", "book it")]}))
        await at_the_time(s)
        assert "go ask_time" not in await s.say("book it", "[go book] Right.", "go ask_time\nWhat time suits you?")
    asyncio.run(go())


def test_a_prompt_agent_asks_once_when_it_looks_something_up_first():
    async def go():
        agent = agents.load_agent({
            "kind": "prompt", "id": "studio", "name": "Studio", "prompt": "You book the studio.", "channels": ["chat"],
            "tools": [tool("quote", ["day"], {"price": "price"}), tool("book", ["day", "time", "price"], {"ref": "ref"}, **ASKS)]})
        rounds = [["Do you want me to get that booked? ", Call("c1", "quote", '{"day": "Friday"}')],
                  [Call("c2", "book", '{"day": "Friday", "time": "10", "price": "40"}')]]

        async def reply(items):
            for item in items:
                yield item

        async def answer(tool, args):
            return QUOTE
        conv = agents.conversation(agent, "chat", stream=lambda request: reply(rounds.pop(0)), tool=answer)
        said = "".join([p async for p in conv.send("Friday at 10")])
        assert "Shall I book Friday at 10 for 40?" in said
        assert "get that booked?" not in said
    asyncio.run(go())


def test_a_change_beside_a_yes_to_something_else_is_looked_up_on_the_next_turn():
    async def go():
        flow = studio(ask_time={"tools": ["ticket"]})
        flow["tools"][2] = tool("ticket", ["topic"], {}, ask_first=True, question="Shall I report {{topic}}?")
        s = script(flow)
        await at_the_time(s)
        await s.say("the heating is broken", '[call ticket {"topic": "heating"}] Sure.')
        await s.say("yes, and make it Monday", "[set ticket=yes; set day=Monday] Okay.", "[] Reported.")
        await s.say("thanks", "[] Sure.", "[] Sure.")
        assert ("ticket", {"topic": "heating"}) in s.calls and days(s, "quote") == ["Friday", "Monday"]
    asyncio.run(go())


def test_a_yes_beside_a_way_to_the_same_tools_step_is_not_lost():
    """That step still needs a detail, which is no reason to ask the model again: the yes was to its own call."""
    async def go():
        flow = studio(ask_day={"tools": ["ticket"], "edges": [eq("quote", ["day", "exists"]), when("report", "report it")]})
        flow["tools"][2] = tool("ticket", ["topic"], {}, ask_first=True, question="Shall I report {{topic}}?")
        flow["nodes"].append({"id": "report", "type": "function", "tool": "ticket", "args": {"topic": "{{topic}}"}, "else_edge": {"to": "ask_day"}})
        s = script(flow)
        await s.start("[] Which day?")
        await s.say("the heating is broken", '[call ticket {"topic": "heating"}] Sure.')
        await s.say("yes", "[set ticket=yes; go report] Okay.", "[] Reported.")
        assert s.calls == [("ticket", {"topic": "heating"})]
    asyncio.run(go())


def test_a_call_about_the_old_day_is_not_asked_about_again_with_the_old_price():
    """The model asks to book the day they have just moved from; then they move again, and nobody has priced that day."""
    async def go():
        flow = studio_by_call()
        for node in flow["nodes"]:
            if node["id"] == "ask_day":
                node.update(tools=["book"], edges=[when("quote", "they are sure of the day")])
        s = script(flow)
        await s.start("[] Which day?")
        await s.say("Friday", "[set day=Friday; go quote] Right.", "[] What time?")
        await s.say("Monday rather", "[set day=Monday] Sure.", "[] Monday, are you sure?")
        said = await s.say("book it", f"{CALL_BOOK} Sure.", "[] Sure.")
        assert "Shall I book Friday at 10 for 40?" in said, said
        said = await s.say("no, Tuesday", "[set day=Tuesday] Sure.", "[] Sure.")
        assert "for 40" not in said, said
    asyncio.run(go())


def test_the_same_call_again_is_a_yes_wherever_else_the_notes_go():
    async def go():
        s = script(studio_by_call())
        await at_the_question(s)
        await s.say("yes", f"[go bye; {CALL_BOOK[1:]} Okay.", "[] Done.")
        assert days(s, "book") == ["Friday"]
    asyncio.run(go())


def test_a_no_holds_for_a_call_that_would_ask_the_very_same_thing():
    """The note is not in the question, so the person would hear the question they have just said no to."""
    async def go():
        flow = studio(agree={"tools": ["ticket"]})
        flow["tools"][2] = tool("ticket", ["topic", "note"], {}, ask_first=True, question="Shall I report {{topic}}?")
        s = script(flow)
        await at_the_time(s)
        await s.say("10", "[set time=10] Good.")
        assert "Shall I report heating?" in await s.say("the heating", '[call ticket {"topic": "heating", "note": "cold"}] Sure.')
        said = await s.say("no", '[set ticket=no; call ticket {"topic": "heating", "note": "very cold"}] Okay.', "[] All right.")
        assert "Shall I report" not in said and s.calls == [("quote", {"day": "Friday"})]
    asyncio.run(go())


def test_the_day_they_said_yes_to_is_the_day_it_is_booked_for():
    """The model noted one day and called the booking with another: the person was asked about the call's."""
    async def go():
        flow = studio_by_call()
        for node in flow["nodes"]:
            if node["id"] == "ask_day":
                node.update(tools=["book"], edges=[when("quote", "they are sure of the day"), eq("booked", ["ref", "exists"])])
        s = script(flow)
        await s.start("[] Which day?")
        said = await s.say("Friday", '[set day=Friday; call book {"day": "Monday", "time": "10", "price": "40"}] Sure.')
        assert "Shall I book Monday" in said
        await s.say("yes", "[set book=yes] Okay.", "[] Done.")
        now = s.st.values()
        assert days(s, "book") == ["Monday"] and (now["day"], now["price"]) == ("Monday", "40")
    asyncio.run(go())


def test_a_no_to_the_other_open_question_is_not_lost():
    async def go():
        flow = studio_by_call()
        next(t for t in flow["tools"] if t["id"] == "ticket").update(ask_first=True)
        next(n for n in flow["nodes"] if n["id"] == "agree")["tools"].append("ticket")
        s = script(flow)
        await at_the_question(s)
        assert "Ticket" in await s.say("and report the heating", '[call ticket {"topic": "heating"}] Sure.')
        said = await s.say("leave the booking", "[set book=no] Okay.")
        assert "Shall I book" not in said and "Ticket" in said
    asyncio.run(go())


def test_a_person_who_cuts_in_on_a_lookup_is_heard_before_it_runs_again():
    async def go():
        s = script()
        await s.start("[] Which day?")
        await cut_off_in_the_lookup(s, "Friday", "[set day=Friday] Right.")
        await s.say("no, Monday", "[set day=Monday] Right.", "[] What time?")
        assert days(s, "quote") == ["Friday", "Monday"] and s.st.node == "ask_time"
    asyncio.run(go())


def test_a_second_try_after_a_refusal_is_asked_about_again():
    async def go():
        s = script(book={"error": "HTTP 409"})
        await at_the_question(s)
        await s.say("yes", "[set book=yes] Okay.")
        await s.say("try again", "[go agree] Sure.")
        assert "Shall I book Friday at 10 for 40?" in await s.say("yes, book it", "[go book] Right.")
        assert days(s, "book") == ["Friday"]
    asyncio.run(go())


def test_a_no_after_an_unanswered_booking_stops_the_retry():
    async def go():
        s = script(book={"error": "ReadTimeout", "unknown": True})
        await at_the_question(s)
        await s.say("yes", "[set book=yes] Okay.", "[] I have no answer on that yet.")
        await s.say("no, leave it", "[set book=no; go agree] Fine.")
        assert "Shall I book" in await s.say("hm, do it after all", "[go book] Right.")
        assert days(s, "book") == ["Friday"]
    asyncio.run(go())


def one_step(params: list[str], question: str) -> dict:
    """The model looks the price up and books, all in one step."""
    flow = studio(ask_day={"tools": ["quote", "book"], "collects": [], "edges": [when("quote", "they want the long way")]})
    flow["tools"][1] = tool("book", params, {"ref": "ref"}, ask_first=True, question=question)
    next(n for n in flow["nodes"] if n["id"] == "book")["args"] = {p: "{{" + p + "}}" for p in params}
    return flow


def test_a_yes_with_another_day_does_not_send_the_old_days_price():
    async def go():
        s = script(one_step(["price"], "Shall I charge {{price}}?"))
        await s.start("[] Which day?")
        await s.say("Friday", '[set day=Friday; call quote {"day": "Friday"}] One moment.', "[] It is 40.")
        assert "Shall I charge 40?" in await s.say("fine", '[call book {"price": "40"}] Right.')
        await s.say("yes, but make it Monday", "[set book=yes; set day=Monday] Sure.", "[] Sure.")
        assert ("book", {"price": "40"}) not in s.calls
    asyncio.run(go())


def test_a_change_to_the_models_own_call_is_asked_about_again():
    async def go():
        s = script(one_step(["day", "time"], "Shall I book {{day}} at {{time}}?"))
        await s.start("[] Which day?")
        await s.say("Friday at 10", "[set day=Friday; set time=10] Right.")
        assert "Shall I book Friday at 10?" in await s.say("book it", '[call book {"day": "Friday", "time": "10"}] Right.')
        assert "Shall I book Friday at 11?" in await s.say("make it 11", "[set time=11] Sure.") + await s.say("yes", "[set book=yes] Sure.")
    asyncio.run(go())


def test_a_call_without_what_the_tool_needs_is_not_sent():
    async def go():
        s = script(studio(ask_day={"tools": ["book"]}))
        await s.start("[] Which day?")
        await s.say("book me in", "[call book {}] Sure.")
        await s.say("yes", "[set book=yes] Okay.", "[] Done.")
        assert ("book", {}) not in s.calls
    asyncio.run(go())
