"""The phrase in the built-in question (duet/flows/phrasing.py): what is accepted, and that values come from code only."""

import asyncio
import copy
from types import SimpleNamespace as NS

import pytest

from duet.flows import agents, phrasing
from duet.flows.asking import Questions
from duet.flows.flow_config import load_flow
from tests.test_asking import RENT
from tests.test_prompt_agent import Model, Tools, call, say

CAFE = {"kind": "prompt", "id": "cafe", "name": "Cafe", "prompt": "You answer for a cafe.", "channels": ["voice", "chat"],
        "tools": [{"id": "book_table", "description": "Book a table.", "url": "https://cafe.example/book", "ask_first": True,
                   "parameters": {"name": "name", "day": "day", "people": "how many", "note": "a wish (optional)"}},
                  {"id": "cancel_table", "description": "Cancel a booking.", "url": "https://cafe.example/cancel", "ask_first": True,
                   "parameters": {"name": "name", "day": "day"}}]}
AGENT = agents.load_agent(CAFE)
BOOK, CANCEL = AGENT["tools"]
FOR_3 = {"name": "Lena", "day": "Thursday", "people": 3}
BOOK_PHRASE = "book a table for {{people}} for {{day}}, under {{name}}"
ASKED = "Shall I book a table for 3 for Thursday, under Lena?"


@pytest.fixture(autouse=True)
def nothing_written(monkeypatch):
    monkeypatch.setattr(phrasing, "_written", {})
    monkeypatch.setattr(phrasing, "_writing", {})


@pytest.fixture
def writer(monkeypatch):
    """Answers each request with the next of ``w.says`` (the last one again after that). Keeps the requests."""
    w = NS(says=[BOOK_PHRASE], asked=[])

    async def create(**kw):
        w.asked.append(kw["input"])
        await asyncio.sleep(0)
        said = w.says.pop(0) if len(w.says) > 1 else w.says[0]
        if isinstance(said, Exception):
            raise said
        return NS(output_text=said)

    monkeypatch.setattr(phrasing, "reply_client", lambda: NS(responses=NS(create=create)))
    return w


def known(tool, names, phrase):
    phrasing._written[phrasing._key(tool, names)] = phrase


async def test_a_phrase_is_written_once_also_when_asked_for_twice_at_once(writer):
    got = await asyncio.gather(*(phrasing.write(AGENT, BOOK, FOR_3) for _ in range(3)))
    assert got == [BOOK_PHRASE] * 3 and len(writer.asked) == 1
    assert await phrasing.write(AGENT, BOOK, FOR_3) == BOOK_PHRASE and len(writer.asked) == 1
    assert "Lena" not in str(writer.asked), "it is written without the person's details"


@pytest.mark.parametrize("bad", ["book a table for {{people}}", BOOK_PHRASE + " and {{name}}", BOOK_PHRASE + " {{price}}", "",
                                 "book\n" + BOOK_PHRASE, BOOK_PHRASE + "x" * 400, RuntimeError("down")])
async def test_a_phrase_without_every_detail_exactly_once_is_not_used(writer, bad):
    writer.says = [bad]
    assert await phrasing.write(AGENT, BOOK, FOR_3) is None


async def test_quotes_and_a_question_mark_are_taken_off(writer):
    writer.says = [f'"{BOOK_PHRASE}?"']
    assert await phrasing.write(AGENT, BOOK, FOR_3) == BOOK_PHRASE


async def test_a_tool_that_was_changed_gets_another_phrase(writer):
    await phrasing.write(AGENT, BOOK, FOR_3)
    assert phrasing.phrase({**BOOK, "description": "Book a room."}, FOR_3) is None


async def test_starting_a_conversation_has_the_phrases_written_with_and_without_what_may_be_left_out(writer):
    agent = copy.deepcopy(AGENT)
    agent["tools"][1]["question"] = "Shall I cancel it?"
    phrasing.prepare(agent)
    phrasing.prepare(agent)
    await asyncio.sleep(0.01)
    wrote = [a[0]["content"] for a in writer.asked]
    assert sorted("{{note}}" in w for w in wrote[:2]) == [False, True] and all("Action: book_table" in w for w in wrote)


def test_with_no_server_running_nothing_is_prepared():
    phrasing.prepare(AGENT)


# ---- in the question ---------------------------------------------------------------------------------------------

def talk(*script, **kw):
    tools = Tools(book_table={"ok": True}, cancel_table={"ok": True})
    return agents.conversation(AGENT, "chat", stream=Model(*script), tool=tools, **kw), tools


async def test_the_question_has_the_phrase_and_the_values_that_are_sent():
    known(BOOK, FOR_3, BOOK_PHRASE)
    conv, tools = talk([call("book_table", FOR_3)], [call("book_table", FOR_3)], ["Booked."])
    assert await say(conv, "Book it") == ASKED
    assert await say(conv, "Yes") == "Booked." and tools.calls == [("book_table", FOR_3)]


async def test_a_change_is_one_sentence():
    known(BOOK, FOR_3, BOOK_PHRASE)
    known(CANCEL, ["name", "day"], "cancel {{name}}'s table on {{day}}")
    conv, _ = talk([call("book_table", FOR_3), call("cancel_table", {"name": "Lena", "day": "Monday", "removes_old": True})])
    assert await say(conv, "Move it") == "Shall I book a table for 3 for Thursday, under Lena, and cancel Lena's table on Monday?"


async def test_a_phrase_written_after_the_question_was_asked_does_not_change_it():
    conv, tools = talk([call("book_table", FOR_3)], [call("book_table", FOR_3)], ["Booked."])
    asked = await say(conv, "Book it")
    assert asked == "Book table: name Lena, day Thursday, people 3. Shall I go ahead?"
    known(BOOK, FOR_3, BOOK_PHRASE)
    conv.interrupted(asked)     # all of it was heard
    assert await say(conv, "Yes") == "Booked." and len(tools.calls) == 1


async def test_the_question_in_their_language_is_made_from_the_phrase():
    known(BOOK, FOR_3, BOOK_PHRASE)
    conv, _ = talk([call("book_table", {**FOR_3, "their_language": "Aragonese"})], ["¿Reservo para {{people}} el {{day}}, a nombre de {{name}}?"])
    assert await say(conv, "Hola") == "¿Reservo para 3 el Thursday, a nombre de Lena?"
    assert conv.turn.stream.requests[1].input[0]["content"].endswith(f"Shall I {BOOK_PHRASE}?")


def test_an_agent_with_a_rule_of_its_own_keeps_it():
    known(BOOK, FOR_3, BOOK_PHRASE)
    own = agents.load_agent({**CAFE, "rules": {"ask_first": "{request}. OK?"}})
    q = Questions(own)
    q.wait("book_table", FOR_3)
    assert q.text("book_table") == "Book table: name Lena, day Thursday, people 3. OK?"


def test_an_argument_the_tool_does_not_list_is_never_left_out_of_the_question():
    known(BOOK, FOR_3, BOOK_PHRASE)
    q = Questions(AGENT)
    q.wait("book_table", {**FOR_3, "price": 40})
    assert "price 40" in q.text("book_table")


def test_a_flow_asks_with_the_phrase_too():
    flow = load_flow(copy.deepcopy(RENT))
    tool = next(t for t in flow["tools"] if t["id"] == "book_camera")
    known(tool, ["until"], "book the camera until {{until}}")
    q = Questions(flow)
    q.wait("book_camera", {"until": "June 13"}, step="book", talk="ask", hop=None, sent_for={})
    assert q.text("book_camera") == "Shall I book the camera until June 13?"


async def test_a_real_conversation_waits_for_a_phrase_that_is_not_there_yet(writer):
    conv, _ = talk([call("book_table", FOR_3)])
    conv.turn.write_phrase = phrasing.write
    assert await say(conv, "Book it") == ASKED and len(writer.asked) == 1


async def test_a_phrase_that_lost_a_blank_is_asked_for_once_more(writer):
    """Seen live, every time: "book a table for how many people"."""
    writer.says = ["book a table for how many people", BOOK_PHRASE]
    assert await phrasing.write(AGENT, BOOK, FOR_3) == BOOK_PHRASE and len(writer.asked) == 2


async def test_one_question_is_never_asked_in_two_ways():
    known(CANCEL, ["name", "day"], "cancel {{name}}'s table on {{day}}")
    conv, _ = talk([call("book_table", FOR_3), call("cancel_table", {"name": "Lena", "day": "Monday", "removes_old": True})])
    assert await say(conv, "Move it") == ("Book table: name Lena, day Thursday, people 3. Cancel table: name Lena, day Monday. "
                                          "Shall I go ahead?")


async def test_a_tool_no_phrase_can_be_written_for_keeps_nobody_waiting_again(writer):
    writer.says = ["book a table"]
    for _ in range(3):
        assert await phrasing.write(AGENT, BOOK, FOR_3) is None
    assert len(writer.asked) == phrasing.TRIES


async def test_after_an_outage_a_phrase_is_asked_for_again(writer):
    writer.says = [RuntimeError("down"), BOOK_PHRASE]
    assert await phrasing.write(AGENT, BOOK, FOR_3) is None
    assert await phrasing.write(AGENT, BOOK, FOR_3) == BOOK_PHRASE
