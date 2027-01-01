"""Sums in a reply: written out in its notes, and checked by code before a word is said."""

import asyncio
import json

import pytest

from duet.flows import sums
from duet.flows.conversation import FlowConversation
from duet.flows.flow_config import load_flow
from tests.test_flows_engine_gaps import _hotel, _run, mock_tool


@pytest.mark.parametrize("written, value", [
    ("(40+15*2+10*1)*2", 160), ("$40 + 15 x 2", 70), ("220*0.9", 198), ("65*90%", 58.5), ("1,200/4", 300), ("-5+8", 3),
    ("40+", None), ("4/0", None), ("2**9", None), ("__import__", None), ("9:30", None)])
def test_only_a_plain_sum_is_worked_out(written, value):
    assert sums.worked_out(written) == (pytest.approx(value) if value is not None else None)


@pytest.mark.parametrize("notes, right", [
    ("sum (40+15*2+10*1)*2=130", ["(40+15*2+10*1)*2=160"]), ("sum 40+15*2=70", []), ("sum 65*0.9=$58.50", []), ("sum 10/3=3.33", []),
    ("sum (40+60)*2=220; 220*0.9=198", ["(40+60)*2=200"]), ("sum 65*0.9=58", ["65*0.9=58.50"]),
    ("set day=2027-01-04; go book", []), ("set phone=555-0100", []), ("set rooms=2; stay", []), ("", [])])
def test_a_wrong_result_is_found_and_nothing_else(notes, right):
    assert sums.corrections(notes) == right


def _said(*replies):
    events = []
    _, said = _run(_hotel(), ["[] Which room?", *replies], ["How much for two nights?"], events, tool=mock_tool)
    return said[-1], [e["sums"] for e in events if e["type"] == "sum_corrected"]


def test_a_wrong_price_is_never_said():
    words, fixed = _said("[sum 110*2=230; stay] That is 230 dollars.", "[sum 110*2=220; stay] That is 220 dollars. Which room?")
    assert "220 dollars" in words and "230" not in words and "sum" not in words
    assert fixed == [["110*2=220"]]


def test_a_right_sum_costs_no_second_request():
    words, fixed = _said("[sum 110*2=220; stay] That is 220 dollars. Which room?")
    assert "220 dollars" in words and "sum" not in words and not fixed


@pytest.mark.parametrize("sentence, amounts", [
    ("That is $85 a visit.", ["$85"]), ("That is 85 dollars.", ["85"]), ("It is $105, or 94.50 weekly.", ["$105", "94.50"]),
    ("It costs $40.", []), ("See you on 14 March at 2:45 pm.", []), ("Your number is 0770 090 0123.", []), ("Reference SP-4831.", []),
    ("It is 2027-03-14.", []), ("Three rooms, 12 chairs.", []), ("A total of 1,250 dollars.", ["1,250"]), ("It is on 3 May 2029.", []), ("It is £1,750 a month.", [])])
def test_an_amount_that_stands_nowhere_is_found(sentence, amounts):
    assert sums.unfounded(sentence, "A visit is 40 dollars, 15 a room.", json.dumps({"rent": "£1,750"}), sums.RULE) == amounts


def test_a_made_up_price_is_never_said():
    words, _ = _said("[stay] For two nights that is $195. Which room?", "110*2")
    assert "that is $220. Which room?" in words and "195" not in words


def test_an_amount_nothing_gives_is_not_said():
    words, _ = _said("[stay] For two nights that is $195. Which room?", "NONE", "[stay] I don't know that price. Which room?")
    assert "I don't know that price." in words and "195" not in words


def test_what_was_said_before_a_made_up_price_is_not_said_again():
    """A reply that comes in piece by piece: its first sentence is out before the price is seen."""
    replies = [["[] Which room?"], ["[stay] Happy to help. ", "That is $195. Which room?"], ["NONE"], ["[stay] I can't tell you that. ", "Which room?"]]
    prompts = []

    def model(system, messages, name):
        prompts.append(system)

        async def gen(pieces=replies.pop(0)):
            for piece in pieces:
                yield piece
        return gen()

    async def talk():
        conv = FlowConversation(load_flow(_hotel()), "chat", stream=model)
        async for _ in conv.start():
            pass
        return "".join([piece async for piece in conv.send("How much for two nights?")])
    words = asyncio.run(talk())
    assert words.count("Happy to help.") == 1 and "I can't tell you that." in words and "195" not in words and "[" not in words
    assert 'You have said already: "Happy to help."' in prompts[-1]


def test_what_was_worked_out_holds_for_the_whole_turn():
    """The first words are thrown away when the call goes elsewhere, and the next ones must not guess again."""
    flow, prompts = _hotel(), []
    replies = ["[] Which room?", "[go nowhere_at_all] That is $195. ", "110*2", "[stay] So that is $195, in all $195.", "[] Okay."]

    def model(system, messages, name):
        prompts.append(system)

        async def gen(reply=replies.pop(0)):
            yield reply
        return gen()

    async def talk():
        conv = FlowConversation(load_flow(flow), "chat", stream=model)
        async for _ in conv.start():
            pass
        return "".join([piece async for piece in conv.send("How much for two nights?")])
    words = asyncio.run(talk())
    assert "195" not in words and "$220, in all $220" in words
    assert sum("Which sum" in p or "You write the sum" in p for p in prompts) == 1
