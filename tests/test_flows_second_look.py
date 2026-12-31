"""The second look at a caller's message (second_look.py): it points out what the reply's notes left out, and decides nothing.
The reply's model and the reader are scripted."""

import asyncio

import pytest

from duet.flows import second_look
from duet.flows.conversation import FlowConversation
from duet.flows.flow_config import load_flow
from duet.flows.graph import system_prompt
from duet.flows.mocks import mock_tool
from tests.test_flows_engine_gaps import _desk

LONG = "Bit of a morning here, anyway it is about my bill and the account is 12"


def talk(replies: list[str], found: list[str], caller: list[str], channel: str = "chat"):
    """The conversation, its events, what was said on each turn, and the prompts the reply's model was sent."""
    prompts, events = [], []

    def stream(system, messages, model):
        async def gen():
            if model == "reader":
                yield found.pop(0) if found else "{}"
            else:
                prompts.append(system)
                yield replies.pop(0) if replies else "[stay] Okay."
        return gen()

    async def play():
        conv = FlowConversation(load_flow(_desk()), channel, stream=stream, tool=mock_tool, on_event=events.append)
        conv.turn.second_look = "reader"
        said = ["".join([p async for p in conv.start()])]
        for text in caller:
            said.append("".join([p async for p in conv.send(text)]))
        return conv, said
    conv, said = asyncio.run(play())
    return conv, events, said, prompts


def test_a_detail_the_notes_left_out_is_pointed_out_before_it_is_asked_for():
    conv, events, said, prompts = talk(["[] Hi, what is it about?", "[set topic=bill; go ask_account] What is your account number?",
                                        "[set account=12; go look_up] One moment.", "[] It is 146 dollars."], ['{"account": "12"}'], [LONG])
    assert "account: 12" in prompts[2] and "account: 12" not in prompts[1]
    assert conv.state.node == "tell" and "account number" not in said[1] and "146" in said[1]


def test_what_it_found_is_never_set_without_the_model():
    conv, events, said, prompts = talk(["[] Hi, what is it about?", "[set topic=bill; go ask_account] What is your account number?",
                                        "[stay] What is your account number?", "[stay] I do need it."], ['{"account": "12"}'],
                                       ["It is about my bill, and 12 is not the account, I think", "No idea"])
    assert conv.state.vars["account"].value is None and "account number" in said[1]
    assert "account: 12" not in prompts[3]      # taken or left once


def test_a_detail_for_a_later_step_is_pointed_out_there():
    conv, _, said, prompts = talk(["[] Hi, what is it about?", "[set topic=bill; set account=12; go ask_account] One moment.", "[] It is 146 dollars.",
                                   "[set next=Payment plan; go plan] Over how many months?", "[set months=6; stay] Six months it is."],
                                  ['{"account": "12", "months": "6"}'], [LONG + ", and six months if I can split it", "Yes, a plan"])
    assert "months: 6" in prompts[-1] and conv.state.settled("months") == "6"


@pytest.mark.parametrize("text", ["no json at all", "{broken", '{"unknown": "x"}', '{"account": null}', '["account"]'])
def test_an_answer_that_cannot_be_read_changes_nothing(text):
    conv, _, said, prompts = talk(["[] Hi, what is it about?", "[set topic=bill; go ask_account] What is your account number?"], [text], [LONG])
    assert said[1] == "What is your account number?" and len(prompts) == 2


def test_it_reads_only_long_messages_and_a_slow_answer_is_not_waited_for(monkeypatch):
    async def slow():
        await asyncio.sleep(5)
        yield "{}"
    asked = []

    def stream(system, messages, model):
        asked.append(messages[-1]["content"])
        return slow()

    async def play():
        assert second_look.start(stream, "reader", {"a": {"description": "A"}}, "", "yes please") is None
        assert second_look.start(stream, "", {"a": {"description": "A"}}, "", LONG) is None
        monkeypatch.setattr(second_look, "WAIT_S", 0.01)
        return await second_look.finish(second_look.start(stream, "reader", {"a": {"description": "A"}}, "", LONG))
    assert asyncio.run(play()) is None and asked in ([], [LONG])


def test_in_a_chat_words_for_a_quick_step_are_not_said_in_front_of_its_result():
    turns = ["[] Hi, what is it about?", "[set topic=bill; set account=12; go ask_account] Your balance is on its way.", "[] It is 146 dollars."]
    assert talk(list(turns), [], [LONG])[2][1].startswith("It is 146 dollars.")
    assert talk(list(turns), [], [LONG], channel="voice")[2][1].startswith("Your balance is on its way.")


def test_this_turns_own_result_is_read_last():
    *_, prompts = talk(["[] Hi, what is it about?", "[set topic=bill; set account=12; go ask_account] One moment.", "[] It is 146 dollars."], [], [LONG])
    assert "What came back just now" in prompts[-1] and prompts[-1].rindex("146 dollars") > prompts[-1].index("# You are in the middle of a reply")
