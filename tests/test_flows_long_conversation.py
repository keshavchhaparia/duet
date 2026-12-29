"""Long conversations: the model gets the latest messages, the state keeps what was settled."""

import copy

import pytest

from duet.flows.flow_config import load_flow
from duet.flows.graph import CallState
from duet.flows.graph_turn import CallRun
from duet.flows.history import EARLIER, history
from tests.flow_script import Script, when

FLOW = {
    "id": "front_desk", "name": "Front desk", "global_prompt": "You answer the phone for Corner Hotel.",
    "channels": ["voice", "chat"], "start_node_id": "talk",
    "variables": [{"id": "room", "description": "The room they are in"}],
    "nodes": [
        {"id": "talk", "type": "conversation", "collects": ["room"], "instruction": {"type": "prompt", "text": "Help them."},
         "edges": [when("bye", "They are done")]},
        {"id": "bye", "type": "end", "say": "Goodbye."}],
}


def _sent(kept: int, messages: list[dict]) -> list[dict]:
    return history(messages, CallRun(CallState(load_flow({**copy.deepcopy(FLOW), "messages_kept": kept}), channel="chat")))


def _turns(n: int) -> list[dict]:
    return [{"role": role, "content": f"{role} {i}"} for i in range(n) for role in ("user", "assistant")]


async def test_what_was_settled_long_ago_is_still_known():
    s = Script({**copy.deepcopy(FLOW), "messages_kept": 4}, {}, "chat")
    await s.start("[] Hello, which room are you in?")
    await s.say("Room 12", "[set room=12] Thanks. How can I help?")
    for i in range(6):
        await s.say(f"Question {i}", f"[] Answer {i}.")
    last = s.requests[-1]
    assert len(last) <= 4 and last[0]["role"] == "user" and last[0]["content"].startswith(EARLIER)
    assert "Room 12" not in str(last) and last[-1]["content"] == "Question 5"
    assert "12" in s.prompts[-1] and s.st.settled("room") == "12"
    assert len(s.conv.messages) == 15 and EARLIER not in str(s.conv.messages)     # the transcript stays whole


def test_a_conversation_within_the_limit_is_sent_whole():
    messages = _turns(3)
    assert _sent(6, messages) == _sent(60, messages) and EARLIER not in str(_sent(6, messages))
    cut = _sent(5, messages)
    assert [m["content"].split(") ")[-1].split("] ")[-1] for m in cut] == ["user 1", "assistant 1", "user 2", "assistant 2"]


def test_an_agent_that_only_reports_events_is_cut_too():
    """Nothing from the person to begin with: the latest messages are kept as they are."""
    cut = _sent(2, [{"role": "assistant", "content": f"note {i}"} for i in range(5)])
    assert len(cut) == 2 and EARLIER in cut[0]["content"] and "note 4" in cut[-1]["content"]


@pytest.mark.parametrize("bad", [1, 0, -3, "20", True, 2.5, None])
def test_messages_kept_must_be_a_whole_number_of_at_least_two(bad):
    with pytest.raises(Exception, match="messages_kept"):
        load_flow({**copy.deepcopy(FLOW), "messages_kept": bad})


def test_an_agent_saved_with_the_old_summary_settings_still_loads():
    """They were checked and never used. Whatever they say, they do nothing and stop nothing."""
    for old in ({"summarize_after_messages": 24, "summary_model": "gpt-4.1-mini"}, {"summary_model": ""}, None):
        flow = load_flow({**copy.deepcopy(FLOW), "memory": old})
        assert "memory" not in flow and flow["messages_kept"] == 60
