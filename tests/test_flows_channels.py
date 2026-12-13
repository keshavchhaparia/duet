"""Flow agents across channels: the prompt carries only the channel's own wording, components show
where they can be used, a submit settles values without a model call, and saved state round-trips."""
import copy

import pytest

from duet.flows.conversation import FlowConversation
from duet.flows.flow_config import ConfigError, load_flow
from duet.flows.graph import CallState, component_options, fixed_line, system_prompt


def _agent(**over) -> dict:
    raw = {
        "id": "demo", "name": "Demo", "global_prompt": "You book appointments.",
        "channels": ["voice", "chat"], "screen": True, "start_node_id": "ask",
        "variables": [{"id": "visit", "description": "kind of visit", "type": "enum", "options": ["cleaning", "checkup"]},
                      {"id": "slots", "description": "open times", "type": "text"},
                      {"id": "time", "description": "chosen time", "type": "text", "confirm": True}],
        "nodes": [
            {"id": "ask", "type": "conversation", "collects": ["visit"],
             "instruction": {"type": "prompt", "text": "Ask what kind of visit."},
             "chat": {"instruction": {"type": "prompt", "text": "Ask in writing what kind of visit."}},
             "components": [{"id": "kind", "type": "buttons", "fills": ["visit"]}],
             "edges": [{"id": "e1", "to": "bye", "condition": {"type": "equation", "rules": [["visit", "exists"]]}}]},
            {"id": "bye", "type": "end", "say": "Thanks for calling.", "chat": {"say": "Thanks for getting in touch."}},
        ],
    }
    raw.update(over)
    return load_flow(raw)


def _state(channel: str, screen: bool = False) -> CallState:
    st = CallState(_agent(), channel=channel, screen_open=screen)
    st.settle("ask")
    return st


def test_each_channel_reads_only_its_own_instruction_and_style():
    chat, voice = system_prompt(_state("chat")), system_prompt(_state("voice"))
    assert "Ask in writing" in chat and "Ask what kind of visit." not in chat
    assert "Ask what kind of visit." in voice and "Ask in writing" not in voice
    assert "web chat" in chat and "spoken aloud" in voice


def test_components_show_in_chat_and_on_an_open_screen_but_not_on_a_plain_call():
    assert [c["id"] for c in _state("chat").components()] == ["kind"]
    assert [c["id"] for c in _state("voice", screen=True).components()] == ["kind"]
    assert _state("voice").components() == []
    assert "On the caller's screen" in system_prompt(_state("chat"))
    assert "On the caller's screen" not in system_prompt(_state("voice"))


def test_a_settled_variable_hides_its_input():
    st = _state("chat")
    st.submit({"visit": "Cleaning"})
    assert st.values()["visit"] == "cleaning"  # matched to the option's own spelling
    assert st.components() == []


def test_submit_ignores_unknown_variables_and_options_that_do_not_exist():
    st = _state("chat")
    assert sorted(st.submit({"visit": "whitening", "nope": "x"})) == ["nope", "visit"]
    assert st.values() == {}


def test_typed_values_need_no_read_back_but_spoken_ones_do():
    for channel, status in (("chat", "done"), ("voice", "heard")):
        st = _state(channel)
        st.apply_values([("set", "time", "2:15 pm")])
        assert st.vars["time"].status == status


def test_end_lines_follow_the_channel():
    node = _agent()["nodes"][1]
    assert fixed_line(node, "chat") == "Thanks for getting in touch."
    assert fixed_line(node, "voice") == "Thanks for calling."


def test_button_options_can_come_from_a_tool_value():
    st = _state("chat")
    st.store("slots", "9:30 am, 2:15 pm or 4:00 pm")
    c = {"type": "buttons", "fills": ["time"], "options": "{{slots}}"}
    assert component_options(st, c) == ["9:30 am", "2:15 pm", "4:00 pm"]


def test_bad_components_are_refused():
    with pytest.raises(ConfigError) as e:
        _agent(nodes=[{"id": "ask", "type": "conversation",
                       "components": [{"id": "x", "type": "buttons", "fills": ["missing"]},
                                      {"id": "y", "type": "carousel"}]}])
    assert "unknown variables" in str(e.value) and "type must be one of" in str(e.value)
    with pytest.raises(ConfigError):
        _agent(channels=["chat"], screen=True)  # a screen needs a call


def test_a_channel_the_agent_does_not_run_in_is_refused():
    with pytest.raises(ValueError):
        FlowConversation(_agent(channels=["voice"], screen=False), "chat")


@pytest.mark.asyncio
async def test_submit_moves_the_flow_and_snapshots_round_trip():
    said = iter(["[] What kind of visit?", "[] Booked."])

    def stream(system, messages, model):
        async def gen():
            yield next(said)
        return gen()

    events = []
    conv = FlowConversation(_agent(start_speaker="user"), "chat", stream=stream, on_event=events.append)
    async for _ in conv.start():
        pass
    assert conv.state.node == "ask"  # the person speaks first: the start node is entered at once
    async for _ in conv.send("hi"):
        pass
    assert any(e["type"] == "components" for e in events)
    saved = conv.snapshot()
    before = copy.deepcopy(saved)
    again = FlowConversation.restore(_agent(start_speaker="user"), saved, stream=stream)
    async for _ in again.submit({"visit": "checkup"}):
        pass
    assert again.ended and again.ended["id"] == "bye"
    assert saved == before  # restoring does not change the snapshot it was given


def test_moving_on_after_a_read_back_confirms_it():
    agent = _agent()
    agent["nodes"][0]["collects"] = ["time"]
    agent["nodes"][0]["edges"] = [{"id": "e1", "to": "bye", "condition": {"type": "equation", "rules": [["time", "exists"]]}}]
    st = CallState(agent, channel="voice")
    st.settle("ask")
    st.transition([("set", "time", "9:30 am")])
    assert st.vars["time"].status == "heard"
    st.note_said_back("So that's 9:30 am. Shall I book it?")
    st.transition([("go", "bye")])  # the caller said yes; the model moved on without writing "confirm"
    assert st.vars["time"].status == "done" and st.ended


def test_the_read_back_rule_comes_before_moving_on():
    """A value that needs a read-back holds the call, so the prompt must not have the model announce the next
    step first: that reply had to be thrown away and made again (a second model call, about 1 s)."""
    prompt = system_prompt(_state("voice"))
    assert prompt.index("needs a read-back was just given") < prompt.index("the system runs something")
    assert "write no go on that turn" in prompt


class _ResponsesClient:
    """The OpenAI client's Responses API, as far as openai_stream uses it. Like the real one, it refuses a
    request with no input (400 "One of input or previous_response_id ... must be provided")."""
    def __init__(self, reply: str):
        self.reply, self.requests = reply, []
        self.responses = self

    async def create(self, **kwargs):
        self.requests.append(kwargs)
        if not kwargs.get("input"):
            raise ValueError("One of input or previous_response_id or prompt or conversation must be provided")
        reply = self.reply

        class Events:
            def __aiter__(self):
                async def gen():
                    yield type("Ev", (), {"type": "response.output_text.delta", "delta": reply})()
                return gen()

            async def close(self):
                pass
        return Events()


async def test_an_agent_that_speaks_first_from_a_prompt_opens_without_an_empty_request():
    from duet.flows.graph_turn import openai_stream
    client = _ResponsesClient("[] Hi! What kind of visit would you like?")
    conv = FlowConversation(_agent(), "voice", stream=openai_stream(client))
    said = "".join([piece async for piece in conv.start()])
    assert "What kind of visit" in said
    opening = client.requests[0]["input"]
    assert opening and opening[0]["role"] == "developer"           # the stand-in, not a caller turn
    assert all(m["role"] != "developer" for m in conv.messages)  # and it stays out of the history


def test_every_reply_keeps_the_agents_grounding_rule_and_an_agent_can_change_it():
    """Inventing facts was the most common failure the suite's judges found (2026-12-13), so what the agent may
    state is a rule of its own, in the ground rules of both reply prompts, that an agent can tighten."""
    from duet.flows.flow_config import DEFAULTS
    default = DEFAULTS["flow"]["rules"]["grounding"]
    assert "how-to steps" in default and "a callback" in default and "where something is on a screen" in default
    st = _state("voice")
    assert f"- {default}" in system_prompt(st) and f"- {default}" in system_prompt(st, recorded=True)
    own = CallState(_agent(rules={"grounding": "Quote prices only from the price list."}), channel="voice")
    own.settle("ask")
    assert "- Quote prices only from the price list." in system_prompt(own) and default not in system_prompt(own)
    # The screen rule's own example once handed the model a claim ("I've put the times on your screen").
    assert "times on your screen" not in DEFAULTS["flow"]["rules"]["components_screen"]
