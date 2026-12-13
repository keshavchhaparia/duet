"""The harness's simulated user (its prompt per mode, personas, what it is shown) and the single-prompt
adapter. No network: the user's model is a fake that records what it was sent."""

import pytest

from duet.flows.flow_config import ConfigError
from duet.flows.harness import run_tests, single_prompt_agent
from duet.flows.harness.persona import DEFAULT, TRAITS, persona_text
from duet.flows.harness.user import CHANNEL, SCREEN_KNOWN, SCRIPT_FIT, USE_RULE, SimulatedUser, UserView
from tests.test_flows_harness import FakeModel, config, fake_judge, make_agent, scripted

AGENT = {"name": "Demo Clinic", "global_prompt": "You book visits."}
TEST = {"id": "t", "caller": "When asked for your phone, first correct your surname.", "facts": {"name": "Sam Lee"}}


class Recorder:
    def __init__(self, reply: dict):
        self.reply, self.sent = reply, []

    async def __call__(self, model, messages, effort):
        self.sent.append({"model": model, "messages": messages, "effort": effort})
        return self.reply


def user(mode: str, test: dict = TEST, reply: dict | None = None) -> tuple[SimulatedUser, Recorder]:
    llm = Recorder(reply or {"action": "say", "text": "hi"})
    return SimulatedUser(AGENT, test, mode, llm=llm, model="user-model", effort="low"), llm


def test_the_channel_comes_before_the_script():
    """The POC's chat user read a voice script first and filled a form where the script waited for a
    read-back. The channel and how to read the script in it now come first and right after it."""
    for mode in ("voice", "chat", "screen"):
        system = user(mode)[0].system(sees_screen=mode == "chat")
        assert system.startswith(CHANNEL[mode].format(name="Demo Clinic"))
        assert system.index("Your script:") < system.index(SCRIPT_FIT)


def test_only_a_user_that_sees_a_screen_is_offered_components():
    u, _ = user("chat")
    with_screen, without = u.system(sees_screen=True), u.system(sees_screen=False)
    assert USE_RULE in with_screen and '"action": "use"' in with_screen
    assert USE_RULE not in without and '"action": "use"' not in without
    screen_user, _ = user("screen")
    assert SCREEN_KNOWN not in screen_user.system(False) and SCREEN_KNOWN in screen_user.system(True)
    with pytest.raises(ValueError):
        user("fax")


async def test_act_sends_the_screen_and_the_nudge_after_the_conversation():
    u, llm = user("chat", reply={"script_now": "give name", "action": "use", "values": {"visit": "cleaning"}})
    screen = [{"id": "kind", "type": "buttons", "title": "Visit", "options": ["cleaning", "checkup"],
               "fields": [{"id": "visit", "label": "kind of visit", "options": ["cleaning", "checkup"]}]}]
    action = await u.act(UserView([{"role": "agent", "text": "Which visit?"}, {"role": "user", "text": "um"}],
                                  screen, nudge="say goodbye"))
    assert action.kind == "use" and action.values == {"visit": "cleaning"} and action.script_now == "give name"
    msgs = llm.sent[0]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "system", "system"]
    assert "buttons 'Visit' for field visit: cleaning | checkup" in msgs[3]["content"]
    assert msgs[4]["content"] == "say goodbye"
    assert llm.sent[0]["model"] == "user-model" and llm.sent[0]["effort"] == "low"


def test_persona_defaults_to_an_ordinary_not_overly_polite_caller():
    text = persona_text(None)
    assert TRAITS["politeness"]["neutral"] in text and DEFAULT["politeness"] == "neutral"
    hurried = persona_text({"urgency": "high", "terseness": "terse"})
    assert TRAITS["urgency"]["high"] in hurried and TRAITS["terseness"]["terse"] in hurried
    assert TRAITS["politeness"]["neutral"] in hurried   # unset traits keep their default
    with pytest.raises(ValueError, match="trait 'mood'"):
        persona_text({"mood": "grumpy"})
    u, _ = user("voice", test={**TEST, "persona": {"politeness": "curt"}})
    assert TRAITS["politeness"]["curt"] in u.system(False)


# ---- single-prompt agents ---------------------------------------------------------------------

TOOL = {"id": "book", "description": "Books the visit", "url": "https://example.com/book",
        "parameters": {"visit": "kind of visit"}, "response_variables": {"booking_id": "id"}}


def spec(**over) -> dict:
    s = {"name": "Demo Clinic", "prompt": "You are the clinic's receptionist. Get the caller's name, then book.",
         "tools": [TOOL], "channels": ["voice", "chat"],
         "endings": [{"id": "booked", "type": "end", "when": "the visit is booked", "say": "You're booked."},
                     {"id": "desk", "type": "transfer", "when": "the caller wants a person", "say": "One moment.",
                      "destination": "+15550100"}],
         "tests": [{"id": "book", "caller": "Give your name.", "facts": {"name": "Ana"},
                    "expect": {"outcome": "booked", "values": {"name": "Ana", "booking_id": "B-1"}}}]}
    s.update(over)
    return s


def test_single_prompt_agent_is_one_node_with_the_whole_prompt():
    agent = single_prompt_agent(spec())
    assert agent["id"] == "demo_clinic" and agent["start_node_id"] == "main"
    main = agent["nodes"][0]
    assert main["instruction"] == {"type": "prompt", "text": spec()["prompt"]}
    assert [n["type"] for n in agent["nodes"]] == ["conversation", "end", "transfer"]
    assert [e["to"] for e in main["edges"]] == ["booked", "desk"]
    # Every variable the tests and tools name exists; the model collects all but the tool's own.
    assert [v["id"] for v in agent["variables"]] == ["name", "booking_id"]
    assert main["collects"] == ["name"] and main["tools"] == ["book"]
    assert agent["channels"] == ["voice", "chat"]


def test_single_prompt_agent_is_validated():
    with pytest.raises(ValueError, match="needs 'prompt'"):
        single_prompt_agent(spec(prompt=" "))
    # Without endings it gets one end node; a test that expects another ending is refused by load_flow.
    with pytest.raises(ConfigError, match="test book: expect.outcome"):
        single_prompt_agent(spec(endings=None))
    assert [n["id"] for n in single_prompt_agent(spec(endings=None, tests=[]))["nodes"]] == ["main", "end_call"]


async def test_a_single_prompt_agent_runs_through_the_same_harness(tmp_path):
    model = FakeModel([("Ana", "[set name=Ana; go booked] Thanks Ana, you're booked.")])
    summary = await run_tests(spec(tests=[{"id": "book", "caller": "Give your name.", "facts": {"name": "Ana"},
                                           "expect": {"outcome": "booked", "values": {"name": "Ana"}}}]),
                              ["voice", "chat"], config=config(tmp_path), llm=fake_judge, stream=model,
                              user=scripted({"action": "say", "text": "Ana"}), sha=lambda: None)
    assert [r["pass"] for r in summary.rows] == [True, True], summary.rows
    assert summary.meta["agent_id"] == "demo_clinic"


async def test_flow_and_single_prompt_share_tests(tmp_path):
    """The flow-vs-single-prompt comparison: the flow's own tests, run against a single prompt."""
    flow = make_agent()
    single = single_prompt_agent({"name": "Demo Clinic", "prompt": "Book visits.", "tests": flow["tests"],
                                  "channels": ["voice"], "variables": flow["variables"],
                                  "endings": [{"id": "booked", "when": "booked", "say": "Booked."},
                                              {"id": "desk", "type": "transfer", "when": "a person is wanted",
                                               "say": "One moment.", "destination": "+15550100"}]})
    assert {t["id"] for t in single["tests"]} == {"book", "person"}
