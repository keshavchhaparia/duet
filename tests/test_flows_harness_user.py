"""The harness's simulated user (its prompt per mode, personas, what it is shown), and a flow's tests run against a
prompt agent. No network: the user's model is a fake that records what it was sent."""

import pytest

from duet.flows.harness import load_agent, run_tests
from duet.flows.harness.persona import DEFAULT, TRAITS, persona_text
from duet.flows.harness.user import CHANNEL, SCREEN_KNOWN, SCRIPT_FIT, USE_RULE, SimulatedUser, UserView
from tests.test_flows_harness import config, fake_judge, make_agent, scripted
from tests.test_prompt_agent import Model, call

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


# ---- flow against prompt ------------------------------------------------------------------------

async def test_a_flow_and_a_prompt_agent_can_be_judged_by_the_same_tests(tmp_path):
    """The comparison that decides which kind a job needs: the flow's own tests, run against one prompt."""
    flow = make_agent()
    single = {"kind": "prompt", "id": "clinic", "name": "Demo Clinic", "prompt": "Book visits.", "tests": flow["tests"],
              "channels": ["voice"], "details": flow["variables"],
              "endings": [{"id": "booked", "when": "booked", "say": "Booked."},
                          {"id": "desk", "type": "transfer", "when": "a person is wanted", "say": "One moment.",
                           "destination": "+15550100"}]}
    assert {t["id"] for t in load_agent(single)["tests"]} == {"book", "person"}
    summary = await run_tests(single, ["voice"], tests=["person"], config=config(tmp_path), llm=fake_judge,
                              stream=Model([call("desk")]), user=scripted({"action": "say", "text": "A person"}),
                              sha=lambda: None)
    assert summary.rows[0]["outcome"] == "desk", summary.rows
