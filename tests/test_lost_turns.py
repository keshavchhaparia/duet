"""A turn no model answered, outside the web chat: a component on a call's page opens again, and the harness and the
Talk drawer keep the conversation, with the turn marked as lost. The model is a script; no network."""

import pytest

from duet.flows import a2ui
from duet.flows.components import Screen
from duet.flows.harness import run_tests
from duet.flows.model import LOST_LINE, ModelFailed
from duet.flows.store import load_agent, load_version
from duet.flows.voice.brain import FlowStartFrame, FlowSubmitFrame
from tests.test_flows_harness import config, fake_judge, make_agent, scripted
from tests.test_flows_suite import AGENT, agents, make_suite  # noqa: F401 (a fixture)
from tests.test_flows_voice import (BOOK, NAME, CONFIRM, TO_VISIT, VISIT, FakeSocket, ScriptedModel, brain_for, caller, run,
                                    session_for, spoken)
from duet.flows.voice import call as flow_call

VISIT_BUTTONS = {"id": "visit", "type": "buttons", "node": "ask_visit", "seq": 0, "options": ["cleaning"], "title": "", "text": "",
                 "url": "", "fields": [{"id": "visit", "label": "Visit", "type": "enum", "options": ["cleaning"]}]}


class Failing:
    """A model that is down for the requests numbered in ``down``, and otherwise ``model``."""

    def __init__(self, model, *down):
        self.model, self.down, self.n = model, down, 0

    def __call__(self, *request):
        self.n += 1
        if self.n not in self.down:
            return self.model(*request)

        async def gen():
            raise ModelFailed("no reply", spoken=False)
            yield
        return gen()


def test_a_screen_after_an_undone_turn():
    screen = Screen()
    screen.follow({"type": "components", "items": [VISIT_BUTTONS]})
    screen.answer(screen.items[0], {"visit": "cleaning"})
    later = {**VISIT_BUTTONS, "id": "later"}
    screen.follow({"type": "components", "items": [later]})
    changed = screen.follow({"type": "rewound", "open": [{"node": "ask_visit", "id": "visit", "seq": 0}]})
    assert [c["id"] for c in screen.open()] == ["visit"] and "chosen" not in screen.items[0]
    assert [(c["id"], c.get("closed", False)) for c in changed] == [("visit", False), ("later", True)]
    screen.follow({"type": "components", "items": [later]})
    assert [c["id"] for c in screen.open()] == ["visit", "later"], "shown again, it can be used"


async def test_a_tap_whose_reply_was_lost_can_be_tapped_again():
    model = Failing(ScriptedModel(BOOK, NAME, CONFIRM, VISIT, "[]Noted."), 5)
    brain, _ = brain_for(model)
    session = session_for(brain)
    brain.events.deliver = flow_call.deliver_to(session)
    page = FakeSocket()
    await session.hub.attach(page)
    session.record = lambda *a: None
    await session.page_attached()
    await run(brain, FlowStartFrame(), caller(*TO_VISIT[:1]), caller(*TO_VISIT[:2]), caller(*TO_VISIT))
    tap = {"name": "submit", "surfaceId": "ask_visit.visit", "context": {session.flow.screen.open()[0]["fields"][0]["id"]: session.flow.screen.open()[0]["options"][0]}}
    open_visit = session.flow.screen.open()[0]
    surface = a2ui.activity(dict(open_visit))
    _, values, why = session.flow.accept(tap)
    assert values and not why
    page.sent.clear()
    down, _ = await run(brain, FlowSubmitFrame(values=values))
    assert LOST_LINE in "".join(spoken(down))
    drawn = [i for e in page.sent if e["type"] == "surfaces" for i in e["items"] if i["message_id"] == surface["message_id"]]
    assert drawn[-1] == surface, "drawn as it was before the tap"
    assert session.flow.accept(tap)[1] == values


async def test_the_harness_plays_on_after_a_lost_turn(tmp_path):
    from tests.test_flows_harness import FakeModel
    from tests.test_flows_suite import BOOKING
    user = scripted({"action": "say", "text": "Ana"}, {"action": "say", "text": "Ana"}, {"action": "say", "text": "a cleaning"})
    summary = await run_tests(make_agent(), ["chat"], tests=["book"], config=config(tmp_path), llm=fake_judge,
                              stream=Failing(FakeModel(BOOKING), 1), user=user, sha=lambda: None)
    row = summary.rows[0]
    assert "error" not in row and row["lost_turns"] == 1 and row["outcome"] == "booked"
    assert {"role": "agent", "text": LOST_LINE, "lost": True} in row["transcript"]


async def test_talk_shows_a_lost_turn_and_goes_on(agents):  # noqa: F811
    suite = make_suite(agents)
    suite.stream = Failing(suite.stream, 1)
    played = await suite.play_start(AGENT, "chat")
    played = await suite.play_say(played["id"], "I'm Ana")
    assert played["transcript"][-1] == {"role": "agent", "text": LOST_LINE, "lost": True} and "name" not in played["values"]
    played = await suite.play_say(played["id"], "I'm Ana")
    assert played["values"]["name"] == "Ana"


async def test_the_line_said_is_the_agents_own():
    from duet.flows import agents as doors
    from duet.flows.harness.loop import or_lost
    for doc in ({**make_agent(), "rules": {"lost_turn": "Pardon?"}},
                {"kind": "prompt", "id": "p", "name": "P", "prompt": "Hi.", "rules": {"lost_turn": "Pardon?"}}):
        agent = doors.load_agent(doc)
        conv = doors.conversation(agent, agent["channels"][0], stream=Failing(None, 1, 2, 3))
        async for _ in conv.start():
            pass
        assert "".join([p async for p in or_lost(conv, conv.send("Hi"), lambda e: None)]) == "Pardon?"


def test_a_prompt_agent_loads_by_version(flow_agents_in_memory):
    doc = {"kind": "prompt", "id": "helper", "name": "Helper", "prompt": "One."}
    flow_agents_in_memory.save("helper", doc, "")
    _, first = load_version("helper")
    flow_agents_in_memory.save("helper", {**doc, "prompt": "Two."}, "")
    assert load_version("helper", first)[0]["prompt"] == "One."
    assert load_version("helper")[0] == load_agent("helper")
    with pytest.raises(LookupError):
        load_version("helper", 10_000)
