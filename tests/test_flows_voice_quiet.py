"""A caller who says nothing: asked whether they are still there, each time after a longer wait, then told goodbye and hung
up on (duet/flows/voice/brain.py). The waiting is Pipecat's own; the voice is a stand-in that is done speaking at once."""

import asyncio
import copy

import pytest
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndWorkerFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    UserIdleTimeoutUpdateFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair, LLMUserAggregatorParams
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.tests.utils import SleepFrame, run_test

from duet.flows import agents
from duet.flows.conversation import FlowConversation
from duet.flows.flow_config import DEFAULTS, load_flow, validate, with_defaults
from duet.flows.voice import brain as voice
from duet.flows.voice.brain import FlowBrain, FlowEvents, FlowQuietFrame, FlowStartFrame
from duet.history import PERSON, QUIET
from tests.test_asking import _price
from tests.test_flows_chat_bookings import FLOW
from tests.test_prompt_agent import ASKED, BOOK, SHOP, Model, Tools, call

RULES = DEFAULTS["flow"]["rules"]
HERE, BYE = RULES["check_in"], RULES["quiet_goodbye"]
WAIT = 0.1      # seconds, for the ten of a real call


class Voice(FrameProcessor):
    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
        if isinstance(frame, LLMFullResponseEndFrame):
            for spoke in (BotStartedSpeakingFrame, BotStoppedSpeakingFrame):
                await self.push_frame(spoke(), FrameDirection.UPSTREAM)


def _flow_brain(replies: list[str], silence: dict | None = None, on_event=None) -> tuple[FlowBrain, list[str]]:
    sent = []

    def model(system, messages, name):
        async def gen():
            yield replies.pop(0)
        return gen()

    async def tool(t, args):
        if t["id"] == "book_camera":
            sent.append(args["until"])
            return {"ref": "INV-1"}
        return await _price(args)
    events = FlowEvents(on_event)
    flow = load_flow({**copy.deepcopy(FLOW), "silence": {"check_in_after_s": WAIT, **(silence or {})}})
    return FlowBrain(FlowConversation(flow, "voice", stream=model, tool=tool, on_event=events), events), sent


async def _call(brain: FlowBrain, *script) -> list[str]:
    """What the agent said and did, in order. A str in the script is what the caller says, a number how long it waits."""
    context = LLMContext()
    aggregator = LLMContextAggregatorPair(context, user_params=LLMUserAggregatorParams(
        user_idle_timeout=brain.conv.agent["silence"]["check_in_after_s"])).user()

    async def queue(frames):
        for f in frames:
            await aggregator.queue_frame(f)
    brain.listen_for_silence(aggregator, queue)
    frames, said = [], []
    for step in script:
        if isinstance(step, str):
            said.append({"role": "user", "content": step})
            frames.append(LLMContextFrame(LLMContext(list(said))))
        else:
            frames.append(SleepFrame(step) if isinstance(step, (int, float)) else step)
    down, _ = await asyncio.wait_for(run_test(Pipeline([aggregator, brain, Voice()]), frames_to_send=frames), 10)
    return [f.text if isinstance(f, LLMTextFrame) else "(hangs up)" for f in down if isinstance(f, (LLMTextFrame, EndWorkerFrame))]


async def test_a_call_nobody_answers_is_ended_after_two_questions_and_a_goodbye(monkeypatch):
    monkeypatch.setattr(voice, "HANG_UP_AFTER_S", WAIT)
    told = []

    async def deliver(event):
        told.append(event)
    brain, _ = _flow_brain(["[] Which date?"], on_event=deliver)
    out = await _call(brain, FlowStartFrame(), WAIT * 12)
    assert out[-4:] == [HERE, HERE, BYE, "(hangs up)"] and out.count(HERE) == 2
    assert brain.ending() == (QUIET, "")
    waits = [e["seconds"] for e in told if e["type"] == "quiet"]
    assert waits == pytest.approx([WAIT, 2 * WAIT, 3 * WAIT])


async def test_an_agent_that_lets_the_caller_speak_first_does_not_wait_for_ever(monkeypatch):
    monkeypatch.setattr(voice, "HANG_UP_AFTER_S", WAIT)
    events = FlowEvents()
    shop = agents.load_agent({**SHOP, "silence": {"check_in_after_s": WAIT}})
    brain = FlowBrain(agents.conversation(shop, "voice", stream=Model(), tool=Tools(), on_event=events), events)
    assert await _call(brain, FlowStartFrame(), WAIT * 12) == [HERE, HERE, BYE, "(hangs up)"]


async def test_someone_who_answers_starts_the_count_again():
    brain, _ = _flow_brain(["[] Which date?", "[] Take your time.", "[] Okay."])
    out = await _call(brain, FlowStartFrame(), WAIT * 1.5, "one moment", WAIT * 1.5, "still looking", WAIT * 0.3)
    assert out.count(HERE) == 2 and BYE not in out and "(hangs up)" not in out
    assert brain.ending() == (PERSON, "")


async def test_zero_seconds_means_never():
    brain, _ = _flow_brain(["[] Which date?"], {"check_in_after_s": 0})
    assert HERE not in await _call(brain, FlowStartFrame(), 0.4)


async def _said(brain, *frames) -> list[str]:
    down, up = await asyncio.wait_for(run_test(brain, frames_to_send=list(frames)), 10)
    brain.waits = [f.timeout for f in up if isinstance(f, UserIdleTimeoutUpdateFrame)]
    return [f.text for f in down if isinstance(f, LLMTextFrame)]


def _says(*texts):
    return LLMContextFrame(LLMContext([{"role": "user", "content": t} for t in texts]))


async def test_yes_to_still_there_is_not_yes_to_the_booking():
    brain, sent = _flow_brain(["[] Which date?", "[set back_on=June 14] Sure.", "[set book_camera=yes] Great.",
                               "[set book_camera=yes] Great.", "[] Done."])
    out = await _said(brain, FlowStartFrame(), _says("June 14"), FlowQuietFrame(turn=2), _says("June 14", "yes"))
    assert HERE in out and sent == []
    assert "Shall I go ahead?" in brain.conv.messages[-1]["content"], "it is asked again"
    await _said(brain, _says("June 14", "yes", "yes"))
    assert sent == ["June 14"]


async def test_nor_for_a_prompt_agent():
    events, tools = FlowEvents(), Tools()
    yes = [call("book_repair", BOOK)]
    model = Model(yes, yes, yes, ["Booked."])
    brain = FlowBrain(agents.conversation(agents.load_agent(SHOP), "voice", stream=model, tool=tools, on_event=events), events)
    await _said(brain, _says("Book a new screen for Monday"))
    assert brain.conv.messages[-1]["content"].endswith(ASKED)
    assert HERE in await _said(brain, FlowQuietFrame(turn=brain._turns), _says("Book a new screen for Monday", "yes"))
    assert not [c for c in tools.calls if "book_repair" in str(c)]
    assert brain.conv.messages[-1]["content"].endswith(ASKED)


async def test_a_wait_that_ended_as_they_spoke_is_not_asked_about():
    brain, _ = _flow_brain(["[] Which date?", "[] Okay."])
    assert HERE not in await _said(brain, FlowStartFrame(), _says("hello"), FlowQuietFrame(turn=1))


async def test_someone_filling_in_the_page_is_left_alone():
    brain, _ = _flow_brain(["[] Which date?"])
    brain.conv.state.screen_open = True
    brain.conv.run.open_inputs = {"ask.date": {}}
    assert HERE not in await _said(brain, FlowStartFrame(), FlowQuietFrame(turn=1))
    assert brain.waits == [WAIT]


@pytest.mark.parametrize("silence,wrong", [({"check_in_after_s": -1}, "check_in_after_s"), ({"check_in_after_s": True}, "check_in_after_s"),
                                           ({"check_ins": 1.5}, "check_ins"), ({"check_ins": 0}, None), ("soon", "object")])
def test_the_setting_is_checked(silence, wrong):
    errors = [e for e in validate(with_defaults({**copy.deepcopy(FLOW), "silence": silence})) if "silence" in e]
    assert bool(errors) == bool(wrong) and all(wrong in e for e in errors)
