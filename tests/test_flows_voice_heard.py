"""What the caller really heard on a call: a go-ahead question cut off while it was being spoken was not asked, even
though the engine had finished writing it. The aggregator that reports what was played is Pipecat's own; the voice is
a stand-in that stops where the test says, the way the output transport drops what an interruption leaves unplayed."""

import asyncio

import pytest
from pipecat.frames.frames import (
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    TTSTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.tests.utils import SleepFrame, run_test

from duet.flows import agents
from duet.flows.conversation import FlowConversation
from duet.flows.flow_config import load_flow
from duet.flows.voice.brain import FlowBrain, FlowEvents, FlowStartFrame, FlowSubmitFrame
from tests.test_asking import _price
from tests.test_flows_chat_bookings import FLOW
from tests.test_prompt_agent import ASKED, BOOK, SHOP, Model, Tools, call

PRICED = "Until June 14 for 1400 rupees. Shall I go ahead?"


class Voice(FrameProcessor):
    """Plays each reply word by word, but the ones in ``stops`` (by number) only up to those words: the rest, and the
    reply's end, are still waiting to be played when the caller cuts in, so they never come out."""

    def __init__(self, stops: dict[int, str]):
        super().__init__()
        self.stops, self.reply, self.played = stops, 0, ""

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if direction != FrameDirection.DOWNSTREAM or not isinstance(frame, (LLMTextFrame, LLMFullResponseEndFrame)):
            return await self.push_frame(frame, direction)
        stop = self.stops.get(self.reply)
        if isinstance(frame, LLMFullResponseEndFrame):
            self.reply, self.played = self.reply + 1, ""
            return None if stop is not None else await self.push_frame(frame, direction)
        text = frame.text
        if stop is not None:
            text = stop[len(self.played):][:len(text)] if stop.startswith(self.played) else ""
        self.played += frame.text
        if text:
            out = TTSTextFrame(text, "word")
            out.includes_inter_frame_spaces = True
            await self.push_frame(out, direction)


async def _call(stops: dict[int, str], *frames, replies: list[str]) -> tuple[FlowConversation, list[dict]]:
    sent, asked = [], []

    def model(system, messages, name):
        asked.append(messages)

        async def gen():
            yield replies.pop(0)
        return gen()

    async def tool(t, args):
        if t["id"] == "book_camera":
            sent.append(args["until"])
            return {"ref": "INV-1"}
        return await _price(args)
    events = FlowEvents()
    conv = FlowConversation(load_flow(FLOW), "voice", stream=model, tool=tool, on_event=events)
    conv.sent, conv.asked_model = sent, asked
    await _play(conv, events, stops, *frames)
    return conv


async def _play(conv, events: FlowEvents, stops: dict[int, str], *frames) -> None:
    brain, context = FlowBrain(conv, events), LLMContext()
    aggregator = LLMContextAggregatorPair(context).assistant()
    brain.follow(aggregator)

    class Caller(FrameProcessor):
        """A str is what the caller says next: it joins the shared context, as the user aggregator has it."""
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if not isinstance(frame, LLMContextFrame):
                return await self.push_frame(frame, direction)
            context.add_message(frame.context.get_messages()[0])
            await self.push_frame(LLMContextFrame(context), direction)
    script = []
    for f in frames:
        script += [LLMContextFrame(LLMContext([{"role": "user", "content": f}])) if isinstance(f, str) else f, SleepFrame(0.1)]
    await asyncio.wait_for(run_test(Pipeline([Caller(), brain, Voice(stops), aggregator]), frames_to_send=script), 10)


OPENING = ["[] Which date?", "[set back_on=June 14] Sure."]


async def test_a_question_heard_to_the_end_is_answered_by_the_yes():
    conv = await _call({}, FlowStartFrame(), "June 14", InterruptionFrame(), "yes",
                       replies=[*OPENING, "[set book_camera=yes] Great.", "[] Done."])
    assert conv.sent == ["June 14"]


@pytest.mark.parametrize("heard", ["", "Sure. ", "Sure. Until June 14 for"])
async def test_a_question_cut_off_in_playback_was_not_asked(heard):
    conv = await _call({1: heard}, FlowStartFrame(), "June 14", InterruptionFrame(), "yes", "yes",
                       replies=[*OPENING, "[set book_camera=yes] Great.", "[set book_camera=yes] Great.", "[] Done."])
    # The first yes was to something else; it is asked again, heard, and the second yes counts.
    history = conv.asked_model[2]
    assert "Shall I go ahead" not in str(history) and (heard.strip() in str(history))
    assert conv.sent == ["June 14"] and sum(PRICED in m["content"] for m in conv.messages if m["role"] == "assistant") == 1
    assert len(conv.asked_model) >= 4


async def test_a_tap_on_the_page_while_the_question_plays_does_not_count_either():
    conv = await _call({1: "Sure. Until"}, FlowStartFrame(), "June 14", InterruptionFrame(), FlowSubmitFrame(values={"back_on": "June 14"}),
                       replies=[*OPENING, "[] Okay."])
    assert conv.sent == [] and conv.messages[-1]["content"].endswith(PRICED)


async def test_a_turn_that_begins_before_the_question_is_played_is_not_an_answer_to_it():
    """No interruption at all: a "yes" too short to cut the agent off, while it was still speaking."""
    conv = await _call({1: "Sure. Until June"}, FlowStartFrame(), "June 14", "yes", replies=[*OPENING, "[set book_camera=yes] Great.", "[] Okay."])
    assert conv.sent == [] and PRICED in conv.messages[-1]["content"]


async def test_a_real_call_is_built_that_way(monkeypatch):
    from types import SimpleNamespace

    from pipecat.processors.filters.identity_filter import IdentityFilter
    from pipecat.transports.base_transport import BaseTransport

    from duet.config import load_settings
    from duet.flows.voice import call
    from duet.sessions import SessionRegistry

    class Line(BaseTransport):
        def input(self):
            return IdentityFilter()

        def output(self):
            return IdentityFilter()
    for name in ("DEEPGRAM_API_KEY", "CARTESIA_API_KEY"):
        monkeypatch.setenv(name, "test")
    followed = []
    monkeypatch.setattr(FlowBrain, "follow", lambda self, aggregator: followed.append(aggregator))
    settings = load_settings()
    rt = SimpleNamespace(settings=settings, registry=SessionRegistry(settings, None), planner=None, retriever_for=None,
                         history=SimpleNamespace(start=lambda *a, **k: None, add=lambda *a: None))
    call.flow_voice_worker(Line(), load_flow(FLOW), rt, stream=lambda *a: None)
    assert [type(a).__name__ for a in followed] == ["LLMAssistantAggregator"]


@pytest.mark.parametrize("heard, sent", [(None, 1), (f"Sure. {ASKED}", 1), ("Sure. Shall I book a new", 0), ("Sure.", 0), ("", 0)])
async def test_a_prompt_agents_question_counts_only_if_it_was_played_to_its_end(heard, sent):
    model, tools, events = Model(["Sure. ", call("book_repair", BOOK)], [call("book_repair", BOOK)], ["Booked."]), Tools(), FlowEvents()
    conv = agents.conversation(agents.load_agent(SHOP), "voice", stream=model, tool=tools, on_event=events)
    await _play(conv, events, {} if heard is None else {0: heard}, "Book it", InterruptionFrame(), "yes")
    assert len(tools.calls) == sent
    assert conv.messages[-1]["content"] == ("Booked." if sent else ASKED)
    if not sent:
        said = [i["content"] for i in model.requests[1].input if i.get("role") == "assistant"]
        assert " ".join(said) == heard, "the model reads what they heard"
