"""A flow agent's brain in a Pipecat pipeline: it stands where the LLM service stands.

    STT -> user aggregator -> FlowBrain -> ShowSplitter -> TTS -> output -> assistant aggregator

There is no LLM service in a flow call. The flow engine (``FlowConversation``) makes its own model
requests, because a turn may need more than one (a tool result, or a redo when the call lands somewhere
the model did not expect) and code must read a reply's notes before any word of it is spoken. FlowBrain
pushes only the words to speak, between LLMFullResponseStart and End frames, so TTS, the assistant
aggregator and the latency log see what they would see from an LLM service.

In Pipecat 1.14 an InterruptionFrame cancels the task that runs ``process_frame``, so a turn runs inline there, as an LLM
service's completion does, and Pipecat cancels it when the caller cuts in. What the engine needs to stay
consistent after that (the words already said, a function node not yet run) is settled as it is cancelled.

The engine writes a reply faster than it is spoken, so most interruptions come after the turn is made. What the
caller had heard by then is what Pipecat's assistant aggregator reports: it gets each word, and the reply's end, as they
are played (``follow``). A reply that was not played to its end is cut to what was, before the caller's next turn, so a
question they did not hear out was not asked.

A turn that fails (no model answered, see model.py) is never silence: the flow goes back to where it was before
the turn and the caller is asked to say it again.

Nor is a caller who says nothing (the agent's ``silence`` setting): they are asked whether they are still there, each time
after a longer wait, and in the end told goodbye. The call ends once they have not answered that either.
"""

from __future__ import annotations

import asyncio
import copy
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass, field

from loguru import logger

from pipecat.frames.frames import (
    DataFrame,
    EndWorkerFrame,
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    UserIdleTimeoutUpdateFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from duet import logs
from duet.flows.conversation import FlowConversation
from duet.flows.history import photo_urls, text_of
from duet.flows.model import ModelFailed, lost_line
from duet.flows.tools import log_details
from duet.history import AGENT, PERSON, QUIET
from duet.processors import spoken_part

NOTE_PREFIX = "[Note:"  # a system note in the Pipecat context (duet.sessions.note), never the caller's words
HANG_UP_AFTER_S = 2     # after the goodbye to a caller who went quiet: long enough to say "wait, I'm here"


@dataclass
class FlowStartFrame(DataFrame):
    """Start the flow: the agent's opening when it speaks first; otherwise the call enters its start node."""


@dataclass
class FlowSubmitFrame(DataFrame):
    """Values the caller picked or filled in on the page: settled by the flow, then the agent answers."""
    values: dict = field(default_factory=dict)


@dataclass
class FlowAppEventFrame(DataFrame):
    """Something the website the agent is embedded in reported ("project_created"): settled, then answered.
    ``event``, not ``name``: every Pipecat frame already has a name."""
    event: str = ""
    values: dict = field(default_factory=dict)


@dataclass
class FlowQuietFrame(DataFrame):
    """The caller has said nothing since the agent stopped speaking, in the turn numbered ``turn``."""
    turn: int = 0


class FlowEvents:
    """The engine reports events synchronously, from inside a turn (``on_event``). They wait here, in order,
    and are delivered between the words, so a component reaches the page with the sentence about it."""

    def __init__(self, deliver: Callable[[dict], Awaitable[None]] | None = None):
        self._pending: list[dict] = []
        self.deliver = deliver

    def __call__(self, event: dict) -> None:
        self._pending.append(event)

    async def flush(self) -> None:
        while self._pending:
            event = self._pending.pop(0)
            if self.deliver is None:
                continue
            try:
                await self.deliver(event)
            except Exception as e:  # a closed page or a failing log must never break the call
                logger.warning(f"[FLOW] delivering {event.get('type')} failed: {logs.error_text(e, log_details())}")


Handoff = Callable[[dict], Awaitable[None]]


class FlowBrain(FrameProcessor):
    """Caller turns, page submits and the call's start in; the flow's words out, one turn at a time.

    ``end_on_handoff``: when the flow reaches an end or transfer node, the call ends once its last line has
    been spoken. A web call cannot be transferred; ``on_handoff`` gets the handoff record ({id, action,
    values}) first, which is where a phone line would transfer.
    """

    def __init__(self, conversation: FlowConversation, events: FlowEvents, *, end_on_handoff: bool = True,
                 on_handoff: Handoff | None = None, **kwargs):
        # Named so Duet's latency log (processors._stage) files this brain's time to first text under "llm".
        kwargs.setdefault("name", "FlowLLM")
        super().__init__(**kwargs)
        self.conv, self.events = conversation, events
        self.end_on_handoff, self.on_handoff = end_on_handoff, on_handoff
        self._started = False
        self._speaking = False  # a turn's words are being made; cut off now, the engine must be told
        self._handed_off = False
        self._seen = 0          # context messages already answered
        self._following = False      # an aggregator says what was played
        self._replied = False        # the last turn has words the caller may not have heard to the end
        self._played: tuple[str, bool] | None = None   # what was played of them, and whether that was all
        self._turns = 0
        self._quiet = 0              # times in a row the caller was waited for in vain
        self._gave_up = False        # the call was ended because nobody answered
        self._wait_for_caller: Callable[[], Awaitable[None]] | None = None

    def can_generate_metrics(self) -> bool:
        return True

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)  # an InterruptionFrame cancels a running turn here
        if isinstance(frame, InterruptionFrame):
            await self.events.flush()  # the engine's "interrupted" event, and anything before it
        if direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
        elif isinstance(frame, FlowStartFrame):
            await self._start()
        elif isinstance(frame, LLMContextFrame):
            # This processor is the LLM: the context frame goes no further.
            words, photos = self._new_caller_turn(frame.context.get_messages())
            if words and not self.conv.ended:
                await self._start()
                await self._turn(self.conv.send(words, photos))
        elif isinstance(frame, FlowSubmitFrame):
            if not self.conv.ended:
                await self._start()
                await self._turn(self.conv.submit(frame.values))
        elif isinstance(frame, FlowAppEventFrame):
            if not self.conv.ended:
                await self._start()
                if not await self._turn(self.conv.event(frame.event, frame.values), ask_again=False):
                    # The website reports it once and the caller cannot repeat it: settle it without a reply.
                    async for _ in self.conv.event(frame.event, frame.values, reply=False):
                        pass
                    await self.events.flush()
        elif isinstance(frame, FlowQuietFrame):
            if frame.turn == self._turns and not self.conv.ended:
                await self._went_quiet()
        else:
            await self.push_frame(frame, direction)

    def ending(self) -> tuple[str, str]:
        """How the call ended, now that it has, and at which step (duet/history.py)."""
        if self.conv.ended:
            return AGENT, self.conv.ended["id"]
        return QUIET if self._gave_up else PERSON, ""

    # ---- a caller who says nothing --------------------------------------------------------------

    def listen_for_silence(self, user_aggregator, queue: Callable[[list[Frame]], Awaitable[None]]) -> None:
        """Take from the call's user aggregator that the caller has said nothing for a while. ``queue``: puts frames in
        at the start of the pipeline, so what is done about it waits its turn like everything else."""
        # It waits from when the agent stops speaking. An agent that lets the caller speak first says nothing to stop, and
        # Pipecat has no public way to be told to wait anyway.
        self._wait_for_caller = user_aggregator._user_idle_controller.wait_for_user

        @user_aggregator.event_handler("on_user_turn_idle")
        async def _idle(_aggregator):
            if not self._speaking:      # it is the caller who waits, for a slow tool: the reply is not finished
                await queue([FlowQuietFrame(turn=self._turns)])

    async def _went_quiet(self) -> None:
        silence, rules = self.conv.agent["silence"], self.conv.agent["rules"]
        if self._quiet > silence["check_ins"]:       # nor did they answer the goodbye
            self._gave_up = True
            await self.push_frame(EndWorkerFrame(reason="the caller went quiet"))
            return
        if self.conv.filling_in():                   # busy with what the agent put on their screen
            await self._wait_for(silence["check_in_after_s"])
            return
        waited, self._quiet = silence["check_in_after_s"] * (self._quiet + 1), self._quiet + 1
        last = self._quiet > silence["check_ins"]
        self._settle_heard()
        line = rules["quiet_goodbye" if last else "check_in"]
        self.conv.check_in(line, waited)
        await self.events.flush()
        await self._wait_for(HANG_UP_AFTER_S if last else silence["check_in_after_s"] * (self._quiet + 1))
        await self.push_frame(LLMFullResponseStartFrame())
        await self.push_frame(LLMTextFrame(line))
        await self.push_frame(LLMFullResponseEndFrame())

    async def _wait_for(self, seconds: float) -> None:
        """How long the user aggregator waits, from now or from when the agent has stopped speaking, before it reports."""
        await self.push_frame(UserIdleTimeoutUpdateFrame(timeout=seconds), FrameDirection.UPSTREAM)

    # ---- the page ------------------------------------------------------------------------------

    async def open_screen(self) -> None:
        """The caller's page has opened: the current step's components go there now, later ones as they come."""
        self.conv.open_screen()
        await self.events.flush()

    def close_screen(self) -> None:
        """The page has closed; components already shown stay in the page's history for a reopen."""
        self.conv.close_screen()

    # ---- what was heard ------------------------------------------------------------------------

    def follow(self, assistant_aggregator) -> None:
        """Take what was played of each reply from the call's assistant aggregator. Without one, every reply that was
        made counts as heard."""
        self._following = True

        @assistant_aggregator.event_handler("on_assistant_turn_stopped")
        async def _stopped(_aggregator, message):
            self._played = (spoken_part(message.content or ""), not message.interrupted)

    def _settle_heard(self) -> None:
        """The caller's next turn begins: the last reply is what they heard of it. No word from the aggregator means
        that none of it was played, or not all of it yet; asking once more is cheaper than a yes to half a question."""
        heard, whole = self._played or ("", False)
        if self._following and self._replied and not whole:
            self.conv.interrupted(heard=heard)
        self._replied, self._played = False, None

    # ---- turns ---------------------------------------------------------------------------------

    async def _start(self) -> None:
        if self._started:
            return
        self._started = True
        await self._turn(self.conv.start())

    def _new_caller_turn(self, messages: list) -> tuple[str | None, list[str]]:
        """What the caller said (or typed on the page) since the last turn, and the photos they sent from the
        page (data URLs; CallSession.page_photo adds each as an image message). Notes are for an LLM reading
        the Pipecat context; the flow keeps its own history, so they are skipped."""
        if len(messages) < self._seen:  # the context was rewritten: only its last message can be new
            self._seen = len(messages) - 1
        new, self._seen = messages[self._seen:], len(messages)
        caller = [m for m in new if isinstance(m, dict) and m.get("role") == "user"]
        said = [text_of(m.get("content")).strip() for m in caller]
        return (" ".join(s for s in said if s and not s.startswith(NOTE_PREFIX)) or None,
                [url for m in caller for url in photo_urls(m.get("content"))])

    async def _turn(self, pieces: AsyncGenerator[str], ask_again: bool = True) -> bool:
        """Speak one turn of the flow, then end the call if the flow handed off. False when the turn failed:
        the flow is back where it was before it, and the caller has been asked to say it again (``ask_again``)."""
        self._settle_heard()
        self._turns += 1
        if self._quiet:
            self._quiet = 0
            await self._wait_for(self.conv.agent["silence"]["check_in_after_s"])
        t0, responding, completed = time.perf_counter(), False, True
        before = copy.deepcopy(self.conv.snapshot())  # a snapshot shares its lists with the conversation
        await self.start_ttfb_metrics()

        async def say(text: str) -> None:
            nonlocal responding
            if not responding:
                responding = self._replied = True
                await self.stop_ttfb_metrics()
                logger.info(f"[FLOW] first text in {(time.perf_counter() - t0) * 1000:.0f} ms at {self.conv.state.node}")
                await self.push_frame(LLMFullResponseStartFrame())
            await self.push_frame(LLMTextFrame(text))

        self._speaking = True
        try:
            async with aclosing(pieces):  # cut off between two words, the model request is closed now, not later
                async for text in pieces:
                    await self.events.flush()
                    await say(text)
            self._speaking = False
        except asyncio.CancelledError:
            self._settle_cut_off()
            raise
        except Exception as e:  # no model answered, or the engine failed
            self._speaking, completed = False, False
            self.conv.rewind(before)
            # A model that is down needs no traceback; anything else is a fault to find.
            if isinstance(e, ModelFailed):
                logger.error(f"[FLOW] turn failed: {e}")
            else:
                logs.raised("[FLOW] turn", e, log_details())
            await self.push_error(error_msg=f"flow turn failed: {logs.error_text(e, log_details())}", exception=e)
            if ask_again:
                line = lost_line(self.conv.agent)
                await say(f" {line}" if responding else line)
            self._replied = False   # what it said is not in the conversation, which is as it was before
        finally:
            if responding:
                await self.push_frame(LLMFullResponseEndFrame())
        await self.events.flush()
        if not responding and self._wait_for_caller:
            await self._wait_for_caller()
        await self._hand_off()
        return completed

    def _settle_cut_off(self) -> None:
        """The turn stopped before the engine finished it: let the conversation keep what was said."""
        if self._speaking:
            self._speaking = False
            self.conv.interrupted()

    async def _hand_off(self) -> None:
        record = self.conv.ended
        if not record or self._handed_off:
            return
        self._handed_off = True
        logger.info(f"[FLOW] handoff at {record['id']}: {record['action']}")
        if self.on_handoff is not None:
            await self.on_handoff(record)
        if self.end_on_handoff:
            # Downstream, so the last line queued ahead of it is spoken before the call ends.
            await self.push_frame(EndWorkerFrame(reason=f"flow ended at {record['id']}"))
