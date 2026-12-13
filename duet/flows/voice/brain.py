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
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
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
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from duet.flows.conversation import FlowConversation
from duet.flows.history import photo_urls, text_of

NOTE_PREFIX = "[Note:"  # a system note in the Pipecat context (duet.sessions.note), never the caller's words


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
                logger.warning(f"[FLOW] delivering {event.get('type')} failed: {e}")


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
        self._seen = 0          # context messages already answered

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
                await self._turn(self.conv.event(frame.event, frame.values))
        else:
            await self.push_frame(frame, direction)

    # ---- the page ------------------------------------------------------------------------------

    async def open_screen(self) -> None:
        """The caller's page has opened: the current step's components go there now, later ones as they come."""
        self.conv.open_screen()
        await self.events.flush()

    def close_screen(self) -> None:
        """The page has closed. FlowConversation has no close yet, so the flag the prompt and the
        components read is set here; components already shown stay in the page's history for a reopen."""
        self.conv.state.screen_open = False
        self.conv.run.emit("screen", open=False)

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

    async def _turn(self, pieces: AsyncIterator[str]) -> None:
        """Speak one turn of the flow, then end the call if the flow handed off."""
        t0, responding = time.perf_counter(), False
        await self.start_ttfb_metrics()
        self._speaking = True
        try:
            async for text in pieces:
                await self.events.flush()
                if not responding:
                    responding = True
                    await self.stop_ttfb_metrics()
                    logger.info(f"[FLOW] first text in {(time.perf_counter() - t0) * 1000:.0f} ms at {self.conv.state.node}")
                    await self.push_frame(LLMFullResponseStartFrame())
                await self.push_frame(LLMTextFrame(text))
            self._speaking = False
        except asyncio.CancelledError:
            self._settle_cut_off()
            raise
        except Exception as e:  # a failed model request or tool: the caller can speak again
            self._settle_cut_off()
            logger.exception("[FLOW] turn failed")
            await self.push_error(error_msg=f"flow turn failed: {e}", exception=e)
        finally:
            if responding:
                await self.push_frame(LLMFullResponseEndFrame())
        await self.events.flush()
        await self._hand_off()

    def _settle_cut_off(self) -> None:
        """The turn stopped before the engine finished it. FlowConversation keeps its reply only when the
        turn completes, so record what was said, and let the engine undo a step it cannot wait in."""
        if not self._speaking:
            return
        self._speaking = False
        turn = self.conv.turn
        turn.interrupted()
        if said := turn.said():
            self.conv.messages.append({"role": "assistant", "content": said})

    async def _hand_off(self) -> None:
        record = self.conv.turn.ended  # set only by the turn that reached the end or transfer node
        if not record:
            return
        logger.info(f"[FLOW] handoff at {record['id']}: {record['action']}")
        if self.on_handoff is not None:
            await self.on_handoff(record)
        if self.end_on_handoff:
            # Downstream, so the last line queued ahead of it is spoken before the call ends.
            await self.push_frame(EndWorkerFrame(reason=f"flow ended at {record['id']}"))
