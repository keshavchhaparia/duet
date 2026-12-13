"""The simulated caller: an LLM playing a person, with its own ears (STT) and voice (TTS).

    line (agent's speech) → STT (Flux) → user aggregator → LLM (prompts/caller.md + persona)
      → TTS (the scenario's voice) → line (the agent hears it) → assistant aggregator

It hears the agent the way a person on the phone would, through speech-to-text, so its turn
taking and the agent's are both real. It hangs up with ``hang_up``; a scenario with a photo also gives it ``send_photo``, which
sends that picture from its phone page, as a person would take and upload it.
"""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import FunctionCallResultProperties, LLMMessagesAppendFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair, LLMUserAggregatorParams
from pipecat.services.llm_service import FunctionCallParams
from pipecat.turns.user_stop import ExternalUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from duet.runtime import llm_service, stt_service, tts_service
from duet.config import Settings
from duet.sessions import SpeakingTracker, note
from duet.simulation.line import LineTransport
from duet.simulation.scenarios import Scenario
from duet.turns import BargeInTurnStart

CALLER_PROMPT = Path(__file__).resolve().parent.parent / "prompts" / "caller.md"
HANG_UP = FunctionSchema(name="hang_up", description="End the call. Say goodbye first, then call this.",
                         properties={}, required=[])
SEND_PHOTO = FunctionSchema(
    name="send_photo",
    description="Take the photo described in your situation and send it from the support page on your phone. "
                "Only when the agent asks for a photo. Say something short as you do it (\"okay, sending it now\").",
    properties={}, required=[])
SendPhoto = Callable[[], Awaitable[str]]  # sends the scenario's photo; returns what happened
# After its own tools the caller says nothing more: a second reply came out as "the call is now
# ending" or "hanging up now", spoken aloud, which no real caller says.
QUIET = FunctionCallResultProperties(run_llm=False)
PHOTO_SENT = "sent"


def photo_result_properties(status: str) -> FunctionCallResultProperties | None:
    """Quiet once the photo is sent: the agent answers it. Not sent, the caller must react ("it
    won't let me, nothing's open"): left silent, both sides waited out the call (2026-12-10, when
    the agent read out an address and code without opening the page)."""
    return QUIET if status == PHOTO_SENT else None


@dataclass
class _Speaking:
    """What BargeInTurnStart and SpeakingTracker need to know about the caller's own speech."""
    bot_speaking: bool = False
    user_speaking: bool = False
    bot_replies: int = 0
    bot_words: set[str] = field(default_factory=set)


class Caller:
    def __init__(self, scenario: Scenario, transport: LineTransport, settings: Settings,
                 send_photo: SendPhoto | None = None):
        self.hung_up = asyncio.Event()
        self._speaking = _Speaking()
        context = LLMContext()
        tools = [HANG_UP] + ([SEND_PHOTO] if send_photo else [])
        context.set_tools(ToolsSchema(standard_tools=tools))
        llm = llm_service(settings.caller_model, f"{CALLER_PROMPT.read_text()}\n{scenario.persona}")
        llm.register_function("hang_up", self._hang_up, cancel_on_interruption=False)
        if send_photo:
            async def _send_photo(params: FunctionCallParams):
                status = await send_photo()
                await params.result_callback({"status": status}, properties=photo_result_properties(status))
            llm.register_function("send_photo", _send_photo, cancel_on_interruption=False)
        aggregators = LLMContextAggregatorPair(context, user_params=LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(
                start=[BargeInTurnStart(self._speaking, min_words=settings.barge_in_min_words)],
                stop=[ExternalUserTurnStopStrategy(timeout=settings.turn_agg_timeout_s)])))
        self.voice_failed = asyncio.Event()   # its TTS errored, so nothing it says is heard
        self.error = ""
        tts = tts_service(settings, scenario.voice or settings.caller_voice_id)
        self.worker = PipelineWorker(
            Pipeline([transport.input(), stt_service(settings, scenario.eot_threshold, scenario.eot_timeout_ms), aggregators.user(), llm, tts,
                      transport.output(), aggregators.assistant()]),
            params=PipelineParams(enable_metrics=False),
            observers=[SpeakingTracker(self._speaking)],
        )

        @self.worker.event_handler("on_pipeline_error")
        async def _on_error(_worker, frame):
            # A wrong voice id once left a demo silent for five minutes: end it and say why.
            if frame.processor is tts and not self.voice_failed.is_set():
                self.error = str(frame.error)
                self.voice_failed.set()

    @property
    def speaking(self) -> bool:
        return self._speaking.bot_speaking

    async def _hang_up(self, params: FunctionCallParams):
        await params.result_callback({"status": "hanging up"}, properties=QUIET)
        self.hung_up.set()

    async def notice(self, text: str) -> None:
        """Something the caller sees rather than hears (their phone screen): context only, no reply."""
        await self.worker.queue_frames([LLMMessagesAppendFrame(messages=[note(text)], run_llm=False)])
