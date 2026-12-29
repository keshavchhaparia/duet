"""What every flow agent's voice call shares: the server's runtime, the speech services, turn-taking and the
history wiring. The call itself is built in duet/flows/voice/call.py, where ``FlowBrain`` stands in the place
of an LLM service:

    browser mic or simulated line -> transport.input -> Flux STT -> UserTranscriptTap -> user aggregator
      -> FlowBrain -> ShowSplitter -> Cartesia TTS -> transport.output -> assistant aggregator
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

from loguru import logger

from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregatorParams,
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.services.openai.responses.llm import OpenAIResponsesHttpLLMService
from pipecat.turns.user_stop import ExternalUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from duet.config import Settings
from duet.history import CUT_OFF, History
from duet.knowledge.planner import QueryPlanner
from duet.knowledge.retriever import Retriever
from duet.processors import spoken_part
from duet.sessions import CallSession, SessionRegistry
from duet.turns import BargeInTurnStart

DEFAULT_VOICE = "71a7ad14-091c-4e8e-a314-022ece01c121"  # default Cartesia voice


@dataclass
class Runtime:
    """What every call shares: built once by the server."""
    registry: SessionRegistry
    planner: QueryPlanner | None
    retriever_for: Callable[[str | None], Retriever | None]   # a knowledge base id -> its retriever
    settings: Settings
    history: History                 # every conversation, turn by turn


def llm_service(model: str, system_instruction: str | None = None):
    """Claude models through Anthropic (ANTHROPIC_API_KEY), every other model through OpenAI.
    The simulated caller's model; a flow agent's own requests go through the flow engine."""
    if model.startswith("claude"):
        from pipecat.services.anthropic.llm import AnthropicLLMService
        return AnthropicLLMService(
            api_key=os.environ["ANTHROPIC_API_KEY"],
            settings=AnthropicLLMService.Settings(model=model, system_instruction=system_instruction))
    return OpenAIResponsesHttpLLMService(
        api_key=os.environ["OPENAI_API_KEY"],
        settings=OpenAIResponsesHttpLLMService.Settings(model=model, system_instruction=system_instruction),
    )


def stt_service(settings: Settings, eot_threshold: float | None = None,
                eot_timeout_ms: int | None = None) -> DeepgramFluxSTTService:
    """Flux speech-to-text. The end-of-turn values default to the settings; a simulated caller
    may pass its own, since an impatient person decides sooner that the other side has finished."""
    return DeepgramFluxSTTService(
        api_key=os.environ["DEEPGRAM_API_KEY"],
        settings=DeepgramFluxSTTService.Settings(
            model=settings.flux_model,
            eot_threshold=eot_threshold or settings.flux_eot_threshold,
            eot_timeout_ms=eot_timeout_ms or settings.flux_eot_timeout_ms,
            min_confidence=settings.flux_min_confidence,
        ),
    )


def tts_service(settings: Settings, voice_id: str = "") -> CartesiaTTSService:
    """The voice given, else CARTESIA_VOICE_ID, else Cartesia's default."""
    voice = voice_id or settings.tts_voice_id or DEFAULT_VOICE
    return CartesiaTTSService(api_key=os.environ["CARTESIA_API_KEY"],
                              settings=CartesiaTTSService.Settings(voice=voice))


def aggregators(settings: Settings, context: LLMContext, session, quiet_after_s: float = 0) -> LLMContextAggregatorPair:
    """Turn-taking: a barge-in needs a few words, and a turn ends when Flux says so. A flow call keeps its own
    history for the model, so the Pipecat context is only the transcript and is never summarized. ``quiet_after_s``: how
    long after the agent stopped speaking a caller who says nothing is told of (``on_user_turn_idle``); 0: never."""
    return LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(user_turn_strategies=UserTurnStrategies(
            start=[BargeInTurnStart(session, min_words=settings.barge_in_min_words)],
            stop=[ExternalUserTurnStopStrategy(timeout=settings.turn_agg_timeout_s)],
        ), user_idle_timeout=quiet_after_s),
        assistant_params=LLMAssistantAggregatorParams(enable_auto_context_summarization=False),
    )


def recorder(session: CallSession, write: Callable[..., None]) -> Callable[..., None]:
    """Each line of the conversation goes to the history and to live listeners (the demo log)."""
    def record(role: str, kind: str, text: str, data: dict | None = None) -> None:
        write(role, kind, text, data)
        session.emit({"type": "turn", "role": role, "kind": kind, "text": text, "data": data})
    return record


def record_turns(session: CallSession, user_agg, assistant_agg) -> None:
    """Spoken user turns and the agent's replies go to the history as the aggregators close them.
    Page turns and taps are recorded by CallSession itself."""
    @user_agg.event_handler("on_user_turn_message_added")
    async def _user(_agg, message):
        if message.content:
            session.record("user", "voice", message.content)

    @assistant_agg.event_handler("on_assistant_turn_stopped")
    async def _agent(_agg, message):
        if text := spoken_part(message.content or ""):
            session.record("agent", "speech", text, {"interrupted": True} if message.interrupted else None)


async def run_worker(worker: PipelineWorker, session: CallSession, rt: Runtime) -> None:
    """Run one conversation's pipeline to its end, then close its session and history."""
    ending = (CUT_OFF, "")
    try:
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        await runner.run()
        ending = session.flow.ending()
    finally:
        await rt.registry.end(session.call_id)
        rt.history.end(session.call_id, *ending)
        logger.info(f"[{session.channel.upper()}] {session.call_id} ended")
