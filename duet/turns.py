"""When the caller's speech cuts the agent off (barge-in).

Flux proposes a turn start on any sound it takes for speech, and Pipecat's external
strategy turns every proposal into an interruption. On a real call that cut the agent off for "okay", "got it" and "hello?", and for fragments
of its own voice coming back through the caller's mic ("through", "If you want,"). It
then answered the backchannel as if it were a question ("I'm here!").

So while the agent is speaking, a proposal is held until the caller's words show it is
a real interruption:
  * a stop word ("wait", "no", "stop") interrupts at once;
  * otherwise `min_words` words that are not all backchannels and not all words the
    agent is saying right now (its own echo).
A held turn whose final transcript is only a backchannel or echo is dropped: no
interruption, nothing added to the context, no reply. When the agent is silent every
proposal starts a turn at once, as before.
"""
from __future__ import annotations

import re

from loguru import logger

from pipecat.frames.frames import (
    Frame,
    InterimTranscriptionFrame,
    ProposedUserStartedSpeakingFrame,
    TranscriptionFrame,
)
from pipecat.turns.types import ProcessFrameResult
from pipecat.turns.user_start import ExternalUserTurnStartStrategy

# Listener sounds that mean "go on", not "stop".
BACKCHANNELS = frozenset(
    "ok okay yeah yes yep yup uh huh mhm mm hmm um right sure alright got it cool great "
    "fine thanks thank you i see".split())
# Words that mean "stop" on their own.
STOP_WORDS = frozenset("wait stop no hold hang sorry excuse pause actually but".split())


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower().replace("-", " "))


def is_interruption(text: str, bot_words: set[str], min_words: int) -> bool:
    said = words(text)
    if any(w in STOP_WORDS for w in said):
        return True
    if all(w in BACKCHANNELS for w in said) or all(w in bot_words for w in said):
        return False
    return len(said) >= min_words


class BargeInTurnStart(ExternalUserTurnStartStrategy):
    """Flux's turn start, held while the agent speaks until the words show a real interruption."""

    def __init__(self, session, *, min_words: int, **kwargs):
        super().__init__(**kwargs)
        self._session = session  # CallSession: bot_speaking and bot_words
        self._min_words = min_words
        self._held = False

    async def handle_user_turn_started(self):
        await super().handle_user_turn_started()
        self._held = False

    async def process_frame(self, frame: Frame) -> ProcessFrameResult:
        if isinstance(frame, ProposedUserStartedSpeakingFrame):
            if not self._session.bot_speaking:
                return await super().process_frame(frame)
            self._held = True
            return ProcessFrameResult.STOP
        if self._held and isinstance(frame, (InterimTranscriptionFrame, TranscriptionFrame)):
            final = isinstance(frame, TranscriptionFrame)
            # Once the agent has stopped, anything the caller says is their turn.
            if not self._session.bot_speaking or is_interruption(
                    frame.text, self._session.bot_words, self._min_words):
                self._held = False
                logger.debug(f"{self}: barge-in on {frame.text!r}")
                await self.trigger_user_turn_started()
                return ProcessFrameResult.STOP
            if final:
                self._held = False
                logger.debug(f"{self}: ignored while the agent speaks: {frame.text!r}")
                await self.trigger_reset_aggregation()
        return ProcessFrameResult.CONTINUE
