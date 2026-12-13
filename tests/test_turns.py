"""Barge-in: what cuts the agent off while it speaks. Cases are from a real call."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from pipecat.frames.frames import InterimTranscriptionFrame, ProposedUserStartedSpeakingFrame, TranscriptionFrame
from pipecat.turns.types import ProcessFrameResult

from duet.turns import BargeInTurnStart, is_interruption, words

AGENT_SAYING = set(words("If you want, I can walk you through cleaning the filter."))


@pytest.mark.parametrize("text", ["Okay.", "Got it.", "Yeah.", "mm-hmm", "Okay, thank you."])
def test_backchannels_do_not_interrupt(text):
    assert not is_interruption(text, AGENT_SAYING, min_words=2)


@pytest.mark.parametrize("text", ["through", "If you want,", "walk you through"])
def test_the_agents_own_echo_does_not_interrupt(text):
    assert not is_interruption(text, AGENT_SAYING, min_words=2)


@pytest.mark.parametrize("text", ["Wait.", "No", "Sorry,", "It is happening for a month or something.",
                                  "Hello? Can you hear me?"])
def test_real_interruptions_do(text):
    assert is_interruption(text, AGENT_SAYING, min_words=2)


def test_one_ordinary_word_waits_for_a_second():
    assert not is_interruption("filter", set(), min_words=2)
    assert is_interruption("filter is", set(), min_words=2)


def _strategy(bot_speaking: bool):
    session = SimpleNamespace(bot_speaking=bot_speaking, bot_words=AGENT_SAYING)
    s = BargeInTurnStart(session, min_words=2)
    s.trigger_user_turn_started = AsyncMock()
    s.trigger_reset_aggregation = AsyncMock()
    return s, session


def _run(s, *frames):
    async def go():
        return [await s.process_frame(f) for f in frames]
    return asyncio.run(go())


def _interim(text):
    return InterimTranscriptionFrame(text, "u", "t")


def _final(text):
    return TranscriptionFrame(text, "u", "t", finalized=True)


def test_silent_agent_starts_the_turn_at_once():
    s, _ = _strategy(bot_speaking=False)
    assert _run(s, ProposedUserStartedSpeakingFrame()) == [ProcessFrameResult.STOP]
    s.trigger_user_turn_started.assert_awaited_once()


def test_backchannel_while_agent_speaks_is_dropped_without_a_reply():
    s, _ = _strategy(bot_speaking=True)
    _run(s, ProposedUserStartedSpeakingFrame(), _interim("Okay"), _final("Okay."))
    s.trigger_user_turn_started.assert_not_awaited()
    s.trigger_reset_aggregation.assert_awaited_once()


def test_interruption_waits_for_words_then_cuts_in():
    s, _ = _strategy(bot_speaking=True)
    _run(s, ProposedUserStartedSpeakingFrame(), _interim("it"))
    s.trigger_user_turn_started.assert_not_awaited()
    _run(s, _interim("it is happening"))
    s.trigger_user_turn_started.assert_awaited_once()


def test_held_turn_starts_once_the_agent_stops_speaking():
    s, session = _strategy(bot_speaking=True)
    _run(s, ProposedUserStartedSpeakingFrame())
    session.bot_speaking = False
    _run(s, _interim("okay"))           # now an answer, not a backchannel
    s.trigger_user_turn_started.assert_awaited_once()


def test_transcripts_without_a_held_turn_are_left_alone():
    s, _ = _strategy(bot_speaking=True)
    assert _run(s, _final("Okay.")) == [ProcessFrameResult.CONTINUE]
    s.trigger_reset_aggregation.assert_not_awaited()
