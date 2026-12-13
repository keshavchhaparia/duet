"""The hit relevance model follows the caller, not the agent's last topic (models/ is gitignored: skipped without it)."""
from pathlib import Path

import pytest

from duet.knowledge.relevance import DEFAULT_MIN_RELEVANCE as BAR, RelevanceScorer

MODEL = Path(__file__).resolve().parents[1] / "models" / "relevance"
pytestmark = pytest.mark.skipif(not (MODEL / "model_int8.onnx").exists(), reason="relevance model not present")

AGENT = "To refund a payment, press Menu, choose Refund, then enter the supervisor password."
REFUND = "REFUNDS: Press MENU and select REFUND. Enter the supervisor password and press the green key."
PAPER = "CHANGING THE PAPER ROLL: open the printer cover, insert the roll feeding from the bottom, close the cover."


@pytest.fixture(scope="module")
def scorer():
    return RelevanceScorer(MODEL, threads=1)


def _score(scorer, turn):
    return scorer.score([{"role": "assistant", "content": AGENT}, {"role": "user", "content": turn}], [REFUND, PAPER])


def test_a_caller_who_changes_topic_gets_the_new_topics_passage(scorer):
    refund, paper = _score(scorer, "Different thing, how do I put a new paper roll in?")
    assert paper > BAR > refund


def test_a_follow_up_on_the_same_topic_keeps_it(scorer):
    refund, paper = _score(scorer, "It says password incorrect, what do I do?")
    assert refund > BAR > paper


def test_a_goodbye_needs_no_passage(scorer):
    assert max(_score(scorer, "That's all, thanks. Goodbye.")) < BAR
