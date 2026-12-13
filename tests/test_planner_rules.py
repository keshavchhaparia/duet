"""Duet's transfer rule: only a request for a person (or to move the call) skips the KB."""
import pytest

from duet.knowledge.planner import LIVE_AGENT


@pytest.mark.parametrize("turn", [
    "can you transfer me to a person", "transfer me please", "I want to speak to someone",
    "get me a real person", "transfer my call to support"])
def test_person_requests_match(turn):
    assert LIVE_AGENT.search(turn)


@pytest.mark.parametrize("turn", [
    "I want to transfer some money", "how long does a bank transfer take", "can I transfer my warranty"])
def test_other_transfers_do_not(turn):
    assert not LIVE_AGENT.search(turn)
