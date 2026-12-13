"""duet-v4 training targets: the teacher's reply is read safely and the best-retrieving candidate wins."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "rewriter"))

from v4 import parse_candidates, score  # noqa: E402


def test_candidates_are_cleaned_deduplicated_and_kept_in_order():
    reply = '```json\n{"queries": ["paper roll install.", "Paper roll install", "\\"receipt prints blank\\"", ""]}\n```'
    assert parse_candidates(reply) == ["paper roll install", "receipt prints blank"]


def test_an_unusable_reply_gives_no_candidates():
    assert parse_candidates("paper roll install") == []
    assert parse_candidates('{"query": "x"}') == []


def test_synthetic_score_is_the_reciprocal_rank_of_the_right_article():
    assert score({"ranks": [None, 2, 1]}) == [0.0, 0.5, 1.0]


def test_tillwave_score_weights_helpful_hits_by_rank():
    assert score({"helps": [[False, True, None], [True, False, False]]}) == [0.5, 1.0]
