"""duet-v5b training data: no target that flips the caller's meaning, and no Tillwave product name in a target."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "rewriter"))

import v5b  # noqa: E402


def test_candidates_judged_to_flip_or_drop_the_meaning_are_left_out():
    row = {"business": "gym", "candidates": ["a", "b", "c", "d"], "ranks": [1, None, 2, 3]}
    kept = v5b.keeping_meaning(row, ["contradicts", "keeps", "drops", "keeps"])
    assert kept["candidates"] == ["b", "d"]
    assert kept["ranks"] == [None, 3]  # the retrieval check stays aligned with its candidate


def test_tillwave_hits_stay_aligned_too():
    row = {"business": "tillwave", "candidates": ["a", "b"], "helps": [[True], [False]]}
    assert v5b.keeping_meaning(row, ["drops", "keeps"])["helps"] == [[False]]


def test_a_turn_with_no_candidate_keeping_the_meaning_is_dropped():
    row = {"business": "gym", "candidates": ["a", "b"], "ranks": [1, 1]}
    assert v5b.keeping_meaning(row, ["contradicts", "drops"]) is None


def test_an_unjudged_turn_is_left_alone():
    row = {"business": "gym", "candidates": ["a"], "ranks": [1]}
    assert v5b.keeping_meaning(row, None) == row


def test_tillwave_company_and_product_names_are_taken_out_but_not_the_verb():
    row = {"business": "tillwave", "candidates": ["Move 3500 terminal stuck on logo", "Tillwave Move/3500 battery",
                                                  "Move three five zero zero charging dock", "move funds to bank account"]}
    assert v5b.without_names(row)["candidates"] == ["terminal stuck on logo", "battery", "charging dock",
                                                     "move funds to bank account"]


def test_other_businesses_keep_their_product_names():
    row = {"business": "printers_3d", "candidates": ["Layerforge X2 nozzle clog"]}
    assert v5b.without_names(row)["candidates"] == ["X2 nozzle clog"]  # company name out (v5), model kept


def test_the_teacher_is_told_how_answers_and_fixes_change_the_search():
    assert 'after a "no", never write what the agent asked about as if it were true' in v5b.TEACHER_PROMPT_V5B
    assert "search the new question, not the solved problem" in v5b.TEACHER_PROMPT_V5B


def test_new_turns_come_only_from_training_businesses():
    from common import DEV_BUSINESSES_ALL
    assert v5b.training_businesses() and not set(v5b.training_businesses()) & DEV_BUSINESSES_ALL
