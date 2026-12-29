"""duet-v5 training data and the optional search instruction: no company name in a target, a fixed instruction per
turn, the runner-up as a second target only when it is close, and the student's input format."""
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")   # train.py needs it; CI installs without the "train" group

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "rewriter"))

import train  # noqa: E402
import v4  # noqa: E402
import v5  # noqa: E402
from duet.knowledge.planner import rewrite_input, reads_focus  # noqa: E402


def test_the_company_name_is_taken_out_of_every_candidate():
    row = {"business": "airline", "candidates": ["SkyLark Airlines seat change", "Skylark's EarlyBird fee", "SkyLark"]}
    assert v5.without_brand(row)["candidates"] == ["seat change", "EarlyBird fee", "SkyLark"]  # never empty


def test_a_business_without_a_known_name_is_left_alone():
    row = {"business": "waste_collection", "candidates": ["bin collection day"]}
    assert v5.without_brand(row) == row


def test_each_turn_always_gets_the_same_instruction():
    table = {"gym": {"sensible": ["a", "b", "c"], "irrelevant": ["x", "y"]}}
    picks = [v5.focus_of(f"id-{i}", "gym", table) for i in range(400)]
    assert picks == [v5.focus_of(f"id-{i}", "gym", table) for i in range(400)]
    kinds = [k for k, _ in picks]
    assert {"none", "sensible", "irrelevant"} == set(kinds)
    assert all(f == v5.NO_FOCUS for k, f in picks if k == "none")
    assert v5.focus_of("id-1", "unknown_business", table) == ("none", v5.NO_FOCUS)


def _checked(tmp_path, ranks):
    f = tmp_path / "checked.jsonl"
    f.write_text(json.dumps({"id": "t1", "business": "gym", "shape": "direct", "generator": "g",
                             "messages": [], "candidates": ["a", "b", "c", "d"], "ranks": ranks}) + "\n")
    return f


def test_the_runner_up_is_a_second_target_only_when_close(tmp_path):
    out = tmp_path / "pairs.jsonl"
    v4.pairs(checked=_checked(tmp_path, [1, 1, None, None]), out_path=out, second_within=0.75)
    assert [r["query"] for r in map(json.loads, out.open())] == ["a", "b"]
    v4.pairs(checked=_checked(tmp_path, [1, 3, None, None]), out_path=out, second_within=0.75)
    assert [r["query"] for r in map(json.loads, out.open())] == ["a"]
    v4.pairs(checked=_checked(tmp_path, [None, None, None, None]), out_path=out, second_within=0.75)
    assert [r["query"] for r in map(json.loads, out.open())] == ["a"]  # nothing found: no second target


def test_the_instruction_follows_the_turns_in_training_and_at_runtime():
    turns = [{"role": "assistant", "content": "How can I help?"}, {"role": "user", "content": "it beeps"}]
    row = {"messages": turns, "focus": "error codes"}
    assert train.model_input(row) == rewrite_input(turns, "error codes")
    assert rewrite_input(turns, "").endswith("\nfocus: none")
    assert rewrite_input(turns) == train.model_input({"messages": turns})  # a plain rewriter sees no focus line


def test_only_a_rewriter_trained_with_instructions_reads_one(tmp_path):
    assert not reads_focus(tmp_path)
    (tmp_path / "rewriter.json").write_text('{"focus": true}')
    assert reads_focus(tmp_path)
