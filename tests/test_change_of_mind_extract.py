"""Fixed transcripts: both designs are asked about the same turn from the same state."""

import asyncio
import json

from experiments.change_of_mind.extract import compare, replay, stated
from experiments.change_of_mind.extract_report import analyse, load
from experiments.change_of_mind.scenarios import pack

CASES = {s.id: s for s in pack(None)}


class Fake:
    """A model that answers every request with the same text."""

    def __init__(self, text: str):
        self.text, self.kinds = text, []

    async def chat(self, _messages, kind, tools=None, stop=None):
        self.kinds.append(kind)
        yield {"content": self.text}


def test_only_the_target_turn_reaches_the_model_and_only_once():
    for design, kind in (("D", "reply"), ("R", "route")):
        model = Fake("[set day=Monday] Sure.")
        got = asyncio.run(replay(CASES["appt-13"], design, 2, model))
        assert model.kinds == [kind] and got["values"]["day"] == "Monday"


def test_a_missed_change_counts_as_wrong():
    right = asyncio.run(replay(CASES["appt-13"], "D", 2, None))
    got = asyncio.run(replay(CASES["appt-13"], "D", 2, Fake("[] Sure.")))
    c = compare(right, got)
    assert c["wrong"] == ["day"] and not c["same_values"] and not c["same_step"]


def test_the_two_designs_agree_when_the_reading_is_the_same():
    for sid in ("appt-14", "supp-07", "rent-10"):
        for turn in (1, 2, 3):
            a, b = (asyncio.run(replay(CASES[sid], d, turn, None)) for d in ("D", "R"))
            assert a == b
    assert asyncio.run(replay(CASES["appt-13"], "D", 12, None)) is None


def test_values_a_tool_returned_are_not_scored():
    assert stated("appointment") == {"name", "customer_type", "phone", "tag", "location", "day", "time", "ok_book"}


def test_the_table_counts_only_turns_both_designs_read():
    def row(case, turn, design, right):
        return {"scenario": case, "turn": turn, "design": design, "same_values": right, "same_step": right, "notes": "[]",
                "missing": [] if right else ["day"], "wrong": [], "extra": [], "error": None}
    turns = {("a", 1): {"D": row("a", 1, "D", True), "R": row("a", 1, "R", False)},
             ("b", 1): {"D": row("b", 1, "D", False), "R": row("b", 1, "R", False)}}
    a = analyse(turns)
    assert a["designs"]["D"]["values_right"] == 1 and a["designs"]["R"]["turns_with_missing"] == 2
    assert a["R_minus_D_same_values"]["difference"] == -.5 and a["R_minus_D_same_values"]["only_D_right"] == 1


def test_a_turn_one_design_did_not_reach_is_left_out(tmp_path):
    rows = [{"meta": True}, {"scenario": "a", "turn": 1, "design": "D"}, {"scenario": "a", "turn": 1, "design": "R"},
            {"scenario": "a", "turn": 2, "design": "D"}]
    path = tmp_path / "x.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    assert list(load(path)) == [("a", 1)]


def test_a_reply_without_notes_keeps_what_was_held(tmp_path):
    before = {"values": {"day": "Friday"}, "after": "check"}
    rows = [{"scenario": "a", "turn": 1, "design": "D", "notes": "[set day=Friday]", "right": before, "same_values": True, "same_step": True, "error": None},
            {"scenario": "a", "turn": 2, "design": "D", "notes": None, "right": {**before, "after": "faq"}, "values": {}, "missing": ["day"],
             "wrong": [], "extra": [], "same_values": False, "same_step": False, "error": None}]
    path = tmp_path / "x.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    row = load(path)[("a", 2)]["D"]
    assert row["same_values"] and row["missing"] == [] and not row["same_step"]
