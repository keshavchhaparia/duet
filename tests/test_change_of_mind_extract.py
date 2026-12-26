"""Fixed transcripts: both designs are asked about the same turn from the same state."""

import asyncio

from experiments.change_of_mind.extract import compare, replay, stated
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
