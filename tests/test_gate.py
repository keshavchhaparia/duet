"""The default gate on the turns that made the old one look careless (models/ is gitignored: skipped without it)."""
from pathlib import Path

import pytest

from duet.knowledge.planner import DEFAULT_GATE, DEFAULT_GATE_THRESHOLD, QueryPlanner

MODELS = Path(__file__).resolve().parents[1] / "models"
pytestmark = pytest.mark.skipif(not (MODELS / DEFAULT_GATE / "model_int8.onnx").exists(), reason="gate not present")

AGENT = "To refund it, press Menu, then Refund, and enter the supervisor password."
PAPER = [{"role": "user", "content": "My receipts are coming out blank."},
         {"role": "assistant", "content": "Let's check the paper roll. Open the paper cover at the top of the "
                                          "terminal and tell me which way the roll faces."}]


@pytest.fixture(scope="module")
def planner():
    return QueryPlanner(MODELS, threshold=DEFAULT_GATE_THRESHOLD, gate=DEFAULT_GATE)


@pytest.mark.parametrize("turn", ["Sorry. Go on.", "Alright, done that.", "Okay. I'm on the page now.", "Thanks, goodbye."])
def test_turns_that_ask_nothing_new_skip_the_lookup(planner, turn):
    plan = planner.gate([{"role": "assistant", "content": AGENT}, {"role": "user", "content": turn}])
    assert not plan.need_kb, (turn, plan.gate_prob)


@pytest.mark.parametrize("turn", ["Yeah.", "Yeah, yeah.", "Mm-hmm.", "Right.", "Okay yeah.", "Um, so.", "Yeah, I",
                                  "Is there a", "So can I"])
def test_fillers_and_cut_off_turns_skip_the_lookup(planner, turn):
    # a question cut off before it says what it is about is searched when the caller finishes it
    plan = planner.gate(PAPER + [{"role": "user", "content": turn}])
    assert not plan.need_kb, (turn, plan.gate_prob)


@pytest.mark.parametrize("turn", ["It says password incorrect, what now?", "How long does the refund take to show?",
                                  "The screen says alert irruption and won't take payments."])
def test_new_questions_and_problems_look_it_up(planner, turn):
    plan = planner.gate([{"role": "assistant", "content": AGENT}, {"role": "user", "content": turn}])
    assert plan.need_kb, (turn, plan.gate_prob)


@pytest.mark.parametrize("turn", ["Why?", "Which way up?", "What does that mean?", "It's still blank."])
def test_short_questions_and_unexpected_results_still_look_it_up(planner, turn):
    plan = planner.gate(PAPER + [{"role": "user", "content": turn}])
    assert plan.need_kb, (turn, plan.gate_prob)


OFFER = ("I can't reverse it from here, but I can open a case for the team, or I can talk you through refunding it "
         "on the terminal yourself. Which would you like?")


@pytest.mark.parametrize("turn,need", [("I'd rather do it myself. Can you talk me through it?", True),
                                       ("Just open the case, please.", False)])
def test_accepting_an_offer_looks_it_up_only_when_it_needs_the_guide(planner, turn, need):
    plan = planner.gate([{"role": "assistant", "content": OFFER}, {"role": "user", "content": turn}])
    assert plan.need_kb == need, (turn, plan.gate_prob)
