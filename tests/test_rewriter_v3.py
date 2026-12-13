"""duet-v3 loads through the production planner, writes short search phrases and skips no-search turns."""
from pathlib import Path

import pytest

from duet.knowledge.planner import DISTILLED, REWRITERS, Plan, QueryPlanner

MODELS = Path(__file__).resolve().parents[1] / "models"
needs_model = pytest.mark.skipif(not (MODELS / "rewriter-duet-v3" / "encoder_model.onnx").exists(),
                                reason="models/rewriter-duet-v3 not installed (gitignored)")


def test_duet_v3_is_selectable():
    assert "duet-v3" in DISTILLED and "duet-v3" in REWRITERS


def test_an_empty_rewrite_stays_empty():
    # "No search" must not become a query of the caller's numbers (keep_numbers appends those).
    planner = QueryPlanner.__new__(QueryPlanner)
    planner._rewrite = lambda turns: ""
    plan = Plan(need_kb=True, gate_prob=1.0, turns=[{"role": "user", "content": "thanks, my case is 20417, bye"}])
    assert planner.rewrite(plan) == ""


@pytest.fixture(scope="module")
def planner():
    return QueryPlanner(MODELS, threshold=0.05, rewriter="duet-v3", threads=1)


def rewrite(planner, *turns):
    roles = ["assistant", "user"] * len(turns)
    return planner.rewrite(Plan(need_kb=True, gate_prob=1.0,
                                turns=[{"role": r, "content": t} for r, t in zip(roles[-len(turns):], turns)]))


@needs_model
def test_goodbye_needs_no_search(planner):
    # The demo-page turn: a goodbye that mentions the reference once produced a long, cut-off query.
    q = rewrite(planner, "I've logged case CASE-20417 for a replacement terminal. Our team will call you within "
                         "4 business hours. Is there anything else?",
                "Yeah, that'd be good. Thanks. I've got the reference, so I'll wait to hear from them. "
                "Cheers for sorting it so quickly. Goodbye.")
    assert q == ""


@needs_model
def test_thanks_then_a_question_still_searches(planner):
    q = rewrite(planner, "Your refund is on its way, it takes 3 to 5 business days.",
                "thanks um is there a fee if i cancel my plan early")
    assert "cancel" in q.lower() and len(q.split()) <= 10


@needs_model
def test_short_answer_carries_the_agents_question(planner):
    q = rewrite(planner, "Have you already received a quote from us for the installation?", "No.")
    assert "quote" in q.lower()


@needs_model
def test_error_code_is_kept(planner):
    q = rewrite(planner, "How can I help?", "my unit is showing error E47 again")
    assert "e47" in q.lower()


@needs_model
def test_transfer_confirmation_is_the_plain_intent(planner):
    q = rewrite(planner, "I can put you through to our quotes team, would you like that?", "yes please")
    assert "human agent" in q.lower()
