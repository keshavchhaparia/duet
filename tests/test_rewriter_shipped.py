"""The shipped rewriters (duet-v2, duet-v4, duet-v5, and duet-v5f the default) load through the production planner
and handle the real-call shapes they were trained for."""
from pathlib import Path

import pytest

from duet.knowledge.planner import DEFAULT_REWRITER, DISTILLED, REWRITERS, Plan, QueryPlanner, reads_focus, rewrite_input

MODELS = Path(__file__).resolve().parents[1] / "models"
SHIPPED = [pytest.param(name, marks=pytest.mark.skipif(
    not (MODELS / DISTILLED[name] / "encoder_model.onnx").exists(),
    reason=f"models/{DISTILLED[name]} not installed (gitignored)")) for name in ("duet-v2", "duet-v4", "duet-v5", "duet-v5f")]


def test_every_distilled_rewriter_is_selectable():
    assert set(DISTILLED) <= set(REWRITERS) and "rcd1" in REWRITERS


@pytest.fixture(scope="module", params=SHIPPED)
def planner(request):
    return QueryPlanner(MODELS, threshold=0.05, rewriter=request.param, threads=1)


def rewrite(planner, *turns):
    roles = ["assistant", "user"] * len(turns)
    return planner.rewrite(Plan(need_kb=True, gate_prob=1.0,
                                turns=[{"role": r, "content": t} for r, t in zip(roles[-len(turns):], turns)]))


def test_transfer_confirmation_is_the_plain_intent(planner):
    q = rewrite(planner, "I can put you through to our quotes team, would you like that?", "yes please")
    assert "human agent" in q.lower()


def test_short_answer_carries_the_agents_question(planner):
    q = rewrite(planner, "Have you already received a quote from us for the installation?", "No.")
    assert "quote" in q.lower()


def test_error_code_is_kept(planner):
    q = rewrite(planner, "How can I help?", "my unit is showing error E47 again")
    assert "e47" in q.lower()


@pytest.mark.parametrize("name", SHIPPED)
def test_rewrite_stops_at_the_token_cap(name):
    # A run-on rewrite (the conversation repeated back) once took 230 ms on a server CPU and
    # missed the prefetch budget; the cap bounds decoding time. Words <= tokens, so this holds.
    capped = QueryPlanner(MODELS, threshold=0.05, rewriter=name, threads=1, max_tokens=4)
    turns = [{"role": "assistant", "content": "Make sure the chip faces up and goes all the way in."},
             {"role": "user", "content": "yes that's how we do it, every card says bad read since this morning"}]
    assert 0 < len(capped._rewrite(turns).split()) <= 4


def test_default_rewriter_is_shipped():
    from duet.knowledge.planner import DEFAULT_REWRITER
    assert DEFAULT_REWRITER in DISTILLED


@pytest.mark.skipif(not (MODELS / DISTILLED[DEFAULT_REWRITER]).exists(), reason="default rewriter not installed")
def test_the_default_reads_no_instruction_as_none():
    """duet-v5f was trained with a search instruction or "none" and was measured with none: no agent sets one."""
    assert reads_focus(MODELS / DISTILLED[DEFAULT_REWRITER])
    assert rewrite_input([{"role": "user", "content": "it's blank"}], "").endswith("\nfocus: none")
