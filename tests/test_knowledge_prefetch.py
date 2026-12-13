"""Single-shot retrieval: what reaches the planner, what lands in the context, and the budget."""

import asyncio

import pytest

from pipecat.frames.frames import LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.tests.utils import run_test

from duet.knowledge.chunking import Chunk
from duet.knowledge.planner import Plan, conversation
from duet.knowledge.spoken import keep_numbers, written_codes, written_form
from duet.knowledge.prefetch import KNOWLEDGE_TAG, KnowledgePrefetch
from duet.knowledge.quarry import _chunk
from duet.knowledge.retriever import fuse


def C(i, figures=()):
    return Chunk(chunk_id=i, source="doc.md", heading="H", text=f"text {i}", figures=list(figures))


class FakePlanner:
    def __init__(self, need=True, rewrite="rw", delay=0.0):
        self.need, self.rewritten, self.delay, self.seen = need, rewrite, delay, None

    def gate(self, messages):
        import time
        time.sleep(self.delay)
        self.seen = conversation(messages)
        return Plan(need_kb=self.need, gate_prob=0.9 if self.need else 0.1, turns=self.seen)

    def rewrite(self, plan):
        return self.rewritten


class FakeRetriever:
    def __init__(self, results):
        self.results, self.asked = results, []

    async def search(self, q, k, *, thorough=False):
        assert not thorough, "the per-turn lookup must never ask for the slow rerank"
        self.asked.append(q)
        return self.results[q]


async def _run(context, planner, retriever, budget_ms=500, mode="rewrite"):
    proc = KnowledgePrefetch(planner, retriever, k=3, budget_ms=budget_ms, rewrite_mode=mode)
    await run_test(proc, frames_to_send=[LLMContextFrame(context)])
    return context.get_messages()


def test_conversation_drops_notes_knowledge_and_page_tags():
    msgs = [{"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "[Note: The companion page is now connected.]"},
            {"role": "user", "content": f"{KNOWLEDGE_TAG}\nold"},
            {"role": "assistant", "tool_calls": [{"id": "x"}]},
            {"role": "user", "content": "[On the page] my order is CB-1"}]
    assert conversation(msgs) == [{"role": "assistant", "content": "Hi"},
                                  {"role": "user", "content": "my order is CB-1"}]


async def test_knowledge_is_injected_and_replaces_the_previous_turns():
    ctx = LLMContext(messages=[{"role": "user", "content": f"{KNOWLEDGE_TAG}\nstale"},
                               {"role": "assistant", "content": "Sure."},
                               {"role": "user", "content": "what does E4 mean"}])
    msgs = await _run(ctx, FakePlanner(rewrite="e4"), FakeRetriever({"e4": [C("a"), C("b")]}))
    knowledge = [m for m in msgs if m["content"].startswith(KNOWLEDGE_TAG)]
    assert len(knowledge) == 1 and "text a" in knowledge[0]["content"] and "stale" not in knowledge[0]["content"]
    assert msgs[-1] is knowledge[0] or msgs[-1]["content"].startswith(KNOWLEDGE_TAG)


async def test_gate_skip_keeps_the_previous_knowledge():
    # Real calls: the gate skips many short workflow answers that still need the last lookup.
    ctx = LLMContext(messages=[{"role": "user", "content": f"{KNOWLEDGE_TAG}\nprevious"},
                               {"role": "user", "content": "no"}])
    retriever = FakeRetriever({})
    msgs = await _run(ctx, FakePlanner(need=False), retriever)
    assert [m["content"] for m in msgs if m["content"].startswith(KNOWLEDGE_TAG)] == [f"{KNOWLEDGE_TAG}\nprevious"]
    assert retriever.asked == []


async def test_an_empty_rewrite_searches_the_callers_own_words():
    # The gate decides; duet-v3 can write no query for a turn the gate wants searched (live
    # calls: the opening problem), and then the caller's words are the query.
    ctx = LLMContext(messages=[{"role": "user", "content": "the screen says alert irruption"}])
    retriever = FakeRetriever({"the screen says alert irruption": [C("a")]})
    await _run(ctx, FakePlanner(rewrite=""), retriever, mode="rewrite+turn")
    assert retriever.asked == ["the screen says alert irruption"]


async def test_tool_results_do_not_trigger_a_lookup():
    planner = FakePlanner()
    ctx = LLMContext(messages=[{"role": "user", "content": "hi"},
                               {"role": "tool", "content": "{}", "tool_call_id": "x"}])
    await _run(ctx, planner, FakeRetriever({}))
    assert planner.seen is None


async def test_over_budget_turn_goes_ahead_untouched():
    ctx = LLMContext(messages=[{"role": "user", "content": "what does E4 mean"}])
    msgs = await _run(ctx, FakePlanner(delay=0.3), FakeRetriever({"rw": [C("a")]}), budget_ms=50)
    assert msgs == [{"role": "user", "content": "what does E4 mean"}]


async def test_fuse_mode_searches_raw_and_rewrite():
    ctx = LLMContext(messages=[{"role": "user", "content": "raw"}])
    retr = FakeRetriever({"raw": [C("x"), C("a")], "rw": [C("a"), C("y")]})
    msgs = await _run(ctx, FakePlanner(rewrite="rw"), retr, mode="fuse")
    assert retr.asked == ["raw", "rw"]
    assert msgs[-1]["content"].index("text a") < msgs[-1]["content"].index("text x")  # in both lists: first


def test_fuse_single_list_is_unchanged():
    assert [c.chunk_id for c in fuse([[C("a"), C("b")]], 1)] == ["a"]


def test_quarry_hit_maps_figures():
    hit = {"chunk_id": 7, "document_id": "d1", "content": "Insert the card.", "heading": "Cards",
           "meta": {"filename": "m.pdf", "figures": [{"n": 3, "description": "chip up", "url": "/v1/documents/d1/figures/3"}]}}
    c = _chunk(hit)
    assert c.text == "Cards\n\nInsert the card." and c.source == "m.pdf"
    assert c.figures == [{"id": "q-d1-3", "description": "chip up", "url": "/v1/documents/d1/figures/3"}]


async def test_raw_mode_skips_the_rewrite():
    ctx = LLMContext(messages=[{"role": "user", "content": "what does E4 mean"}])
    retr = FakeRetriever({"what does E4 mean": [C("a")]})
    await _run(ctx, FakePlanner(rewrite="never used"), retr, mode="raw")
    assert retr.asked == ["what does E4 mean"]


async def test_rewrite_plus_turn_keeps_the_callers_words():
    ctx = LLMContext(messages=[{"role": "user", "content": "how often should i clean them"}])
    retr = FakeRetriever({"filter cleaning how often should i clean them": [C("a")]})
    await _run(ctx, FakePlanner(rewrite="filter cleaning"), retr, mode="rewrite+turn")
    assert retr.asked == ["filter cleaning how often should i clean them"]


async def test_lookup_event_carries_the_callers_words_and_the_bare_rewrite():
    ctx = LLMContext(messages=[{"role": "user", "content": "how often should i clean them"}])
    events = []
    proc = KnowledgePrefetch(FakePlanner(rewrite="filter cleaning"),
                             FakeRetriever({"filter cleaning how often should i clean them": [C("a")]}),
                             k=3, budget_ms=500, rewrite_mode="rewrite+turn", report=events.append)
    await run_test(proc, frames_to_send=[LLMContextFrame(ctx)])
    assert events[-1]["heard"] == "how often should i clean them"
    assert events[-1]["rewrite"] == "filter cleaning"
    assert events[-1]["queries"] == ["filter cleaning how often should i clean them"]


def test_rewrite_input_matches_training_format():
    from duet.knowledge.planner import rewrite_input
    turns = [{"role": "assistant", "content": f"a{i}"} if i % 2 else {"role": "user", "content": f"u{i}"} for i in range(8)]
    assert rewrite_input(turns) == "rewrite: " + "\n".join(
        f"{'User' if t['role'] == 'user' else 'Assistant'}: {t['content']}" for t in turns[-6:])


def test_trim_repeats_cuts_a_decoding_loop():
    from duet.knowledge.planner import trim_repeats
    assert trim_repeats("max pipe length for the unit max pipe length for the unit") == "max pipe length for the unit"
    assert trim_repeats("reset wifi module on indoor unit") == "reset wifi module on indoor unit"


class CountingPlanner(FakePlanner):
    def __init__(self):
        super().__init__()
        self.warmed = 0

    def warm(self):
        self.warmed += 1


class WarmRetriever(FakeRetriever):
    async def search(self, q, k, *, thorough=False):
        self.asked.append(q)
        return []


async def test_caller_starting_to_speak_warms_planner_and_retriever():
    from pipecat.frames.frames import UserStartedSpeakingFrame
    planner, retriever = CountingPlanner(), WarmRetriever({})
    proc = KnowledgePrefetch(planner, retriever, k=3, budget_ms=500, rewrite_mode="rewrite")
    await run_test(proc, frames_to_send=[UserStartedSpeakingFrame()], expected_down_frames=None)
    await asyncio.sleep(0.05)
    assert planner.warmed == 1 and retriever.asked == ["warm up"]


@pytest.mark.parametrize("spoken, written", [
    ("My AC is flashing an e six error code.", "My AC is flashing an E6 error code."),
    ("it says E 6", "it says E6"),
    ("code f-twelve then h three", "code F12 then H3"),
    ("a one time fix, I see one light", "a one time fix, I see one light"),   # words, not codes
    ("order four four seven one nine nine zero two", "order four four seven one nine nine zero two"),
    ("model b 2 4 0", "model b 2 4 0"),   # a longer number is not a short code: left alone
    ("So it's fourteen minutes", "So it's fourteen minutes"),   # real call: was "it'S14"
    ("On o four", "On o four"),                                 # "o" reads as zero, not a code
])
def test_spoken_codes_are_written_like_the_kb(spoken, written):
    assert written_codes(spoken) == written


def test_conversation_writes_spoken_codes():
    assert conversation([{"role": "user", "content": "it shows e six"}])[0]["content"] == "it shows E6"


@pytest.mark.parametrize("spoken, written", [
    ("my order number is four four seven one nine nine zero two", "my order number is 44719902"),
    ("call me on five double five, oh three one, four four nine eight", "call me on 5550314498"),
    ("account fifteen o six two six", "account 150626"),
    ("order 4471 9902", "order 4471 9902"),               # already written: grouping kept
    ("I have two or three units", "I have two or three units"),
    ("it shows e six", "it shows E6"),
])
def test_read_out_numbers_are_written_as_digits(spoken, written):
    assert written_form(spoken) == written


TURNS = [{"role": "assistant", "content": "What's your order number?"},
         {"role": "user", "content": "44719902, installed last week"}]


@pytest.mark.parametrize("query, kept", [
    ("order 4741909 installed last week", "order installed last week, 44719902"),   # the live call's mangling
    ("order 4471990 installed", "order installed, 44719902"),                         # cut short: not a whole number
    ("order 44719902 installed", "order 44719902 installed"),
    ("installation last week", "installation last week, 44719902"),                   # lost: appended
])
def test_rewrites_keep_numbers_exactly(query, kept):
    assert keep_numbers(query, TURNS) == kept


def test_a_number_partly_spelled_out_by_the_rewriter_is_still_checked():
    turns = [{"role": "user", "content": "it's ticket 527"}]
    assert keep_numbers("ticket 527 six six", turns) == "ticket, 527"   # "52766" dropped, 527 restored


def test_lookup_event_carries_each_hits_similarity():
    from duet.knowledge.prefetch import lookup_event
    from duet.knowledge.quarry import _chunk
    hit = {"chunk_id": 7, "document_id": "d", "content": "Load the roll", "heading": "Paper",
           "meta": {"filename": "guide.pdf"}, "similarity": 0.83}
    ev = lookup_event("used", {}, 120, chunks=[_chunk(hit), _chunk({**hit, "similarity": None})])
    assert [h["similarity"] for h in ev["hits"]] == [0.83, None]


class FakeRelevance:
    def __init__(self, fail=False):
        self.fail, self.seen = fail, None

    def score(self, messages, texts):
        if self.fail:
            raise RuntimeError("boom")
        self.seen = messages
        return [0.9 - 0.4 * i for i in range(len(texts))]


async def _run_reported(relevance):
    import asyncio
    ctx = LLMContext(messages=[{"role": "assistant", "content": "Press menu."},
                               {"role": "user", "content": "what does E4 mean"}])
    reports = []
    proc = KnowledgePrefetch(FakePlanner(rewrite="e4"), FakeRetriever({"e4": [C("a"), C("b")]}), k=3, budget_ms=500,
                             rewrite_mode="rewrite", report=reports.append, relevance=relevance)
    await run_test(proc, frames_to_send=[LLMContextFrame(ctx)])
    for _ in range(50):
        if reports:
            break
        await asyncio.sleep(0.01)
    return ctx, reports


async def test_hits_are_scored_for_the_page_without_changing_what_the_agent_reads():
    relevance = FakeRelevance()
    ctx, reports = await _run_reported(relevance)
    assert [h["relevance"] for h in reports[0]["hits"]] == [0.9, 0.5]
    assert relevance.seen[-1]["content"] == "what does E4 mean"
    knowledge = [m["content"] for m in ctx.get_messages() if m["content"].startswith(KNOWLEDGE_TAG)]
    assert len(knowledge) == 1 and "relevance" not in knowledge[0]


async def test_a_relevance_failure_still_reports_the_lookup():
    _, reports = await _run_reported(FakeRelevance(fail=True))
    assert reports[0]["outcome"] == "used" and "relevance" not in reports[0]["hits"][0]


def test_relevance_input_is_the_agent_turn_then_the_callers():
    from duet.knowledge.relevance import relevance_input
    msgs = [{"role": "assistant", "content": "Press menu."}, {"role": "user", "content": "done, what next"}]
    assert relevance_input(msgs) == "done, what next | agent: Press menu."
    assert relevance_input([{"role": "user", "content": "hi"}]) == "hi"
