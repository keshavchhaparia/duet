"""The flow engine's knowledge lookup on Duet's own search: hits from Duet's retrievers, the planner's
gate and rewrite, the per-turn budget, and failures that never break a turn."""
import asyncio
from types import SimpleNamespace

from duet.flows.kb_search import DuetSearcher, KbSearch, Knowledge, for_flow
from duet.knowledge.chunking import Chunk


class FakeRetriever:
    def __init__(self, delay=0.0, fail=False):
        self.delay, self.fail, self.queries = delay, fail, []

    async def search(self, query, k):
        self.queries.append(query)
        await asyncio.sleep(self.delay)
        if self.fail:
            raise RuntimeError("search is down")
        return [Chunk(chunk_id="1", source="faq.md", heading="Hours", text="Hours\n\nOpen 9 to 5.", similarity=0.8)]


class FakePlanner:
    def __init__(self, need=True):
        self.need = need

    def gate(self, messages):
        return SimpleNamespace(need_kb=self.need, gate_prob=0.9 if self.need else 0.1,
                               raw=messages[-1]["content"], timings_ms={"gate": 1.0})

    def rewrite(self, plan):
        return "opening hours"


class FakeState:
    def __init__(self):
        self.found, self.lookup_failed = [], False

    def quarry_kbs(self):
        return ["kb1"]


def _lookup(retriever, planner, budget_ms=400):
    return KbSearch(DuetSearcher(lambda kb: retriever), planner, k=5, budget_ms=budget_ms)


async def test_hits_come_from_duets_retriever_with_the_rewrite_and_the_callers_words():
    retriever, state = FakeRetriever(), FakeState()
    found = await _lookup(retriever, FakePlanner()).look_up(state, [{"role": "user", "content": "when do you open"}])
    assert found.outcome == "used"
    assert retriever.queries == ["opening hours when do you open"]
    assert state.found[0]["content"].endswith("Open 9 to 5.") and state.found[0]["source"] == "faq.md"


async def test_the_gate_can_skip_a_turn():
    state = FakeState()
    found = await _lookup(FakeRetriever(), FakePlanner(need=False)).look_up(state, [{"role": "user", "content": "ok"}])
    assert found.outcome == "skipped" and state.found == []


async def test_a_slow_or_broken_search_never_holds_up_the_turn():
    msgs = [{"role": "user", "content": "when do you open"}]
    slow = await _lookup(FakeRetriever(delay=0.2), None, budget_ms=20).look_up(FakeState(), msgs)
    broken = await _lookup(FakeRetriever(fail=True), None).look_up(FakeState(), msgs)
    assert (slow.outcome, broken.outcome) == ("over_budget", "failed")


async def test_a_failed_search_clears_the_last_turns_pieces_and_says_so():
    """Stale pieces would answer the wrong question, and with nothing said the model filled in steps itself."""
    state = FakeState()
    await _lookup(FakeRetriever(), None).look_up(state, [{"role": "user", "content": "when do you open"}])
    assert state.found and not state.lookup_failed
    await _lookup(FakeRetriever(fail=True), None).look_up(state, [{"role": "user", "content": "how do I refund"}])
    assert state.found == [] and state.lookup_failed


def test_the_prompt_says_when_the_search_failed():
    from duet.flows.flow_config import AGENTS_DIR, load_flow
    from duet.flows.graph import CallState, knowledge_text
    st = CallState(load_flow(AGENTS_DIR / "tillwave_terminal_support.json"), channel="chat")
    st.settle("support", walk=False)
    assert "nothing found yet" in knowledge_text(st)
    st.lookup_failed = True
    assert "could not run" in knowledge_text(st) and "nothing found yet" not in knowledge_text(st)


async def test_the_same_words_are_looked_up_once():
    lookup, state = _lookup(FakeRetriever(), None), FakeState()
    msgs = [{"role": "user", "content": "when do you open"}]
    assert (await lookup.look_up(state, msgs)).outcome == "used"
    assert await lookup.look_up(state, msgs) is None


def test_an_agent_gets_a_lookup_only_when_one_of_its_bases_is_searched():
    shared = Knowledge(DuetSearcher(lambda kb: FakeRetriever()), None, 5, 400)
    text = {"id": "t", "title": "", "text": "Open 9 to 5."}
    linked = {"id": "q", "title": "", "text": "", "quarry_kb_id": "kb-1"}
    both = {"id": "b", "title": "", "text": "Open 9 to 5.", "quarry_kb_id": "kb-2"}
    assert for_flow({"id": "a", "knowledge_lookup": "search", "knowledge_bases": [text]}, shared) is None
    assert for_flow({"id": "a", "knowledge_lookup": "whole", "knowledge_bases": [both]}, shared) is None
    assert isinstance(for_flow({"id": "a", "knowledge_lookup": "whole", "knowledge_bases": [text, linked]}, shared), KbSearch)
    assert isinstance(for_flow({"id": "a", "knowledge_lookup": "search", "knowledge_bases": [both]}, shared), KbSearch)


def test_a_reply_that_may_move_into_a_knowledge_step_already_has_that_knowledge():
    # The dental agent keeps its clinic knowledge on the global clinic_faq step only. "Are you open
    # weekends?" asked in greet is answered by the same model request that moves the call there, so
    # greet's prompt must already carry it (whole text, not only Quarry lookups).
    from duet.flows.flow_config import load_flow, resolve
    from duet.flows.graph import CallState, knowledge_text
    flow = load_flow(resolve("bright_smile_dental_mm"))
    st = CallState(flow, node="greet", channel="chat")
    assert st.kb_ids() == [] and st.reply_kb_ids() == ["clinic_info"]
    assert "## " in knowledge_text(st) and "Saturday" in knowledge_text(st)


def test_a_failed_system_call_is_shown_as_a_failure_not_a_result():
    # Seen in the test suite: after a 503 the dental agent was routed to day_full ("{{preferred_day}} is
    # fully booked") and said so, or said "I've got you down". The prompt must say plainly nothing came back.
    from duet.flows.flow_config import load_flow, resolve
    from duet.flows.graph import CallState, system_prompt
    flow = load_flow(resolve("bright_smile_dental_mm"))
    st = CallState(flow, node="day_full", channel="chat")
    st.tool_results.append({"tool": "check_slots", "args": {}, "result": {"error": "HTTPStatusError: 503"}})
    prompt = system_prompt(st)
    assert "check_slots: FAILED, the system did not answer" in prompt
    assert "# The last system call failed\n" + flow["rules"]["tool_failed"] in prompt
    st.tool_results.append({"tool": "check_slots", "args": {}, "result": {"slots": ["10:00"]}})
    assert "# The last system call failed" not in system_prompt(st)   # a later success clears it
