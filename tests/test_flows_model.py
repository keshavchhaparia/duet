"""A model that fails, stalls or goes quiet (duet/flows/model.py): what is tried next, when it gives up, and
that no request is left open. No network: a scripted "provider" says what each request does."""

import asyncio

import pytest

from duet.flows import model
from duet.flows.conversation import FlowConversation
from duet.flows.flow_config import load_flow, resolve
from duet.flows.model import WORKING, ModelFailed, guarded, openai_stream, reply_stream

AGENT = "bright_smile_dental_mm"
STALL, FAIL = object(), RuntimeError("503")


class Provider:
    """Each request plays the next script: pieces to yield, STALL to hang, a number of seconds to wait, an
    exception to raise. ``closed`` counts the requests that ended."""

    def __init__(self, *scripts):
        self.scripts, self.asked, self.closed = list(scripts), [], 0

    def __call__(self, name: str):
        self.asked.append(name)
        script = self.scripts.pop(0)

        async def gen():
            try:
                for step in script:
                    if step is STALL:
                        await asyncio.Event().wait()
                    if isinstance(step, float):
                        await asyncio.sleep(step)
                        continue
                    if isinstance(step, Exception):
                        raise step
                    yield step
            finally:
                self.closed += 1
        return gen()


@pytest.fixture(autouse=True)
def short_limits(monkeypatch):
    monkeypatch.setattr(model, "PATIENCE_S", 0.05)


async def collect(items) -> list:
    return [i async for i in items]


# ---- what is tried, and when it stops -------------------------------------------------------------

@pytest.mark.parametrize("bad", [[FAIL], []], ids=["refused", "empty"])
async def test_a_refusal_moves_on_at_once_to_the_same_model_then_the_next(bad, monkeypatch):
    monkeypatch.setattr(model, "PATIENCE_S", 60)
    provider, told = Provider(bad, bad, ["hel", "lo"]), []
    assert await collect(guarded(provider, ["main", "backup"], on_event=told.append)) == ["hel", "lo"]
    assert provider.asked == ["main", "main", "backup"] and provider.closed == 3
    assert [(e["type"], e["model"], e["next"]) for e in told] == [
        ("model_failed", "main", "main"), ("model_failed", "main", "backup")]


# ---- a slow request is joined by a second, not replaced ------------------------------------------------

async def test_a_slow_first_request_still_counts_after_the_second_started():
    """Seen live: gpt-4.1 took more than 4 s twice in a row, each request thrown away just before it answered."""
    provider, told = Provider([0.08, "slow", " but", " whole"], [STALL]), []
    assert await collect(guarded(provider, ["main"], on_event=told.append)) == ["slow", " but", " whole"]
    assert provider.asked == ["main", "main"] and provider.closed == 2
    assert told == [{"type": "model_slow", "model": "main", "next": "main"}]


async def test_the_second_request_can_win_and_the_first_is_closed_before_a_word_is_heard():
    provider = Provider([0.1, "first"], ["sec", 0.03, "ond"])
    stream = guarded(provider, ["main"])
    assert await anext(stream) == "sec" and provider.closed == 1
    await asyncio.sleep(0.1)   # the first would have answered by now
    assert await collect(stream) == ["ond"] and provider.closed == 2


async def test_two_answers_at_the_same_moment_are_never_mixed():
    ready = asyncio.Event()

    def open_(name):
        number = next(numbers)

        async def gen():
            await ready.wait()
            yield f"{number}a"
            yield f"{number}b"
        return gen()
    numbers = iter("12")
    asyncio.get_running_loop().call_later(0.08, ready.set)
    assert await collect(guarded(open_, ["main"])) == ["1a", "1b"]


async def test_a_slow_turn_costs_one_extra_request_and_it_goes_to_the_backup():
    provider = Provider([STALL], ["from the backup"], ["never"])
    assert await collect(guarded(provider, ["main", "backup"])) == ["from the backup"]
    assert provider.asked == ["main", "backup"] and provider.closed == 2


async def test_when_both_stay_silent_the_turn_is_lost_and_both_are_closed():
    provider, started = Provider([STALL], [STALL]), asyncio.get_running_loop().time()
    with pytest.raises(ModelFailed) as e:
        await collect(guarded(provider, ["main"]))
    waited = asyncio.get_running_loop().time() - started
    assert not e.value.spoken and provider.asked == ["main", "main"] and provider.closed == 2
    assert 0.2 <= waited < 0.4   # four times the patience in all


@pytest.mark.parametrize("scripts", [([0.07, FAIL], [0.05, "ok"]), ([0.1, "ok"], [FAIL])], ids=["first", "second"])
async def test_one_failing_while_the_other_runs_leaves_the_other_to_answer(scripts):
    provider, told = Provider(*scripts), []
    assert await collect(guarded(provider, ["main"], on_event=told.append)) == ["ok"]
    assert provider.asked == ["main", "main"] and provider.closed == 2
    assert [e["type"] for e in told] == ["model_slow", "model_failed"] and told[-1]["next"] == "main"


async def test_when_both_fail_while_both_run_the_turn_is_lost_at_once():
    provider = Provider([0.07, FAIL], [0.03, FAIL])
    with pytest.raises(ModelFailed) as e:
        await asyncio.wait_for(collect(guarded(provider, ["main"])), 0.15)
    assert not e.value.spoken and provider.closed == 2


async def test_a_first_request_writing_a_tool_call_is_not_joined_by_a_second():
    provider = Provider([*[0.03, WORKING] * 4, "the call"])
    assert await collect(guarded(provider, ["main"])) == ["the call"] and provider.asked == ["main"]


async def test_a_slow_first_request_that_starts_a_tool_call_keeps_the_turn_alive():
    """Its call comes later than two silent requests would have been waited for."""
    provider = Provider([0.07, *[WORKING, 0.04] * 6, "the call"], [STALL])
    assert await collect(guarded(provider, ["main"])) == ["the call"] and provider.closed == 2


async def test_cutting_in_while_two_requests_run_closes_both():
    provider, told = Provider([STALL], [STALL]), []
    task = asyncio.create_task(collect(guarded(provider, ["main"], on_event=told.append)))
    await asyncio.sleep(0.08)
    assert len(provider.asked) == 2 and provider.closed == 0
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert provider.closed == 2 and [e["type"] for e in told] == ["model_slow"]


async def test_when_every_model_fails_it_says_so_and_nothing_was_spoken():
    provider = Provider([FAIL], [FAIL], [STALL])
    with pytest.raises(ModelFailed) as e:
        await collect(guarded(provider, ["main", "backup"]))
    assert not e.value.spoken and provider.closed == 3


@pytest.mark.parametrize("bad", [FAIL, STALL], ids=["broke off", "went quiet"])
async def test_after_the_first_item_nothing_is_started_again(bad):
    provider, heard = Provider(["hel", bad], ["hello"]), []
    with pytest.raises(ModelFailed) as e:
        async for item in guarded(provider, ["main", "backup"]):
            heard.append(item)
    assert e.value.spoken and heard == ["hel"] and provider.asked == ["main"] and provider.closed == 1


async def test_a_listener_that_is_slow_is_not_a_model_that_is_silent():
    heard = []
    async for item in guarded(Provider(["a", "b"]), ["main"]):
        await asyncio.sleep(0.1)   # longer than the gap allowed between items
        heard.append(item)
    assert heard == ["a", "b"]


async def test_a_model_still_writing_a_tool_call_is_not_silent():
    """Seen live: a tool call is handed over whole, so its arguments looked like silence and were cut off."""
    async def writing(_):
        for _ in range(6):                      # longer in all than either limit, never quiet for as long as one
            await asyncio.sleep(0.02)
            yield WORKING
        yield "the call"
    assert await collect(guarded(writing, ["m"])) == ["the call"]


async def test_a_model_that_stalls_in_a_tool_call_gets_its_second_try():
    provider = Provider([WORKING, STALL], ["the call"])
    assert await collect(guarded(provider, ["m"])) == ["the call"] and provider.closed == 2


async def test_a_cancelled_turn_is_not_a_failure_and_its_request_is_closed():
    provider, told = Provider([STALL], ["never"]), []
    task = asyncio.create_task(collect(guarded(provider, ["main", "backup"], on_event=told.append)))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert provider.asked == ["main"] and provider.closed == 1 and told == []


async def test_an_abandoned_stream_is_closed():
    provider = Provider(["a", "b"])
    stream = guarded(provider, ["main"])
    assert await anext(stream) == "a"
    await stream.aclose()
    assert provider.closed == 1


# ---- the Responses API ---------------------------------------------------------------------------

class Responses:
    """The OpenAI client's Responses API: events in, with whether the response was closed."""

    def __init__(self, *events):
        self.events, self.responses, self.closed = events, self, False

    def with_options(self, **options):
        self.options = options
        return self

    async def create(self, **kwargs):
        api = self

        class Response:
            async def __aiter__(self):
                for e in api.events:
                    yield e

            async def close(self):
                api.closed = True
        return Response()


def _event(kind: str, **fields):
    return type("Event", (), {"type": kind, **fields})()


@pytest.mark.parametrize("kind", ["response.failed", "error"])
async def test_a_failure_reported_inside_the_stream_is_a_failure(kind):
    """The API can accept a request and then report that it failed, as an event. Ignored, it read as a reply
    that simply ended, half said."""
    api = Responses(_event("response.output_text.delta", delta="Hel"), _event(kind))
    with pytest.raises(RuntimeError):
        await collect(openai_stream(api)("system", [], "gpt-4.1"))
    assert api.closed


async def test_a_reply_ends_with_its_text_and_the_rest_is_read_with_nobody_waiting():
    """The closing event came 1.3 s after the text on live calls, and the question code asks waited for it."""
    closing = asyncio.Event()

    class Slow(Responses):
        async def create(self, **kwargs):
            api = self

            class Response:
                async def __aiter__(self):
                    yield _event("response.output_text.delta", delta="Hi.")
                    yield _event("response.output_text.done")
                    await closing.wait()
                    yield _event("response.completed", response=_event("", usage="usage"))
                    api.whole = True

                async def close(self):
                    api.closed = True
            return Response()
    api = Slow()
    assert await asyncio.wait_for(collect(openai_stream(api)("system", [], "gpt-4.1")), 1) == ["Hi."] and not api.closed
    closing.set()
    await asyncio.sleep(0.01)
    assert api.whole and api.closed   # read to its end, so its connection can be used again
    used = []
    assert await collect(openai_stream(Slow(), on_usage=used.append)("system", [], "gpt-4.1")) == ["Hi."] and used == ["usage"]


async def test_a_reply_that_pauses_is_not_given_up_before_a_lost_turn_would_be():
    assert await collect(guarded(Provider(["All", 0.1, " set"]), ["main"])) == ["All", " set"]
    with pytest.raises(ModelFailed) as e:
        await collect(guarded(Provider(["All", STALL]), ["main"]))
    assert e.value.spoken


async def test_a_model_that_thinks_first_gets_longer(monkeypatch):
    monkeypatch.setattr(model, "client", lambda: Responses())
    asked = []

    def slow(client, options):
        def stream(system, messages, name):
            asked.append(name)

            async def gen():
                await asyncio.sleep(0.12)   # longer than the patience, shorter than a thinking model's
                yield "ok"
            return gen()
        return stream
    monkeypatch.setattr(model, "openai_stream", slow)
    efforts = {"gpt-5.4": {"reasoning": {"effort": "medium"}}, "gpt-5.4-mini": {"reasoning": {"effort": "none"}}}
    stream = reply_stream(options=lambda m: efforts.get(m, {}))
    for name in ("gpt-5.4", "gpt-5.4-mini", "gpt-4.1"):
        assert await collect(stream("", [], name)) == ["ok"]
    assert asked == ["gpt-5.4", "gpt-5.4-mini", "gpt-5.4-mini", "gpt-4.1", "gpt-4.1"]


async def test_the_backup_is_the_second_model_and_never_its_own_backup(monkeypatch):
    seen = []

    async def spy(open_, models, **kwargs):
        seen.append(models)
        yield "ok"
    monkeypatch.setattr(model, "guarded", spy)
    monkeypatch.setattr(model, "BACKUP_MODEL", "backup")
    for name in ("main", "backup"):
        await collect(model.guarded_reply(None, name, lambda m: {}, None))
    assert seen == [["main", "backup"], ["backup"]]


# ---- the conversation after a turn that failed ------------------------------------------------------

async def test_a_rewound_conversation_is_as_it_was_and_the_turn_can_be_repeated():
    """All of it is undone but the page and screen, and what its tools changed outside. This tool only looks
    something up; a tool that changes something is in test_tool_runs.py."""
    import copy
    replies = ["[go get_name] Sure. Your full name?",
               "[set caller_name=Maria Gonzalez; go lookup_patient] Thanks, Maria.", FAIL,
               "[set caller_name=Maria Gonzalez; go lookup_patient] Thanks, Maria.", "[] Found you. Which visit?"]

    def stream(system, messages, name):
        reply = replies.pop(0)

        async def gen():
            if reply is FAIL:
                raise ModelFailed("down", spoken=False)
            yield reply
        return gen()

    async def tool(t, args):
        return {"patient": {"found": "yes"}}

    conv = FlowConversation(load_flow(resolve(AGENT)), "chat", stream=stream, tool=tool)
    await collect(conv.start())
    await collect(conv.send("book a cleaning"))
    before = copy.deepcopy(conv.snapshot())
    with pytest.raises(ModelFailed):
        await collect(conv.send("Maria Gonzalez"))   # the name was noted and looked up, then the reply failed
    conv.see({"path": "/visits", "title": "Visits", "elements": []})   # what they have open now is not undone
    conv.rewind(before)
    after = conv.snapshot()
    assert after.pop("page")["path"] == "/visits" and before.pop("page") is None
    assert after == before
    assert "Which visit?" in "".join(await collect(conv.send("Maria Gonzalez")))
    assert conv.state.node == "ask_visit"


async def test_an_opening_that_failed_leaves_the_call_on_its_first_step():
    """There is nothing before the opening to go back to: the person speaks next, and that needs a step."""
    def stream(system, messages, name):
        async def gen():
            raise ModelFailed("down", spoken=False)
            yield
        return gen()
    flow = load_flow(resolve(AGENT))
    flow["nodes"][0]["instruction"] = {"type": "prompt", "text": "Greet them."}   # not a set line: a model request
    conv = FlowConversation(flow, "voice", stream=stream)
    before = conv.snapshot()
    with pytest.raises(ModelFailed):
        await collect(conv.start())
    conv.rewind(before)
    assert conv.state.node == flow["start_node_id"]


def test_an_agent_can_say_the_lost_line_in_its_own_words():
    raw = {**load_flow(resolve(AGENT)), "rules": {"lost_turn": "Perdón, no le oí. ¿Me lo repite?"}}
    assert model.lost_line(load_flow(raw)) == "Perdón, no le oí. ¿Me lo repite?"
    assert model.lost_line(load_flow(resolve(AGENT))) == model.lost_line({}) == model.LOST_LINE


# ---- when a reply is over (whole_items) ------------------------------------------------------------------

class Slowly:
    """A response whose events come after the given waits (seconds)."""

    def __init__(self, *events):
        self.events, self.read, self.closed = events, [], False

    async def __aiter__(self):
        for wait, kind in self.events:
            await asyncio.sleep(wait)
            self.read.append(kind)
            yield _event(kind)

    async def close(self):
        self.closed = True


ADDED, ITEM, DELTA, CLOSING = ("response.output_item.added", "response.output_item.done", "response.output_text.delta", "response.completed")


async def test_a_reply_is_over_when_nothing_follows_a_finished_item(monkeypatch):
    """The closing event came a second after the last item in 9 of 9 live requests, the next item within 10 ms."""
    monkeypatch.setattr(model, "QUIET_S", .02)
    resp = Slowly((0, ADDED), (0, ITEM), (0, ADDED), (0, ITEM), (.1, CLOSING))
    assert [e.type async for e in model.whole_items(resp)] == [ADDED, ITEM, ADDED, ITEM]
    assert not resp.closed, "the rest is read first, so the connection can be used again"
    await asyncio.sleep(.15)
    assert resp.closed and resp.read[-1] == CLOSING


async def test_silence_inside_an_item_is_not_the_end(monkeypatch):
    monkeypatch.setattr(model, "QUIET_S", .02)
    resp = Slowly((0, ADDED), (.06, DELTA), (.06, ITEM), (0, CLOSING))
    assert [e.type async for e in model.whole_items(resp)] == [ADDED, DELTA, ITEM, CLOSING] and resp.closed


async def test_an_item_that_comes_after_all_is_told_of(monkeypatch):
    monkeypatch.setattr(model, "QUIET_S", .02)
    warned = []
    monkeypatch.setattr(model.logger, "warning", warned.append)
    resp = Slowly((0, ADDED), (0, ITEM), (.06, ADDED), (0, ITEM))
    assert [e.type async for e in model.whole_items(resp)] == [ADDED, ITEM]
    await asyncio.sleep(.1)
    assert len(warned) == 1 and resp.closed


async def test_a_reply_nobody_reads_on_is_closed():
    resp = Slowly((0, ADDED), (5, ITEM))

    async def read():
        async for _ in model.whole_items(resp):
            pass
    task = asyncio.ensure_future(read())
    await asyncio.sleep(.02)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert resp.closed
