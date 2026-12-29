"""The model request behind a reply, and what happens when it is slow or fails.

A person waiting for an answer hears a slow or failed request as silence, so a reply is never left to the
HTTP client's own patience (a minute, and four retries). One number says when a request is slow,
DUET_MODEL_PATIENCE_S (3 s): hosted models answered a short request in about 0.8 s, 1.2-1.5 s at the 95th
percentile (README, "Measured results"), so at 3 s something is probably wrong with it.

Probably, not certainly: requests given up at 4 s, twice in a row, lost whole turns to a model that was only
slow. So ``guarded`` never drops a request for being slow:

* Nothing after the patience: a second request joins the first, and whichever hands something over first is the
  reply. The other is closed before any of the reply is heard, so two replies are never mixed. This happens once
  a turn and costs one extra request, on slow turns only.
* An error, or an answer with nothing in it, moves on at once: the same model once more, then the next one. While
  another request is still running, that one is the next.
* Nothing from either for three times the patience more (12 s in all) and the turn is lost.
* Once something was heard nothing is started again, so giving up early gains nothing: a reply that then stops has
  broken off only after as long, three times the patience.

A model with a reasoning effort writes nothing while it thinks, so it is slow only at six times the patience, and
the second request gets as long. The next model is DUET_MODEL_BACKUP, none by default: a flow's wording is tested
on its own model, so the owner picks the stand-in. With one, it is also the request that joins a slow one.

When nothing is left it raises ``ModelFailed``, and the shell (chat_api.py, voice/brain.py) puts the conversation
back as it was before the turn and says the agent's ``rules.lost_turn`` (DUET_MODEL_LOST_LINE by default).
A cancelled turn (the caller cut in) is not a failure: it passes straight through. However a turn ends, every
request it made is closed.
"""

from __future__ import annotations

import asyncio
from typing import AsyncIterator, Callable, TypeVar

from loguru import logger

from .common import client, env

PATIENCE_S = float(env("DUET_MODEL_PATIENCE_S", "3"))
QUIET_S = float(env("DUET_MODEL_QUIET_MS", "200")) / 1000   # nothing this long after a finished item: the reply is over
LOST_AFTER = 3   # times the patience, once nothing more can be asked for: the turn is lost
BACKUP_MODEL = env("DUET_MODEL_BACKUP", "")
LOST_LINE = env("DUET_MODEL_LOST_LINE", "Sorry, I lost that. Could you say it again?")


Stream = Callable[[str, list[dict], str], AsyncIterator[str]]  # (system, messages, model) -> text deltas
T = TypeVar("T")


def lost_line(agent: dict) -> str:
    """What an agent says when no model answered: its own ``rules.lost_turn``, else DUET_MODEL_LOST_LINE."""
    return (agent.get("rules") or {}).get("lost_turn") or LOST_LINE


# An item that says "still writing something that cannot be handed over yet", such as a tool call's arguments. It
# shows the model is alive, so it is not slow, but nothing was heard, so another request may still give the reply.
WORKING = object()


class ModelFailed(Exception):
    """No model gave a whole reply. ``spoken``: it broke off after its first item, so part may have been heard."""

    def __init__(self, message: str, *, spoken: bool):
        super().__init__(message)
        self.spoken = spoken


async def guarded(open_: Callable[[str], AsyncIterator[T]], models: list[str], *, thinks: bool = False,
                  on_event: Callable[[dict], None] = lambda e: None) -> AsyncIterator[T]:
    """One reply, from ``open_(model)`` of the first of ``models`` that gives one (module docstring), without
    ``WORKING``. ``on_event`` hears {type: "model_slow", model, next} when a second request joins, and
    {type: "model_failed", model, error, next: the model now relied on, or None} for each failure."""
    reply, item = await _first_to_answer(open_, models, thinks, on_event)
    try:
        while item is not END:
            if item is not WORKING:
                yield item
            try:
                async with asyncio.timeout(LOST_AFTER * PATIENCE_S):
                    item = await reply.next()
            except Exception as exc:
                _tell_failed(on_event, reply.model, exc, None)
                raise ModelFailed(f"{reply.model} broke off ({type(exc).__name__})", spoken=True) from exc
    finally:
        await close(reply.items)


END = object()  # the reply is complete


class _Request:
    def __init__(self, open_: Callable[[str], AsyncIterator[T]], model: str):
        self.open, self.model, self.items = open_, model, None

    async def next(self) -> T:
        if self.items is None:
            self.items = self.open(self.model)
        return await anext(self.items, END)


async def _first_to_answer(open_, models: list[str], thinks: bool, on_event) -> tuple[_Request, T]:
    """The request that first handed something over, with what it was. Every other one is closed."""
    clock = asyncio.get_running_loop().time
    slow_after = PATIENCE_S * 6 if thinks else PATIENCE_S
    left = list(models)                         # who to ask next: the first model again, then the others
    waiting: dict[asyncio.Task, _Request] = {}  # each running request, by the task that waits for its next item
    made: list[_Request] = []
    winner = None

    def ask(model: str) -> None:
        made.append(_Request(open_, model))
        waiting[asyncio.ensure_future(made[-1].next())] = made[-1]

    ask(models[0])
    heard_from = clock()  # when a request last started or showed it was working
    try:
        while True:
            limit = slow_after if left else max(slow_after, LOST_AFTER * PATIENCE_S)
            done, _ = await asyncio.wait(waiting, timeout=max(0, heard_from + limit - clock()),
                                         return_when=asyncio.FIRST_COMPLETED)
            if not done and not left:
                asked = ", ".join(r.model for r in waiting.values())
                _tell_failed(on_event, asked, TimeoutError(), None)
                raise ModelFailed(f"no reply from {asked} (TimeoutError)", spoken=False)
            if not done:
                slow, joining = next(iter(waiting.values())).model, left[-1]
                logger.warning(f"[MODEL] {slow} is slow; asking {joining} too")
                on_event({"type": "model_slow", "model": slow, "next": joining})
                left.clear()
                ask(joining)
                heard_from = clock()
            for task in [t for t in waiting if t in done]:  # the earlier request first, when both have answered
                request = waiting.pop(task)
                try:
                    item = task.result()
                    if item is END:
                        raise RuntimeError("the model answered with nothing")
                except Exception as exc:
                    others = [r.model for r in waiting.values()]
                    following = next(iter(others or left), None)
                    _tell_failed(on_event, request.model, exc, following)
                    if following is None:
                        raise ModelFailed(f"no reply from {request.model} ({type(exc).__name__})", spoken=False) from exc
                    if not others:
                        ask(left.pop(0))
                        heard_from = clock()
                    continue
                if item is not WORKING:
                    winner = request
                    return request, item
                waiting[asyncio.ensure_future(request.next())] = request
                heard_from, slow_after = clock(), PATIENCE_S  # it has done its thinking
    finally:
        for task in waiting:
            task.cancel()
        await asyncio.gather(*waiting, return_exceptions=True)
        for request in made:
            if request is not winner:
                await close(request.items)


def _tell_failed(on_event: Callable[[dict], None], model: str, exc: Exception, following: str | None) -> None:
    error = type(exc).__name__  # not its text: a provider's error can quote the request
    logger.warning(f"[MODEL] {model} failed ({error}); next: {following}")
    on_event({"type": "model_failed", "model": model, "error": error, "next": following})


async def close(stream) -> None:
    """End a stream early, or make sure an ended one is closed. Never raises."""
    aclose = getattr(stream, "aclose", None)
    if aclose:
        try:
            await aclose()
        except Exception:
            pass


def reply_stream(options: Callable[[str], dict] = lambda model: {},
                 on_event: Callable[[dict], None] = lambda e: None) -> Stream:
    """The stream a conversation's replies come from: the OpenAI Responses API, guarded. ``options``: extra
    request options for a model (flow_config.llm_options)."""
    requests = openai_stream(reply_client(), options=options)

    def stream(system: str, messages: list[dict], model: str) -> AsyncIterator[str]:
        return guarded_reply(lambda name: requests(system, messages, name), model, options, on_event)
    return stream


def reply_client():
    """The client a reply is asked for with. With a backup, a refused request moves on at once. Without one there is
    nowhere to go, so the client's own retries wait out a rate limit, still inside the turn's patience."""
    return client().with_options(max_retries=0) if BACKUP_MODEL else client()


def guarded_reply(open_: Callable[[str], AsyncIterator[T]], model: str, options: Callable[[str], dict],
                  on_event: Callable[[dict], None]) -> AsyncIterator[T]:
    """``guarded`` for a reply, by either kind of agent: the backup model after the agent's own, and more patience
    with a model that thinks."""
    models = [model] + ([BACKUP_MODEL] if BACKUP_MODEL not in ("", model) else [])
    thinks = options(model).get("reasoning", {}).get("effort", "none") != "none"
    return guarded(open_, models, thinks=thinks, on_event=on_event)


# The Responses API refuses a request with no input, and an agent that speaks first with a prompt (not a set
# line) opens with no turns yet. This note stands in for them; it is sent, never stored in the history.
OPENING_INPUT = [{"role": "developer", "content": "The conversation has just started. Open it."}]


def openai_stream(client, extra_body: dict | None = None,
                  options: Callable[[str], dict] = lambda model: {},
                  on_usage: Callable[[object], None] | None = None) -> Stream:
    """A ``Stream`` over the OpenAI Responses API, as it is: no limits, no second try (``reply_stream`` adds
    them). The live bot and its speculation must send identical requests (same ``extra_body``), or a speculated
    reply is not the same answer. ``on_usage`` gets each finished request's token usage (input, cached, output).

    The reply ends with its text. The event that closes the request came over a second later on live calls, and code
    that speaks after the model waited for it. Only ``on_usage`` needs that event, so only with it is it waited for."""
    def stream(system: str, messages: list[dict], model: str) -> AsyncIterator[str]:
        async def gen():
            turns = [_responses_message(m) for m in messages
                     if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
            resp = await client.responses.create(
                model=model, instructions=system, stream=True, extra_body=extra_body or {}, **options(model),
                input=turns or OPENING_INPUT)
            events, reading = aiter(resp), True
            try:
                async for ev in events:
                    if ev.type == "response.output_text.delta" and ev.delta:
                        yield ev.delta
                    elif ev.type == "response.output_text.done" and on_usage is None:
                        reading = False
                        _read_out(events, resp)
                        return
                    elif ev.type == "response.completed" and on_usage is not None:
                        on_usage(ev.response.usage)
                    elif ev.type in ("response.failed", "error"):  # accepted, then failed: not a short reply
                        raise RuntimeError(f"the model reported {ev.type}")
            finally:
                if reading:
                    await resp.close()
        return gen()
    return stream


async def whole_items(resp) -> AsyncIterator:
    """The events of a reply that may hold words and several tool calls, until it is over. Only the closing event says
    so, and it came a second after the last item in 9 of 9 live requests, while a next item began within 10 ms. So a
    reply is over when nothing follows a finished item for ``QUIET_S``. What still comes is read without anyone waiting."""
    events, between, reading = aiter(resp), False, True
    coming = None
    try:
        while True:
            coming = asyncio.ensure_future(anext(events, None))
            if between and not (await asyncio.wait({coming}, timeout=QUIET_S))[0]:
                reading = False
                _read_out(events, resp, coming)
                return
            ev = await coming
            if ev is None:
                return
            between = ev.type == "response.output_item.done"
            yield ev
    finally:
        if reading:
            if coming and not coming.done():
                coming.cancel()
                await asyncio.gather(coming, return_exceptions=True)
            await resp.close()


_unread: set[asyncio.Task] = set()   # kept, or a task nobody holds may be collected before it ends


def _read_out(events: AsyncIterator, resp, coming: asyncio.Future | None = None) -> None:
    """Read what follows a reply without anyone waiting. Closed unread, its connection could not be used again, and the
    next turn would begin by opening a new one. ``coming``: the next event, when it was already asked for."""
    def look(ev) -> None:
        if ev is not None and ev.type == "response.output_item.added":
            logger.warning("[MODEL] more came after the reply was taken as over, and is not used")

    async def rest() -> None:
        try:
            async with asyncio.timeout(LOST_AFTER * PATIENCE_S):
                if coming is not None:
                    look(await coming)
                async for ev in events:
                    look(ev)
        except Exception as exc:   # the reply is whole: this is about the connection only
            logger.debug(f"[MODEL] after the reply: {type(exc).__name__}")
        finally:
            await resp.close()
    task = asyncio.ensure_future(rest())
    _unread.add(task)
    task.add_done_callback(_unread.discard)


def _responses_message(m: dict) -> dict:
    """One history message as Responses API input: plain text, or the text and its photos as parts."""
    if not m.get("images"):
        return {"role": m["role"], "content": m["content"]}
    return {"role": m["role"], "content": [{"type": "input_text", "text": m["content"]},
                                           *({"type": "input_image", "image_url": url} for url in m["images"])]}
