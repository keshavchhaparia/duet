"""The test suite's API, for the builder's Tests area (web/builder/tests_*.js). All under /api/flows/builder.

    GET    /suite/options                         kinds, modes, persona traits, weights, limits
    GET    /suite/personas                        {personas}
    PUT    /suite/personas/{id}                   save one (400 {errors})
    DELETE /suite/personas/{id}
    GET    /agents/{id}/suite/sets                {sets}: [{id, name, kind, cases, version, updated_at}]
    POST   /agents/{id}/suite/sets                {name, cases, kind?, description?} -> {id, version}
    GET    /suite/sets/{set}                      the set with its cases
    PUT    /suite/sets/{set}                      {name, cases, description?, note?}: a new version
    DELETE /suite/sets/{set}
    GET    /suite/sets/{set}/versions             {versions}, newest first
    POST   /suite/sets/{set}/revert/{v}           save that version again as the newest
    POST   /agents/{id}/suite/check               {cases} -> {cases (normalized), errors}
    POST   /agents/{id}/suite/generate            {kinds, per_kind?, set_id?, gaps?} -> {cases}: drafts with errors and
                                                  warnings, unsaved; gaps: aim only at what set_id does not cover
    GET    /suite/sets/{set}/coverage             what the set aims at: {items: [{id, kind, label, by}], totals}
    GET    /suite/runs/{run}/coverage             the same for what a run's conversations reached
    POST   /agents/{id}/suite/play                {mode, tool_overrides?, start_values?} -> a conversation where a
                                                  person plays the caller: {id, transcript, path, values, tools,
                                                  screen, surfaces, ended, ...}, the agent's opening already said;
                                                  surfaces: every component shown, as A2UI activities, each with
                                                  the index of the agent message it follows
    GET    /suite/play/{play}                     the conversation so far
    POST   /suite/play/{play}                     {text}, {values} (picked on screen, by field) or {action} (an A2UI
                                                  action from a drawn surface) -> the conversation
    POST   /suite/play/{play}/run                 the same over AG-UI, for Talk's CopilotKit chat window: an AG-UI
                                                  RunAgentInput (threadId: the play) -> text/event-stream. A run with
                                                  nothing new is the window connecting: MESSAGES_SNAPSHOT of the
                                                  conversation so far (the opening included) and STATE_SNAPSHOT. A run
                                                  with a typed message or forwardedProps.a2uiAction streams the reply
                                                  (TEXT_MESSAGE_*), then STATE_SNAPSHOT {node, values, path, ended,
                                                  said: how many turns the person took} and an ACTIVITY_SNAPSHOT per
                                                  surface; a refused turn is RUN_ERROR.
    POST   /suite/play/{play}/case                {note?, set_id?} -> {case}: a draft case that replays it, unsaved
    POST   /agents/{id}/suite/call-case           {transcript, note?, set_id?} -> {case}: the same, from a real voice
                                           call made in the builder (its transcript only)
    GET    /agents/{id}/suite/failure-modes       {failure_modes}
    PUT    /agents/{id}/suite/failure-modes       {failure_modes}
    POST   /agents/{id}/suite/runs                {sets?, personas?, modes?, runs?, tag?} -> {run_id, total}
    GET    /agents/{id}/suite/runs                {runs}, newest first
    GET    /suite/runs/{run}                      status, progress, scores, rows without transcripts
    GET    /suite/runs/{run}/conversations/{seq}  one conversation in full
    POST   /suite/runs/{run}/stop
    GET    /suite/compare?a=&b=                   two runs: deltas and flips

Every call goes through ``suite.library.Suite``; a problem a person can fix is 400 {errors}. Runs use the
agent's saved version, so the page saves first.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
import asyncio
import json
import uuid

from ag_ui.core import (PROTOCOL_VERSION, ActivityMessage, ActivitySnapshotEvent, AssistantMessage,
                        MessagesSnapshotEvent, RunAgentInput, RunErrorEvent, RunFinishedEvent, RunStartedEvent,
                        StateSnapshotEvent, TextMessageContentEvent, TextMessageEndEvent, TextMessageStartEvent,
                        UserMessage)
from ag_ui.encoder import EventEncoder

from fastapi.responses import JSONResponse, StreamingResponse

from . import agui
from .flow_config import ID_RE
from .harness.persona import DEFAULT as TRAIT_DEFAULTS, TRAITS
from .harness.user import MODES
from .suite import GEN_KINDS, Suite, SuiteError, default_suite
from .suite.cases import KINDS
from .suite.store import UnknownSet

router = APIRouter(prefix="/api/flows/builder", tags=["flows-tests"])
MAX_PER_KIND = 12   # twist cases per kind one generate call may ask for (the longest twist list has 12)


def get_suite() -> Suite:
    """The process's suite. Tests override this."""
    return default_suite()


def _id(value: str) -> str:
    if not ID_RE.match(value):
        raise HTTPException(400, "ids are lower_snake_case")
    return value


async def _body(request: Request) -> dict:
    if not await request.body():
        return {}
    try:
        body = await request.json()
    except ValueError:
        raise HTTPException(400, "the body must be JSON")
    if not isinstance(body, dict):
        raise HTTPException(400, "the body must be a JSON object")
    return body


def refused(exc: SuiteError) -> JSONResponse:
    return JSONResponse({"errors": exc.errors}, 400)


@router.get("/suite/options")
async def options(suite: Suite = Depends(get_suite)):
    c = suite.config
    return {"kinds": list(KINDS), "generate_kinds": list(GEN_KINDS), "modes": list(MODES),
            "traits": {k: list(v) for k, v in TRAITS.items()}, "trait_defaults": TRAIT_DEFAULTS,
            "weights": dict(zip(("success", "watch_out_for", "expected_flow"), c.weights)),
            "pass_score": c.pass_score, "max_runs": c.max_runs, "max_conversations": c.max_conversations,
            "per_kind": c.gen_per_kind}


# ---- personas ------------------------------------------------------------------------------------

@router.get("/suite/personas")
async def personas(suite: Suite = Depends(get_suite)):
    return {"personas": suite.personas()}


@router.put("/suite/personas/{persona_id}")
async def save_persona(persona_id: str, request: Request, create: bool = False, suite: Suite = Depends(get_suite)):
    """``?create=true`` for a new persona: refused when the id is taken."""
    body = await _body(request)
    if "traits" in body and not isinstance(body["traits"], dict):
        return JSONResponse({"errors": ["traits must be an object of trait: value"]}, 400)
    try:
        return suite.save_persona({**body, "id": _id(persona_id)}, create=create)
    except SuiteError as exc:
        return refused(exc)


@router.delete("/suite/personas/{persona_id}")
async def delete_persona(persona_id: str, suite: Suite = Depends(get_suite)):
    if not suite.store.delete_persona(_id(persona_id)):
        raise HTTPException(404, "no such persona")
    return {"deleted": persona_id}


# ---- sets ------------------------------------------------------------------------------------------

@router.get("/agents/{agent_id}/suite/sets")
async def list_sets(agent_id: str, suite: Suite = Depends(get_suite)):
    try:
        return {"sets": suite.sets(_id(agent_id))}
    except SuiteError as exc:
        raise HTTPException(404, exc.errors[0])


@router.post("/agents/{agent_id}/suite/sets")
async def create_set(agent_id: str, request: Request, suite: Suite = Depends(get_suite)):
    b = await _body(request)
    try:
        return suite.save_set(_id(agent_id), str(b.get("name") or ""), list(b.get("cases") or []),
                              kind=str(b.get("kind") or "manual"), description=str(b.get("description") or ""),
                              note=str(b.get("note") or "created"))
    except SuiteError as exc:
        return refused(exc)


def _set(suite: Suite, set_id: str) -> dict:
    try:
        return suite.get_set(set_id)
    except SuiteError:
        raise HTTPException(404, "no such test set")


@router.get("/suite/sets/{set_id}")
async def get_set(set_id: str, suite: Suite = Depends(get_suite)):
    return _set(suite, set_id)


@router.put("/suite/sets/{set_id}")
async def update_set(set_id: str, request: Request, suite: Suite = Depends(get_suite)):
    current, b = _set(suite, set_id), await _body(request)
    cases = b["cases"] if "cases" in b else current["cases"]   # a rename alone keeps the cases
    if not isinstance(cases, list):
        return JSONResponse({"errors": ["cases must be a list"]}, 400)
    try:
        return suite.save_set(current["agent_id"], str(b.get("name") or current["name"]), cases,
                              kind=current.get("kind") or "manual",
                              description=str(b.get("description", current.get("description", ""))),
                              set_id=set_id, note=str(b.get("note") or "edited in the builder"))
    except SuiteError as exc:
        return refused(exc)


@router.delete("/suite/sets/{set_id}")
async def delete_set(set_id: str, suite: Suite = Depends(get_suite)):
    try:
        suite.store.delete_set(set_id)
    except UnknownSet:
        raise HTTPException(404, "no such test set")
    return {"deleted": set_id}


@router.get("/suite/sets/{set_id}/versions")
async def set_versions(set_id: str, suite: Suite = Depends(get_suite)):
    _set(suite, set_id)
    return {"versions": suite.store.set_versions(set_id)}


@router.get("/suite/sets/{set_id}/coverage")
async def set_coverage(set_id: str, suite: Suite = Depends(get_suite)):
    _set(suite, set_id)
    return suite.coverage(set_id)


@router.post("/suite/sets/{set_id}/revert/{version}")
async def revert_set(set_id: str, version: int, suite: Suite = Depends(get_suite)):
    _set(suite, set_id)
    try:
        return suite.revert_set(set_id, version)
    except SuiteError as exc:
        return refused(exc)


@router.post("/agents/{agent_id}/suite/check")
async def check_cases(agent_id: str, request: Request, suite: Suite = Depends(get_suite)):
    b = await _body(request)
    try:
        cases, errors = suite.check_cases(_id(agent_id), list(b.get("cases") or []))
    except SuiteError as exc:
        return refused(exc)
    return {"cases": cases, "errors": errors, "warnings": suite.warnings(agent_id, cases)}


@router.post("/agents/{agent_id}/suite/generate")
async def generate(agent_id: str, request: Request, suite: Suite = Depends(get_suite)):
    b = await _body(request)
    per_kind = b.get("per_kind")
    if per_kind is not None and not (isinstance(per_kind, int) and 1 <= per_kind <= MAX_PER_KIND):
        return JSONResponse({"errors": [f"per_kind must be a whole number from 1 to {MAX_PER_KIND}"]}, 400)
    if b.get("gaps") and not b.get("set_id"):
        return JSONResponse({"errors": ["gaps needs the set_id whose gaps to fill"]}, 400)
    try:
        return {"cases": await suite.generate_cases(_id(agent_id), list(b.get("kinds") or GEN_KINDS),
                                                    per_kind=per_kind, set_id=b.get("set_id") or None,
                                                    gaps=bool(b.get("gaps")))}
    except SuiteError as exc:
        return refused(exc)


@router.post("/agents/{agent_id}/suite/play")
async def play_start(agent_id: str, request: Request, suite: Suite = Depends(get_suite)):
    b = await _body(request)
    try:
        return await suite.play_start(_id(agent_id), str(b.get("mode") or "chat"), b.get("tool_overrides") or None,
                                      b.get("start_values") or None)
    except SuiteError as exc:
        return refused(exc)


def _play_id(value: str) -> str:
    if not value.isalnum():
        raise HTTPException(404, "no such conversation")
    return value


@router.get("/suite/play/{play_id}")
async def play_view(play_id: str, suite: Suite = Depends(get_suite)):
    try:
        return suite.play_view(_play_id(play_id))
    except SuiteError as exc:
        raise HTTPException(404, exc.errors[0])


def _action(body: dict) -> dict | None:
    return body.get("action") if isinstance(body.get("action"), dict) else None


@router.post("/suite/play/{play_id}")
async def play_say(play_id: str, request: Request, suite: Suite = Depends(get_suite)):
    b = await _body(request)
    try:
        suite.play_view(_play_id(play_id))
    except SuiteError as exc:
        raise HTTPException(404, exc.errors[0])
    values = b.get("values")
    try:
        return await suite.play_say(play_id, str(b.get("text") or ""), values if isinstance(values, dict) else None,
                                    action=_action(b))
    except SuiteError as exc:
        return refused(exc)


def _line_id(play_id: str, index: int) -> str:
    """A transcript line's message id, the same whether it arrives streamed or in a snapshot."""
    return f"{play_id}-{index}"


def _messages(view: dict) -> list:
    """The conversation as AG-UI messages: each line, and each surface after the agent message it came with."""
    after: dict[int, list[dict]] = {}
    for s in view["surfaces"]:
        after.setdefault(s["message"], []).append(s)
    out, agent_said = [], 0
    for i, line in enumerate(view["transcript"]):
        if line["role"] == "agent":
            out.append(AssistantMessage(id=_line_id(view["id"], i), content=line["text"]))
            out += [ActivityMessage(id=s["message_id"], activity_type=s["activity_type"], content=s["content"])
                    for s in after.get(agent_said, [])]
            agent_said += 1
        else:   # a pick on screen reads as what was picked, not the transcript's "(used on screen: ...)" note
            text = ", ".join(str(v) for v in line["used"].values()) if line.get("used") else line["text"]
            out.append(UserMessage(id=_line_id(view["id"], i), content=text))
    return out


def _state(view: dict) -> StateSnapshotEvent:
    said = sum(1 for line in view["transcript"] if line["role"] == "user")
    return StateSnapshotEvent(snapshot={**{k: view[k] for k in ("node", "values", "path", "ended")}, "said": said})


async def _play_events(suite: Suite, play_id: str, run: RunAgentInput):
    """One Talk run as AG-UI events (see the module docstring)."""
    text, action = agui.user_text(run), agui.user_action(run)
    if action is None and text is None:
        view = suite.play_view(play_id)
        yield MessagesSnapshotEvent(messages=_messages(view))
        yield _state(view)
        return
    queue: asyncio.Queue = asyncio.Queue()
    reply_id = _line_id(play_id, len(suite.play_view(play_id)["transcript"]) + 1)   # after the person's line

    async def turn():
        try:
            queue.put_nowait(("view", await suite.play_say(play_id, text or "", action=action,
                                                           on_piece=lambda p: queue.put_nowait(("piece", p)))))
        except SuiteError as exc:
            queue.put_nowait(("error", "; ".join(exc.errors)))
        except Exception as exc:  # the window must hear the turn ended, whatever went wrong
            queue.put_nowait(("error", f"the agent failed to reply: {exc!r}"))

    task = asyncio.create_task(turn())
    started = False
    try:
        while True:
            kind, item = await queue.get()
            if kind == "piece":
                if not started:
                    started = True
                    yield TextMessageStartEvent(message_id=reply_id, role="assistant")
                yield TextMessageContentEvent(message_id=reply_id, delta=item)
                continue
            if started:
                yield TextMessageEndEvent(message_id=reply_id)
            if kind == "error":
                raise SuiteError([item])
            yield _state(item)
            for s in item["surfaces"]:
                yield ActivitySnapshotEvent(message_id=s["message_id"], activity_type=s["activity_type"],
                                            content=s["content"], replace=True)
            return
    finally:
        if not task.done():
            task.cancel()


async def _play_run(suite: Suite, play_id: str, run: RunAgentInput):
    encoder = EventEncoder()
    run_id = run.run_id or uuid.uuid4().hex
    yield encoder.encode(RunStartedEvent(thread_id=play_id, run_id=run_id, protocol_version=PROTOCOL_VERSION))
    try:
        async for event in _play_events(suite, play_id, run):
            yield encoder.encode(event)
    except SuiteError as exc:
        yield encoder.encode(RunErrorEvent(message="; ".join(exc.errors), code="refused"))
        return
    yield encoder.encode(RunFinishedEvent(thread_id=play_id, run_id=run_id))


@router.post("/suite/play/{play_id}/run")
async def play_run(play_id: str, body: RunAgentInput, suite: Suite = Depends(get_suite)):
    """Talk's chat window: the played conversation over AG-UI."""
    if body.thread_id != play_id:
        raise HTTPException(400, "threadId must be the conversation's id")
    try:
        suite.play_view(_play_id(play_id))
    except SuiteError as exc:
        raise HTTPException(404, exc.errors[0])
    return StreamingResponse(_play_run(suite, play_id, body), media_type=EventEncoder().get_content_type(),
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/suite/play/{play_id}/case")
async def play_to_case(play_id: str, request: Request, suite: Suite = Depends(get_suite)):
    b = await _body(request)
    try:
        suite.play_view(_play_id(play_id))
    except SuiteError as exc:
        raise HTTPException(404, exc.errors[0])
    try:
        return {"case": await suite.play_to_case(play_id, str(b.get("note") or ""), b.get("set_id") or None)}
    except SuiteError as exc:
        return refused(exc)


@router.post("/agents/{agent_id}/suite/call-case")
async def call_to_case(agent_id: str, request: Request, suite: Suite = Depends(get_suite)):
    """A draft case from a real conversation: {transcript: [{role, text}], note, set_id}, and from a saved one also what
    the engine did in it ({mode, path, tools: [{tool, args, result}], values, ended})."""
    b = await _body(request)
    try:
        return {"case": await suite.call_to_case(_id(agent_id), b, str(b.get("note") or ""), b.get("set_id") or None)}
    except SuiteError as exc:
        return refused(exc)


@router.get("/agents/{agent_id}/suite/failure-modes")
async def failure_modes(agent_id: str, suite: Suite = Depends(get_suite)):
    return {"failure_modes": suite.failure_modes(_id(agent_id))}


@router.put("/agents/{agent_id}/suite/failure-modes")
async def save_failure_modes(agent_id: str, request: Request, suite: Suite = Depends(get_suite)):
    modes = (await _body(request)).get("failure_modes")
    if not isinstance(modes, list):
        return JSONResponse({"errors": ["failure_modes must be a list of sentences"]}, 400)
    return {"failure_modes": suite.save_failure_modes(_id(agent_id), modes)}


# ---- runs ----------------------------------------------------------------------------------------

@router.post("/agents/{agent_id}/suite/runs")
async def start_run(agent_id: str, request: Request, suite: Suite = Depends(get_suite)):
    b = await _body(request)
    runs = b.get("runs", 1)
    errors = [] if isinstance(runs, int) and not isinstance(runs, bool) else ["runs must be a whole number"]
    errors += [f"{k} must be a list of ids" for k in ("sets", "personas", "modes")
               if b.get(k) is not None and not isinstance(b[k], list)]
    if errors:
        return JSONResponse({"errors": errors}, 400)
    if not suite.agents.exists(_id(agent_id)):
        raise HTTPException(404, "no such agent")
    try:
        return suite.start_run(agent_id, b.get("sets") or None, b.get("personas") or None, b.get("modes") or None,
                               runs, str(b.get("tag") or ""))
    except SuiteError as exc:
        return refused(exc)


@router.get("/agents/{agent_id}/suite/runs")
async def list_runs(agent_id: str, suite: Suite = Depends(get_suite)):
    return {"runs": suite.runs(_id(agent_id))}


@router.get("/suite/runs/{run_id}")
async def run_summary(run_id: str, suite: Suite = Depends(get_suite)):
    try:
        return suite.run_summary(run_id)
    except SuiteError:
        raise HTTPException(404, "no such run")


@router.get("/suite/runs/{run_id}/coverage")
async def run_coverage(run_id: str, suite: Suite = Depends(get_suite)):
    try:
        return suite.run_coverage(run_id)
    except SuiteError:
        raise HTTPException(404, "no such run")


@router.get("/suite/runs/{run_id}/conversations/{seq}")
async def conversation(run_id: str, seq: int, suite: Suite = Depends(get_suite)):
    try:
        return suite.conversation(run_id, seq)
    except SuiteError:
        raise HTTPException(404, "no such conversation")


@router.post("/suite/runs/{run_id}/stop")
async def stop_run(run_id: str, suite: Suite = Depends(get_suite)):
    try:
        return {"stopped": suite.stop_run(run_id)}
    except SuiteError:
        raise HTTPException(404, "no such run")


@router.get("/suite/compare")
async def compare(a: str, b: str, suite: Suite = Depends(get_suite)):
    try:
        return suite.compare_runs(a, b)
    except SuiteError as exc:
        raise HTTPException(404, exc.errors[0])
