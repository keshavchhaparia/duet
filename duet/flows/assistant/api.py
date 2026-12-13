"""The build assistant's routes, under the builder's API (the drawer is web/builder/assistant_panel.js).

    GET  /api/flows/builder/assistant/status                 {available, model, hint}
    GET  /api/flows/builder/assistant/sessions?agent=<id>    that agent's sessions, newest first; with no agent,
                                                             the agents page's sessions (whatever agent they opened)
    POST /api/flows/builder/assistant/sessions               {agent_id}, {new: {id, name}}, or {home: true} for
                                                             one on the agents page with no agent open -> {session}
    GET  /api/flows/builder/assistant/sessions/{sid}         base, draft, proposed changes, touched nodes, busy
    POST /api/flows/builder/assistant/sessions/{sid}/turns   {text, screen?} -> {started}; runs in the background
    GET  /api/flows/builder/assistant/sessions/{sid}/events  server-sent events from ?after=<seq> (reconnect-safe);
                                                             ?follow=false returns those so far and ends
    POST /api/flows/builder/assistant/sessions/{sid}/stop    stop the running turn
    POST /api/flows/builder/assistant/sessions/{sid}/discard drop the draft's unsaved changes

Events (each {seq, t, type, ...}): user {text}, text {delta}, tool {name, args}, tool_result {name, preview},
status {text}, agent {agent_id, name, is_new} (the session moved to that agent), draft {changes, touched, errors}, simulated {passed, total}, ui {action: focus, nodes, note},
applied {agent_id, created, version, undo_to, changes, touched}, not_applied {errors}, discarded, done,
error {text}. Undo of an applied change is the builder's own revert to ``undo_to``.

The routes use the builder's store (``builder_api.get_store``), so a test that overrides it covers both.
Without the optional dependencies everything but a turn works, and the status says how to enable it.
"""

from __future__ import annotations

import json
import os

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from duet.flows.builder_api import get_store
from duet.flows.flow_config import ID_RE
from duet.flows.store import AgentStore

from . import INSTALL_HINT, available
from .config import AssistantConfig
from .service import AssistantService, Refused
from .session import Session

router = APIRouter(prefix="/api/flows/builder/assistant", tags=["flows-assistant"])
# Provider prefix -> the key its client reads from the environment.
PROVIDER_KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}

_service: AssistantService | None = None


def get_service() -> AssistantService:
    """The process's service, made on first use from the environment. Tests override this."""
    global _service
    if _service is None:
        _service = AssistantService(AssistantConfig.from_env())
    return _service


def _status(service: AssistantService) -> dict:
    model = service.config.model
    hint = ""
    if service.custom_runner:   # a runner given in code (tests) needs no packages and no key
        return {"available": True, "model": model, "hint": ""}
    if not available():
        hint = INSTALL_HINT
    else:
        key = PROVIDER_KEYS.get(model.split(":", 1)[0])
        if key and not os.getenv(key):
            hint = f"The build assistant needs {key} in the environment (its model is {model})."
    return {"available": not hint, "model": model, "hint": hint}


def _session(service: AssistantService, sid: str) -> Session:
    s = service.sessions.get(sid)
    if s is None:
        raise HTTPException(404, "no such assistant session")
    return s


async def _body(request: Request) -> dict:
    try:
        body = await request.json()
    except ValueError:
        raise HTTPException(400, "the body must be JSON")
    if not isinstance(body, dict):
        raise HTTPException(400, "the body must be a JSON object")
    return body


@router.get("/status")
async def status(service: AssistantService = Depends(get_service)):
    return _status(service)


@router.get("/sessions")
async def list_sessions(agent: str = "", service: AssistantService = Depends(get_service)):
    return {"sessions": service.sessions.for_agent(agent) if agent else service.sessions.for_home()}


@router.post("/sessions")
async def new_session(request: Request, store: AgentStore = Depends(get_store),
                      service: AssistantService = Depends(get_service)):
    body = await _body(request)
    if body.get("home") is True:
        return {"session": service.start(store).id}
    new = body.get("new")
    agent_id = str((new.get("id") if isinstance(new, dict) else body.get("agent_id")) or "")
    if not ID_RE.match(agent_id):
        raise HTTPException(400, "give agent_id, new: {id, name} with a lower_snake_case id, or home: true")
    try:
        s = service.start(store, agent_id, new if isinstance(new, dict) else None)
    except Refused as e:
        raise HTTPException(409 if new else 404, str(e))
    return {"session": s.id}


@router.get("/sessions/{sid}")
async def review(sid: str, service: AssistantService = Depends(get_service)):
    return _session(service, sid).review()


@router.post("/sessions/{sid}/turns")
async def turn(sid: str, request: Request, store: AgentStore = Depends(get_store),
               service: AssistantService = Depends(get_service)):
    s = _session(service, sid)
    state = _status(service)
    if not state["available"]:
        raise HTTPException(503, state["hint"])
    body = await _body(request)
    screen = body.get("screen") if isinstance(body.get("screen"), dict) else None
    try:
        service.turn(store, s, str(body.get("text") or ""), screen)
    except Refused as e:
        raise HTTPException(409, str(e))
    return {"started": True}


@router.post("/sessions/{sid}/stop")
async def stop(sid: str, service: AssistantService = Depends(get_service)):
    return {"stopped": service.stop(_session(service, sid))}


@router.post("/sessions/{sid}/discard")
async def discard(sid: str, service: AssistantService = Depends(get_service)):
    try:
        service.discard(_session(service, sid))
    except Refused as e:
        raise HTTPException(409, str(e))
    return {"discarded": True}


@router.get("/sessions/{sid}/events")
async def events(sid: str, request: Request, after: int = -1, follow: bool = True,
                 service: AssistantService = Depends(get_service)):
    """The session's events after ``after``; with follow=false, only those already there, then the end."""
    s = _session(service, sid)

    async def stream():
        seq = after
        while not await request.is_disconnected():
            for e in s.events[seq + 1:]:
                seq = e["seq"]
                yield f"id: {seq}\ndata: {json.dumps(e)}\n\n"
            if not follow:
                return
            await s.wait(seq, service.config.keepalive_s)
            if len(s.events) <= seq + 1:
                yield ": keepalive\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")
