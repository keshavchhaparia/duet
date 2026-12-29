"""HTTP and WebSocket surface.

    GET  /                  redirects to /flows-builder: agents and knowledge bases
An agent is a flow or a prompt agent (duet/flows/): both run as voice, chat and voice with a page.

    GET  /                  redirects to /flows-builder: agents and knowledge bases
    GET  /call              voice test page (?flow=<id>, or ?agent=<id>: both a flow agent)
    GET  /chat              redirects to /flows-chat, keeping ?agent=<id>
    GET  /flows-chat        a chat with a flow agent over AG-UI (duet/flows/chat_api.py)
    GET  /join              companion page for a voice call (enter the code)
    POST /api/offer         WebRTC offer for a new call (?flow=<id> or ?agent=<id>; neither: DUET_FLOW_AGENT,
                            else the first flow agent that takes calls; PATCH: ICE candidates)
    POST /api/join          {code} -> {token}
    WS   /companion/ws      ?token=  live events in both directions (a call's page)
    GET  /demo              a simulated call for recording: an AI caller phones a flow agent
    GET  /api/sim/scenarios the scenarios a simulated caller can play
    WS   /sim/ws            ?agent=<flow id>&scenario=  runs one simulated call; streams its audio and live events
    POST /api/photo         a photo from the page (multipart: token, file, caption)
    GET  /api/photo/{id}    ?token=  a photo already sent, for a reloaded page
    GET  /flows-builder     the flow builder: agents, knowledge bases; draw, edit, version and test flows (web/builder/)
    GET  /demo-dashboard/.. a made-up product's dashboard with the website embed on it (web/demo-dashboard/)
    /api/embed/config       the website embed's settings by site key (duet/flows/embed.py; sites in duet/flows/sites.py)
    /api/conversations/...  conversation history (duet/history_api.py)
    /api/flows/knowledge/...  knowledge bases in Quarry (duet/flows/knowledge_api.py)
    /api/flows/builder/...  the flow builder's API (duet/flows/builder_api.py), its test suite
                            (duet/flows/suite_api.py), and its build assistant under
                            /api/flows/builder/assistant (duet/flows/assistant/api.py)
    /api/demo/...           fake business endpoints for demo tools (duet/demo_tools.py)

One process, one worker: a call's state lives in memory here. A web chat's is in the database (chat_store.py).
"""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pydantic import BaseModel

from pipecat.transports.smallwebrtc.request_handler import (
    SmallWebRTCPatchRequest,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)

from duet import demo_tools, history_api, logs
from duet.auth import BasicAuth
from duet.config import ROOT, load_settings
from duet.flows import builder_api as flows_builder_api
from duet.flows import suite_api as flows_suite_api
from duet.flows.assistant import api as flows_assistant_api
from duet.flows import knowledge_api as flows_knowledge_api
from duet.flows import chat_api as flows_chat_api
from duet.flows import embed as flows_embed
from duet.flows.voice import call as flows_voice
from duet.history import History, connect
from duet.knowledge.planner import QueryPlanner
from duet.knowledge.quarry import QuarryRetriever
from duet.knowledge.quarry_admin import QuarryAdmin
from duet.pairing import JoinRefused, PairingCodes
from duet.runtime import Runtime
from duet.sessions import SessionRegistry
from duet.simulation.call import simulate
from duet.simulation.scenarios import load_scenarios

load_dotenv(ROOT / ".env", override=True)
WEB = ROOT / "web"
REQUIRED_KEYS = ("OPENAI_API_KEY", "DEEPGRAM_API_KEY", "CARTESIA_API_KEY")


class JoinBody(BaseModel):
    code: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    missing = [k for k in REQUIRED_KEYS if not os.getenv(k)]
    if missing:
        raise RuntimeError(f"missing env vars: {missing} (see .env.example)")
    settings = load_settings()
    logs.configure(settings.tool_log_data)
    db = connect(settings.db_path)
    history = History(db, settings.chat_left_after_min)
    if closed := history.end_unfinished():
        logger.info(f"[HISTORY] closed {closed} conversations left open by the last run")
    flows_chat_api.keep_in(db, settings.chat_keep_days, history)
    retrievers: dict[str, QuarryRetriever] = {}

    def retriever_for(kb_id: str | None) -> QuarryRetriever | None:
        """One Quarry client per knowledge base, kept for the server's life."""
        if not (kb_id and settings.quarry_url):
            return None
        if kb_id not in retrievers:
            retrievers[kb_id] = QuarryRetriever(settings.quarry_url, settings.quarry_token, kb_id,
                                                settings.quarry_timeout_s)
        return retrievers[kb_id]

    quarry_http = (httpx.AsyncClient(base_url=settings.quarry_url.rstrip("/"), timeout=30,
                                     headers={"Authorization": f"Bearer {settings.quarry_token}"})
                   if settings.quarry_url else None)
    planner = None
    if settings.kb_prefetch and settings.quarry_url:
        planner = QueryPlanner(settings.kb_models_dir, threshold=settings.kb_gate_threshold,
                               threads=settings.kb_planner_threads,
                               max_tokens=settings.kb_rewrite_max_tokens,
                               rewriter=settings.kb_rewriter, gate=settings.kb_gate_model)
        await warm_up(planner)
    codes = PairingCodes(length=settings.code_length, ttl_s=settings.code_ttl_s,
                         max_failures=settings.join_max_failures, failure_window_s=settings.join_failure_window_s)
    registry = SessionRegistry(settings, codes)
    app.state.settings = settings
    app.state.history = history
    app.state.quarry_admin = (QuarryAdmin(quarry_http, index_config=settings.kb_index_config, poll_s=1.0,
                                          parse_wait_s=settings.kb_parse_wait_s) if quarry_http else None)
    app.state.runtime = Runtime(registry=registry, planner=planner, retriever_for=retriever_for, settings=settings,
                                history=history)
    app.state.registry = registry
    app.state.webrtc = SmallWebRTCRequestHandler()
    app.state.conversations = set()
    logger.info(f"[DUET] knowledge={'quarry' if settings.quarry_url else 'off (no DUET_QUARRY_URL)'} "
                f"prefetch={'on' if planner else 'off'} "
                f"page link={settings.join_url}")
    yield
    await app.state.webrtc.close()
    for client in [quarry_http, *retrievers.values()]:
        if client is not None:
            await client.aclose()
    db.close()


async def warm_up(planner) -> None:
    """The first inference of each model is several times slower than the rest; pay it at boot,
    not inside the first caller's turn."""
    convo = [{"role": "assistant", "content": "How can I help?"},
             {"role": "user", "content": "my unit shows an error code and is dripping water"}]
    for _ in range(3):
        plan = await asyncio.to_thread(planner.gate, convo)
        await asyncio.to_thread(planner.rewrite, plan)


def _keep(coro) -> None:
    task = asyncio.create_task(coro)
    app.state.conversations.add(task)
    task.add_done_callback(app.state.conversations.discard)


class RevalidatedStatic(StaticFiles):
    """Static files the browser re-checks on every load (cheap: the ETag usually answers 304).

    Without a Cache-Control header browsers guess a lifetime and keep serving an old
    builder modules after an update, mixed with whatever else they did re-fetch.
    """

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def _page(name: str) -> FileResponse:
    """An HTML page, re-checked on every load like the static files it loads."""
    return FileResponse(WEB / name, headers={"Cache-Control": "no-cache"})


app = FastAPI(lifespan=lifespan)
app.add_middleware(BasicAuth, credentials=load_settings().basic_auth, local_paths=load_settings().tool_local_paths)
app.mount("/static", RevalidatedStatic(directory=WEB), name="static")
app.include_router(history_api.router)
app.include_router(demo_tools.router)
app.include_router(flows_chat_api.router)
app.include_router(flows_builder_api.router)
app.include_router(flows_suite_api.router)
app.include_router(flows_assistant_api.router)
app.include_router(flows_knowledge_api.router)
app.include_router(flows_embed.router)
app.include_router(flows_embed.builder_router)


@app.get("/")
async def home():
    """Everything is a flow: the builder's Agents page is the front door."""
    return RedirectResponse("/flows-builder")


@app.get("/call")
async def voice_page():
    return _page("voice.html")


@app.get("/chat")
async def chat_page(request: Request):
    """The flow chat replaced the companion page's chat mode; old links keep working."""
    query = f"?{request.url.query}" if request.url.query else ""
    return RedirectResponse(f"/flows-chat{query}")


@app.get("/flows-chat")
async def flows_chat_page():
    return _page("flows-chat.html")


@app.get("/flows-builder")
async def flows_builder_page():
    return _page("builder/index.html")


@app.get("/demo-dashboard")
@app.get("/demo-dashboard/{route:path}")
async def demo_dashboard_page(route: str = ""):
    # A single-page app: every route is the same page, so a reload on /demo-dashboard/projects works.
    return _page("demo-dashboard/index.html")


@app.get("/join")
async def companion_page():
    return _page("companion.html")


def _flow(flow_id: str) -> dict:
    """A flow agent that takes calls (duet/flows/voice)."""
    try:
        return flows_voice.load_voice_flow(flow_id)
    except LookupError:
        raise HTTPException(404, "flow agent not found")
    except ValueError as e:
        raise HTTPException(409, str(e))


def _chosen_flow(flow: str | None, agent: str | None) -> dict:
    """``?flow=`` or ``?agent=`` (both name a flow agent), else the default flow agent for calls."""
    flow_id = flow or agent or flows_voice.default_flow_id()
    if not flow_id:
        raise HTTPException(404, "no flow agent takes voice calls")
    return _flow(flow_id)


@app.post("/api/offer")
async def offer(request: SmallWebRTCRequest, agent: str | None = None, flow: str | None = None, watch: bool = False):
    chosen = _chosen_flow(flow, agent)

    async def start(connection):
        _keep(flows_voice.run_flow_call(connection, chosen, app.state.runtime, watched=watch))

    return await app.state.webrtc.handle_web_request(request=request, webrtc_connection_callback=start)


@app.patch("/api/offer")
async def ice_candidate(request: SmallWebRTCPatchRequest):
    await app.state.webrtc.handle_patch_request(request)
    return {"status": "success"}


@app.post("/api/join")
async def join(body: JoinBody, request: Request):
    client = request.client.host if request.client else "unknown"
    try:
        call_id, token = app.state.registry.join(body.code, client)
    except JoinRefused as e:
        raise HTTPException(403, str(e))
    session = app.state.registry.get(call_id)
    if session is None:
        return {"token": token, "agent": ""}
    return {"token": token, "agent": session.flow.name if session.flow else ""}


@app.websocket("/companion/ws")
async def companion_ws(ws: WebSocket, token: str):
    session = app.state.registry.by_token(token)
    await ws.accept()  # accept first: a close before accept reaches the browser as 1006, not our code
    if session is None:
        await ws.close(code=4404, reason="call not found or ended")
        return
    first_page = not session.hub.connected
    await session.hub.attach(ws)
    if first_page:
        await session.page_attached()
    try:
        while True:
            msg = await ws.receive_json()
            text = str(msg.get("text", "")).strip()
            if msg.get("type") in ("text", "choice") and text:
                await session.page_text(text, via=msg["type"])
            elif msg.get("type") == "page" and session.flow is not None:
                # the website page the caller has open (an embedded agent): checked and trimmed by the flow
                session.flow.see(msg.get("page"))
            elif msg.get("type") == "event" and session.flow is not None and str(msg.get("name") or "").strip():
                values = msg.get("values") if isinstance(msg.get("values"), dict) else {}
                await session.page_event(str(msg["name"]), values)
            elif msg.get("type") == "action" and session.flow is not None:
                # a flow agent's component (an A2UI user action): checked against what this call showed
                drawn, values, why = session.flow.accept(msg.get("action"))
                if drawn is not None:
                    await session.hub.send({"type": "surfaces", "items": [drawn], **({"refused": why} if why else {})})
                if values is not None:
                    await session.page_submit(values)
    except WebSocketDisconnect:
        pass
    finally:
        session.hub.detach(ws)
        if app.state.registry.get(session.call_id):
            await session.page_detached()


@app.get("/demo")
async def demo_page():
    return _page("demo.html")


@app.get("/api/sim/scenarios")
async def sim_scenarios():
    return [s.model_dump() for s in load_scenarios(app.state.settings.scenarios_dir).values()]


@app.websocket("/sim/ws")
async def sim_ws(ws: WebSocket, scenario: str, agent: str | None = None):
    """One simulated call per connection; closing the page hangs it up."""
    await ws.accept()
    chosen = load_scenarios(app.state.settings.scenarios_dir).get(scenario)
    try:
        flow = _chosen_flow(None, agent)
    except HTTPException:
        flow = None
    if chosen is None or flow is None:
        await ws.close(code=4404, reason="unknown scenario, or no flow agent that takes calls")
        return
    outbox: asyncio.Queue = asyncio.Queue()

    async def deliver():
        while True:
            item = await outbox.get()
            await (ws.send_bytes(item) if isinstance(item, bytes) else ws.send_json(item))

    async def listen():  # the page sends nothing; this only notices it leaving
        while True:
            await ws.receive()

    call = asyncio.create_task(simulate(flow, chosen, app.state.runtime, outbox.put_nowait))
    tasks = [call, asyncio.create_task(deliver()), asyncio.create_task(listen())]
    try:
        await asyncio.wait([call, tasks[2]], return_when=asyncio.FIRST_COMPLETED)  # the call ends, or the page left
        if call.done() and call.exception():
            logger.warning(f"[SIM] call failed: {call.exception()!r}")
        while call.done() and not outbox.empty() and not tasks[1].done():  # let "ended" reach the page
            await asyncio.sleep(0.05)
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        try:
            await ws.close()
        except RuntimeError:
            pass


@app.post("/api/photo")
async def photo(token: str = Form(...), file: UploadFile = File(...), caption: str = Form("")):
    session = app.state.registry.by_token(token)
    if session is None:
        raise HTTPException(404, "call not found or ended")
    data = await file.read(app.state.settings.photo_max_mb * 1024 * 1024 + 1)
    if len(data) > app.state.settings.photo_max_mb * 1024 * 1024:
        raise HTTPException(413, "photo too large")
    try:
        photo_id = await session.page_photo(data, caption.strip())
    except OSError:
        raise HTTPException(415, "not an image")
    return {"photo_id": photo_id}


@app.get("/api/photo/{photo_id}")
async def photo_get(photo_id: str, token: str):
    session = app.state.registry.by_token(token)
    jpeg = session.photos.get(photo_id) if session else None
    if jpeg is None:
        raise HTTPException(404)
    return Response(jpeg, media_type="image/jpeg")


def main():
    import uvicorn

    settings = load_settings()
    uvicorn.run("duet.server:app", host=settings.host, port=settings.port, workers=1)


if __name__ == "__main__":
    main()
