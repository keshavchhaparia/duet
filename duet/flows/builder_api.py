"""The flow builder's API: open, edit, validate, version and test flow agents (the page is web/builder/).

    GET  /api/flows/builder/agents                    [{id, name, channels, updated_at}]
    GET  /api/flows/builder/agents/{id}               the current document, as written (defaults not filled in)
    PUT  /api/flows/builder/agents/{id}?note=         validate, then save as a new version (400 {errors} if invalid)
    POST /api/flows/builder/validate                  {errors} for a draft, without saving
    POST /api/flows/builder/preview/{node}            a draft in -> {components: [{id, type, on, activity, notes}]}:
                                                      how that node's components look in a chat (A2UI), read-only
    GET  /api/flows/builder/agents/{id}/versions      [{id, saved_at, note, current}], newest first
    GET  /api/flows/builder/agents/{id}/versions/{v}  that version's document
    POST /api/flows/builder/agents/{id}/revert/{v}    save that version again, as a new version
    GET  /api/flows/builder/defaults                  every default an agent may leave out, and the choices the
                                                      editor offers (node types, operators, channels, components)
    GET  /api/flows/builder/schema                    the agent document's shape, in words (flow_config's docstring)
    POST /api/flows/builder/tools/test                {tool, args, use_mock?}: call a tool once, see its reply
    ANY  /api/flows/builder/mock/{name}               a canned reply from the mocks folder, for demo tools
    POST /api/flows/builder/agents/{id}/simulate      {mode, runs, tests}: run the saved agent's tests in the
                                                      background -> {job, total}
    GET  /api/flows/builder/simulate/{job}            {rows, summary, done, error?} so far

Every save goes through ``agents.errors`` (the one source of truth for what an agent may be) and is
kept as a version (store.py). Simulations run through builder_sim.py, an adapter over the harness package.
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import a2ui, agents, builder_sim, flow_config, prompt_config
from .flow_config import (CHANNELS, COMPONENT_TYPES, DEFAULTS, ID_RE, INPUT_COMPONENTS, NODE_LABELS,
                          NODE_TYPES, OPS, REASONING_EFFORTS, SHOWN_ON, UNARY_OPS, VAR_TYPES, ConfigError, with_defaults)
from .mocks import MOCKS_DIR, mock_tool
from .store import AgentStore, UnknownAgent, UnknownVersion, default_store
from .sites import default_sites
from .suite import default_suite
from .templates import UnknownTemplate, instantiate, list_templates
from .tools import URL_RULE, call_tool, valid_url

router = APIRouter(prefix="/api/flows/builder", tags=["flows-builder"])

# The models offered in the model field (any other name can still be typed).
MODELS = [m.strip() for m in os.getenv("DUET_FLOWS_MODELS", "gpt-6-luna,gpt-4.1,gpt-4.1-mini,gpt-5.4,gpt-5.4-mini").split(",")
          if m.strip()]
MAX_RUNS = int(os.getenv("DUET_FLOWS_SIM_MAX_RUNS", "5"))      # runs of each test one simulation may ask for
JOBS_KEPT = int(os.getenv("DUET_FLOWS_SIM_JOBS_KEPT", "50"))   # finished simulations kept for the page to read

# What simulations run on. Tests replace it with a scripted runner: no model calls.
run_tests = builder_sim.run_tests

jobs: dict[str, dict] = {}
_tasks: set[asyncio.Task] = set()   # running simulations, kept so they are not garbage collected


def get_store() -> AgentStore:
    """The server's store, opened on first use and seeded from the agents folder. Tests override this."""
    return default_store()


def _check_id(agent_id: str) -> str:
    if not ID_RE.match(agent_id):
        raise HTTPException(400, "agent ids are lower_snake_case")
    return agent_id


def _get(store: AgentStore, agent_id: str) -> dict:
    try:
        return store.get(_check_id(agent_id))
    except UnknownAgent:
        raise HTTPException(404, "no such agent")


def errors_of(raw) -> list[str]:
    """Everything wrong with a draft, as sentences. A malformed shape is an error to show, not a 500."""
    if not isinstance(raw, dict):
        return ["The agent must be a JSON object."]
    try:
        return agents.errors(raw)
    except Exception as e:  # e.g. a list where an object belongs
        return [f"Could not read the agent: {type(e).__name__}: {e}"]


async def _json(request: Request):
    try:
        return await request.json()
    except ValueError:
        raise HTTPException(400, "the body must be JSON")


# ---- agents and versions ----------------------------------------------------------------------

@router.get("/agents")
async def list_agents(store: AgentStore = Depends(get_store)):
    on_sites, suite = default_sites().counts(), default_suite()
    return {"agents": [{**a, "websites": on_sites.get(a["id"], 0), "latest_run": suite.latest_run(a["id"])}
                       for a in store.list()]}


@router.get("/agents/{agent_id}")
async def get_agent(agent_id: str, store: AgentStore = Depends(get_store)):
    return _get(store, agent_id)


@router.put("/agents/{agent_id}")
async def save_agent(agent_id: str, request: Request, note: str = "saved in the builder",
                     store: AgentStore = Depends(get_store)):
    _check_id(agent_id)
    raw = await _json(request)
    if not isinstance(raw, dict) or raw.get("id") != agent_id:
        return JSONResponse({"errors": [f"The agent's id must be '{agent_id}' to save it here."]}, 400)
    errors = errors_of(raw)
    if errors:
        return JSONResponse({"errors": errors}, 400)
    return {"saved": agent_id, "version": store.save(agent_id, raw, note)}


@router.get("/templates")
async def templates():
    return {"templates": list_templates()}


class FromTemplate(BaseModel):
    template: str
    name: str = Field(min_length=1, max_length=200)


@router.post("/agents/{agent_id}/from-template", status_code=201)
async def create_from_template(agent_id: str, body: FromTemplate, store: AgentStore = Depends(get_store)):
    """A new agent copied from a template (templates.py). Never overwrites an agent."""
    _check_id(agent_id)
    if store.exists(agent_id):
        raise HTTPException(409, f"An agent called {agent_id} already exists.")
    try:
        doc = instantiate(body.template, agent_id, body.name.strip())
    except UnknownTemplate:
        raise HTTPException(404, f"There is no template called {body.template}.")
    except ConfigError as e:
        raise HTTPException(500, f"The {body.template} template is not a valid agent: {'; '.join(e.errors)}")
    return {"saved": agent_id, "version": store.save(agent_id, doc, f"created from the {body.template} template")}


@router.post("/validate")
async def validate_draft(request: Request):
    return {"errors": errors_of(await _json(request))}


@router.post("/preview/{node_id}")
async def preview_components(node_id: str, request: Request):
    """How a node's components will look in a chat, drawn as the chat draws them, for a draft (unsaved)."""
    raw = await _json(request)
    try:
        flow = agents.filled(raw)
    except Exception as e:
        raise HTTPException(400, f"Could not read the agent: {type(e).__name__}: {e}")
    return {"components": a2ui.preview(flow, node_id)}


@router.get("/agents/{agent_id}/versions")
async def list_versions(agent_id: str, store: AgentStore = Depends(get_store)):
    try:
        return {"versions": store.versions(_check_id(agent_id))}
    except UnknownAgent:
        raise HTTPException(404, "no such agent")


@router.get("/agents/{agent_id}/versions/{version}")
async def get_version(agent_id: str, version: int, store: AgentStore = Depends(get_store)):
    try:
        return store.version(_check_id(agent_id), version)
    except UnknownVersion:
        raise HTTPException(404, "no such version")


@router.post("/agents/{agent_id}/revert/{version}")
async def revert(agent_id: str, version: int, store: AgentStore = Depends(get_store)):
    try:
        return {"saved": agent_id, "version": store.revert(_check_id(agent_id), version)}
    except UnknownVersion:
        raise HTTPException(404, "no such version")


# ---- what the editor offers --------------------------------------------------------------------

@router.get("/defaults")
async def defaults():
    return {**DEFAULTS, "node_types": NODE_TYPES, "node_labels": NODE_LABELS, "operators": OPS,
            "unary_operators": UNARY_OPS, "variable_types": VAR_TYPES, "channels": CHANNELS,
            "component_types": COMPONENT_TYPES, "input_components": INPUT_COMPONENTS, "shown_on": SHOWN_ON,
            "reasoning_efforts": REASONING_EFFORTS, "models": MODELS, "sim_modes": builder_sim.MODES,
            "sim_max_runs": MAX_RUNS, "prompt_agent": prompt_config.DEFAULTS}


@router.get("/schema")
async def schema():
    return {"doc": flow_config.__doc__, "prompt_doc": prompt_config.__doc__}


# ---- tools ------------------------------------------------------------------------------------

@router.post("/tools/test")
async def test_tool(request: Request):
    """One call to a tool as configured. With use_mock, its mock answers (if it has one) instead."""
    body = await _json(request)
    try:
        tool = with_defaults({"tools": [body.get("tool") or {}]})["tools"][0]
    except (AttributeError, TypeError):
        return JSONResponse({"errors": ["tool must be an object"]}, 400)
    if not valid_url(tool.get("url")):
        return JSONResponse({"errors": [URL_RULE]}, 400)
    call = mock_tool if body.get("use_mock") else call_tool
    return {"result": await call(tool, body.get("args") or {})}


@router.api_route("/mock/{name}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def mock(name: str, request: Request):
    """A canned reply from mocks/<name>.json, chosen by the request's arguments the way simulations choose."""
    path = MOCKS_DIR / f"{name}.json"
    if not ID_RE.match(name) or not path.exists():
        raise HTTPException(404, f"no mock reply named {name}")
    args = dict(request.query_params)
    if await request.body():
        body = await _json(request)
        if isinstance(body, dict):
            args.update(body)
    return await mock_tool({"mock": json.loads(path.read_text()), "url": ""}, args)


# ---- simulation -------------------------------------------------------------------------------

@router.post("/agents/{agent_id}/simulate")
async def simulate(agent_id: str, request: Request, store: AgentStore = Depends(get_store)):
    """Run the saved agent's tests in the background. Body: {mode: voice|chat|screen, runs, tests: [ids]}."""
    body = (await _json(request)) if await request.body() else {}
    try:
        agent = agents.load_agent(_get(store, agent_id))
    except ConfigError as e:
        return JSONResponse({"errors": e.errors}, 400)
    mode = str(body.get("mode") or ("voice" if "voice" in agent["channels"] else "chat"))
    errors = builder_sim.mode_errors(agent, mode)
    try:
        runs = int(body.get("runs") or 1)
    except (TypeError, ValueError):
        runs = 0
    if not 1 <= runs <= MAX_RUNS:
        errors.append(f"runs must be a whole number from 1 to {MAX_RUNS}")
    only = set(body.get("tests") or []) or None
    tests = [t for t in agent["tests"] if not only or t["id"] in only]
    if not tests:
        errors.append("there are no tests to run: add some under Tests")
    if errors:
        return JSONResponse({"errors": errors}, 400)
    job = _start(agent, mode, runs, only, runs * len(tests))
    return {"job": job, "total": runs * len(tests)}


def _start(agent: dict, mode: str, runs: int, only: set[str] | None, total: int) -> str:
    job = uuid.uuid4().hex[:12]
    record = {"agent": agent["id"], "mode": mode, "total": total, "rows": [], "done": False, "summary": None}
    jobs[job] = record

    async def go():
        try:
            rows = await run_tests(agent, mode, runs, only, record["rows"].append)
            record["summary"] = builder_sim.summarize(rows)
        except Exception as e:  # the page shows it; the server carries on
            record["error"] = repr(e)
        record["done"] = True
        _forget_old_jobs()

    task = asyncio.create_task(go())
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return job


def _forget_old_jobs() -> None:
    finished = [k for k, v in jobs.items() if v["done"]]
    for k in finished[:max(0, len(finished) - JOBS_KEPT)]:
        jobs.pop(k, None)


@router.get("/simulate/{job}")
async def simulate_job(job: str):
    if job not in jobs:
        raise HTTPException(404, "no such simulation")
    return jobs[job]
