"""A failed turn is logged without what the caller said: an exception's own message may quote it."""

import json

import httpx
import pytest
from fastapi import FastAPI
from loguru import logger
from pipecat.pipeline.pipeline import Pipeline
from pipecat.tests.utils import SleepFrame, run_test

from duet.flows import chat_api
from duet.flows.conversation import FlowConversation
from duet.flows.flow_config import load_flow
from duet.flows.voice.brain import FlowBrain, FlowEvents, FlowStartFrame
from tests.test_asking import QUOTED as FLOW


@pytest.fixture(params=["off", "on"])
def log(request, monkeypatch):
    monkeypatch.setenv("DUET_LOG_TOOL_DATA", request.param)
    lines = []
    sink = logger.add(lines.append, level="DEBUG", diagnose=False)
    yield lines, request.param == "on"
    logger.remove(sink)


PERSON = "Marigold"        # not in the lines that raise: a traceback shows those


def _broken(*args):
    async def gen():
        raise ValueError(f"no such person: {PERSON}")
        yield
    return gen()


def _check(log, what):
    lines, shown = log
    text = "".join(lines)
    assert what in text and "ValueError" in text and "in gen" in text, "what failed, how and where"
    assert ("Marigold" in text) == shown


async def test_a_failed_turn_on_a_call(log):
    events = FlowEvents()
    brain = FlowBrain(FlowConversation(load_flow(FLOW), "voice", stream=_broken, on_event=events), events)
    await run_test(Pipeline([brain]), frames_to_send=[FlowStartFrame(), SleepFrame(0.1)])
    _check(log, "[FLOW] turn")


async def test_an_event_that_cannot_be_delivered(log):
    async def deliver(event):
        raise ValueError(f"no such person: {PERSON}")
    events = FlowEvents(deliver)
    events({"type": "agent"})
    await events.flush()
    text = "".join(log[0])
    assert "delivering agent" in text and "ValueError" in text and ("Marigold" in text) == log[1]


async def test_a_failed_run_in_a_chat(log, monkeypatch, flow_agents_in_memory):
    flow_agents_in_memory.save(FLOW["id"], FLOW, "test")
    monkeypatch.setattr(chat_api, "stream_factory", lambda agent: _broken)
    app = FastAPI()
    app.include_router(chat_api.router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        sid = (await client.post("/api/flows/sessions", json={"agent_id": FLOW["id"]})).json()["session_id"]
        r = await client.post("/api/flows/run", json={"threadId": sid, "runId": "r", "state": {}, "tools": [], "context": [],
                                                      "messages": [], "forwardedProps": {}})
    assert "RUN_ERROR" in r.text, json.dumps(r.text)
    _check(log, "[FLOWS-CHAT] run")
