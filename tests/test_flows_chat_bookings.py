"""A booking sent from a web chat is written down before it goes out, whatever becomes of the turn it was sent in: the
server is killed, the page goes away, or the run fails. The next turn knows of it and does not send another."""

import asyncio
import json
import os
import subprocess
import sys

import httpx
import pytest
from fastapi import FastAPI

from duet.config import ROOT
from duet.flows import chat_api, tool_runs
from duet.flows.chat_store import DAY_S, MemoryStore, SqliteStore
from duet.history import connect
from tests.flow_script import when
from tests.test_asking import QUOTED
from tests.test_prompt_agent import BOOK

FLOW = {**QUOTED, "nodes": [*QUOTED["nodes"][:1], {**QUOTED["nodes"][1], "else_edge": {"to": "after"}}, *QUOTED["nodes"][2:],
        {"id": "after", "type": "conversation", "instruction": {"type": "prompt", "text": "Say how it went."},
         "edges": [when("bye", "they are done"), when("done", "they want nothing more")]}],
        "tools": [{**QUOTED["tools"][0], "response_variables": {"ref": "ref"}}, QUOTED["tools"][1]],
        "variables": [*QUOTED["variables"], {"id": "ref", "description": "invoice"}]}

# A server process with the real routes on the database argv[1]. Turns argv[2], model replies argv[3], session argv[4].
# The "book_camera" tool, asked in a process where argv[5] is "die", writes what it was sent to argv[1].sent and then the
# process is killed, before any answer. Otherwise it answers. argv[6]: which agent, a flow or a prompt agent, whose
# replies are lists of words and of calls ([tool, arguments]).
WORKER = """
import asyncio, json, os, signal, sys
import httpx
from fastapi import FastAPI
from duet.flows import chat_api, store as agents
from duet.history import connect
from duet.flows.graph import CallState
from duet.flows.prompt_turn import Call
from tests.test_asking import _price
from tests.test_flows_chat_bookings import FLOW
from tests.test_prompt_agent import SHOP

prompt_agent = sys.argv[6] == "prompt"
AGENT = SHOP if prompt_agent else FLOW
path, turns, replies, sid, die = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3]), sys.argv[4], sys.argv[5]
fresh = not os.path.exists(path)
agents.use_store(agents.open_store(path + ".agents", seed_from=None, mirror_dir=None))
if fresh:
    agents.default_store().save(AGENT["id"], AGENT, "test")
chat_api.keep_in(connect(path), 30)
prompts = []
CallState.to_tell = lambda self: []     # as in conftest.py: the replies are read in order

def model(system, messages, name):
    prompts.append(system)
    async def gen():
        yield replies.pop(0)
    return gen()

def prompt_model(request):
    prompts.append(json.dumps(request.input))
    async def gen():
        for item in replies.pop(0):
            yield item if isinstance(item, str) else Call(os.urandom(4).hex(), item[0], json.dumps(item[1]))
    return gen()
chat_api.stream_factory = lambda agent: prompt_model if prompt_agent else model

async def tool(t, args):
    if t["id"] == "quote":
        return await _price(args)
    with open(path + ".sent", "a") as f:
        f.write(json.dumps([args, t["headers"].get("Idempotency-Key")]) + chr(10))
    if die:
        os.kill(os.getpid(), signal.SIGKILL)
    return {"ref": "INV-1"}
chat_api.tool = tool

async def main(sid):
    app = FastAPI(); app.include_router(chat_api.router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        if not sid:
            sid = (await c.post("/api/flows/sessions", json={"agent_id": AGENT["id"]})).json()["session_id"]
            print(sid, flush=True)
        for text in turns:
            messages = [{"id": "m", "role": "user", "content": text}] if text else []
            r = await c.post("/api/flows/run", json={"threadId": sid, "runId": os.urandom(8).hex(), "state": {}, "tools": [],
                             "context": [], "messages": messages, "forwardedProps": {}})
        print(json.dumps({"said": r.text, "prompt": prompts[-1]}), flush=True)
asyncio.run(main(sid))
"""
YES = "[set book_camera=yes] Great."


def _worker(path, turns, replies, sid="", die="", kind="flow") -> tuple[int, list[str]]:
    done = subprocess.run([sys.executable, "-c", WORKER, str(path), json.dumps(turns), json.dumps(replies), sid, die, kind],
                          cwd=ROOT, capture_output=True, text=True, timeout=60,
                          env={**os.environ, "FLOWS_RUN_LEASE_SECONDS": "0.2"})   # the killed run's lease is soon free
    return done.returncode, done.stdout.strip().splitlines()


def _sent(path) -> list:
    return [json.loads(line) for line in (path.parent / (path.name + ".sent")).read_text().splitlines()]


def test_a_server_killed_with_a_booking_out_leaves_an_unknown_not_a_blank(tmp_path):
    db = tmp_path / "duet.db"
    code, out = _worker(db, [None, "June 14", "Yes"], ["[] Which date?", "[set back_on=June 14] Sure.", YES], die="yes")
    assert code == -9 and len(_sent(db)) == 1
    sid = out[0]
    record = SqliteStore(connect(db), 30).get(sid)
    assert "Yes" not in str(record["snapshot"]["messages"])            # the turn itself is gone

    code, out = _worker(db, ["Hello?"], ["[] I can't tell whether it went through."], sid)
    assert code == 0 and len(_sent(db)) == 1
    assert "may or may not have gone through" in json.loads(out[-1])["prompt"]
    assert "June 14" in json.loads(out[-1])["prompt"].split("# Tool results so far")[1].split("# ")[0]

    _worker(db, ["Yes, try again"], [YES, "[] Done."], sid)            # another process again: said once, not every turn
    (first, key), (again, same_key) = _sent(db)
    assert first == again and key == same_key


def test_a_prompt_agents_booking_survives_a_killed_server_too(tmp_path):
    db, book = tmp_path / "duet.db", ["book_repair", BOOK]
    code, out = _worker(db, [None, "A new screen, Monday", "Yes"], [[book], [book]], die="yes", kind="prompt")
    assert code == -9 and len(_sent(db)) == 1
    sid = out[0]
    code, out = _worker(db, ["Hello?"], [["I can't tell whether it went through."]], sid, kind="prompt")
    assert code == 0 and len(_sent(db)) == 1
    assert "a new screen" in json.loads(out[-1])["prompt"] and "unknown" in json.loads(out[-1])["prompt"]
    _worker(db, ["Yes, try again"], [[book], ["Done."]], sid, kind="prompt")
    (first, key), (again, same_key) = _sent(db)
    assert first == again == BOOK and key == same_key


# ---- in one process: the page goes away, the run fails ------------------------------------------------------------

@pytest.fixture
def chat(monkeypatch, flow_agents_in_memory):
    """The chat on a fresh database, with a desk that answers when told to."""
    flow_agents_in_memory.save(FLOW["id"], FLOW, "test")
    monkeypatch.setattr(tool_runs, "SETTLE_MS", 200)
    db = connect(":memory:")
    monkeypatch.setattr(chat_api, "store", SqliteStore(db, 30))

    class Desk:
        replies, prompts, sent = [], [], []
        arrived, go = asyncio.Event(), asyncio.Event()

        def model(self, system, messages, name):
            self.prompts.append(system)

            async def gen():
                reply = self.replies.pop(0)
                if isinstance(reply, Exception):
                    raise reply
                yield reply
            return gen()

        async def tool(self, t, args):
            if t["id"] == "quote":
                return {"price": "800"}
            self.sent.append(args)
            self.arrived.set()
            await self.go.wait()
            return {"ref": "INV-1"}
    desk = Desk()
    desk.replies, desk.prompts, desk.sent = [], [], []
    monkeypatch.setattr(chat_api, "stream_factory", lambda agent: desk.model)
    monkeypatch.setattr(chat_api, "tool", desk.tool)
    app = FastAPI()
    app.include_router(chat_api.router)
    desk.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
    return desk


async def _say(desk, sid, text, *replies) -> str:
    desk.replies += replies
    r = await desk.client.post("/api/flows/run", json={"threadId": sid, "runId": f"r{len(desk.prompts)}", "state": {}, "tools": [],
                               "context": [], "forwardedProps": {}, "messages": [{"id": "m", "role": "user", "content": text}] if text else []})
    assert r.status_code == 200, r.text
    return "".join(json.loads(line[6:]).get("delta", "") for line in r.text.splitlines() if line.startswith("data: "))


async def _at_the_question(desk) -> str:
    sid = (await desk.client.post("/api/flows/sessions", json={"agent_id": FLOW["id"]})).json()["session_id"]
    await _say(desk, sid, None, "[] Which date?")
    assert (await _say(desk, sid, "June 14", "[set back_on=June 14] Sure.")).endswith("Shall I go ahead?")
    return sid


@pytest.mark.parametrize("answered", ["before the next turn", "during the next turn"])
async def test_a_page_that_goes_away_does_not_lose_the_booking(chat, answered):
    sid = await _at_the_question(chat)
    gone = asyncio.ensure_future(_say(chat, sid, "Yes", YES))
    await chat.arrived.wait()
    gone.cancel()
    await asyncio.gather(gone, return_exceptions=True)
    chat_api.leases.release(sid, "r2")
    if answered == "before the next turn":
        chat.go.set()
        await asyncio.sleep(0.01)
    else:
        asyncio.get_running_loop().call_later(0.05, chat.go.set)
    await _say(chat, sid, "Did it work?", "[] Yes, invoice INV-1.", "[] Anything else?")
    assert "INV-1" in chat.prompts[-1] and len(chat.sent) == 1
    await _say(chat, sid, "Thanks", "[] Welcome.")
    assert chat_api.store.get(sid)["snapshot"]["vars"]["ref"]["value"] == "INV-1"
    assert len(chat_api.store.get(sid)["snapshot"]["tool_results"]) == 2       # the price and one booking


async def test_a_run_that_fails_for_another_reason_does_not_lose_it(chat):
    chat.go.set()
    sid = await _at_the_question(chat)
    await _say(chat, sid, "Yes", YES, RuntimeError("a bug"))
    assert "Yes" not in str(chat_api.store.get(sid)["snapshot"]["messages"])
    await _say(chat, sid, "Did it work?", "[] Yes, invoice INV-1.", "[] Anything else?")
    assert "INV-1" in chat.prompts[-1] and len(chat.sent) == 1


async def test_what_cannot_be_written_down_is_not_sent(chat, monkeypatch):
    sid = await _at_the_question(chat)

    def full(*args):
        raise OSError("disk full")
    monkeypatch.setattr(chat_api.store, "put_tool_run", full)
    await _say(chat, sid, "Yes", YES)
    assert chat.sent == []


# ---- the store -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["memory", "sqlite"])
def test_a_tool_run_is_kept_once_with_its_latest_state(kind):
    store = MemoryStore() if kind == "memory" else SqliteStore(connect(":memory:"), 30)
    for run in ({"key": "a", "answered": False}, {"key": "b", "answered": False}, {"key": "a", "answered": True}):
        store.put_tool_run("s", run)
    assert store.tool_runs("s") == [{"key": "a", "answered": True}, {"key": "b", "answered": False}] and store.tool_runs("t") == []


def test_tool_runs_go_with_their_chat():
    now = [1_000_000.0]
    db = connect(":memory:")
    store = SqliteStore(db, 30, lambda: now[0])
    store.put("old", {})
    store.put_tool_run("old", {"key": "a"})
    now[0] += 31 * DAY_S
    store.put("new", {})
    assert db.execute("SELECT COUNT(*) FROM chat_tool_runs").fetchone()[0] == 0
