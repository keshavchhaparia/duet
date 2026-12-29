"""The web chat's database (duet/flows/chat_store.py): a chat outlives the process that started it, two processes
never run it at once, and old chats are deleted. The crash and the race use real processes on one file."""

import json
import subprocess
import sys

import httpx
import pytest
from fastapi import FastAPI

from duet.config import ROOT
from duet.flows import chat_api
from duet.flows.chat_store import DAY_S, SqliteLeases, SqliteStore
from duet.history import connect

# A server process, cut down to the chat: the real routes on the database file argv[1], a scripted model
# whose replies are argv[3]. Runs the turns argv[2] ({text} or null for the opening) and prints what it said.
WORKER = """
import asyncio, json, os, signal, sys
import httpx
from fastapi import FastAPI
from duet.flows import chat_api, store as agents
from duet.flows.flow_config import AGENTS_DIR
from duet.history import connect

path, turns, replies, sid, die = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3]), sys.argv[4], sys.argv[5]
agents.use_store(agents.open_store(path + ".agents", seed_from=AGENTS_DIR, mirror_dir=None))
chat_api.keep_in(connect(path), 30)

def model(system, messages, name):
    async def gen():
        await asyncio.sleep(0.2)
        yield replies.pop(0)
    return gen()
chat_api.stream_factory = lambda agent: model

async def main(sid):
    app = FastAPI(); app.include_router(chat_api.router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        if not sid:
            sid = (await c.post("/api/flows/sessions", json={"agent_id": "bright_smile_dental_mm"})).json()["session_id"]
        out = []
        for text in turns:
            if text == "wait":   # both workers start together
                print("ready", flush=True); sys.stdin.readline(); continue
            messages = [{"id": "m", "role": "user", "content": text}] if text else []
            r = await c.post("/api/flows/run", json={"threadId": sid, "runId": os.urandom(8).hex(), "state": {}, "tools": [],
                             "context": [], "messages": messages, "forwardedProps": {}})
            out.append(r.status_code)
        print(json.dumps({"sid": sid, "status": out}), flush=True)
        if die:
            os.kill(os.getpid(), signal.SIGKILL)
asyncio.run(main(sid))
"""
BOOK = "[go get_name] Happy to help. Could I get your full name?"


def worker(path, turns, replies, sid="", die="") -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", WORKER, str(path), json.dumps(turns), json.dumps(replies), sid, die],
                            cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)


def last_line(process) -> dict:
    out, _ = process.communicate(timeout=60)
    return json.loads(out.strip().splitlines()[-1])


def test_a_chat_goes_on_after_its_server_was_killed(tmp_path):
    db = tmp_path / "duet.db"
    first = worker(db, [None, "I'd like to book"], [BOOK], die="yes")
    sid = last_line(first)["sid"]
    assert first.returncode == -9
    second = last_line(worker(db, ["Maria Gonzalez"], ["[set caller_name=Maria Gonzalez; go lookup_patient] Thanks, Maria.",
                                                       "[] Found you. Which visit?"], sid=sid))
    assert second["status"] == [200]
    snapshot = SqliteStore(connect(db), 30).get(sid)["snapshot"]
    assert [m["content"] for m in snapshot["messages"] if m["role"] == "user"] == ["I'd like to book", "Maria Gonzalez"]
    assert snapshot["vars"]["caller_name"]["value"] == "Maria Gonzalez"


def test_of_two_servers_racing_for_a_chat_one_runs_it(tmp_path):
    db = tmp_path / "duet.db"
    sid = last_line(worker(db, [None], []))["sid"]
    racers = [worker(db, ["wait", "I'd like to book"], [BOOK], sid=sid) for _ in range(2)]
    for r in racers:
        assert r.stdout.readline().strip() == "ready"
    for r in racers:
        r.stdin.write("go\n")
        r.stdin.flush()
    assert sorted(last_line(r)["status"][0] for r in racers) == [200, 409]
    messages = SqliteStore(connect(db), 30).get(sid)["snapshot"]["messages"]
    assert [m["role"] for m in messages] == ["assistant", "user", "assistant"]


async def test_a_run_reads_the_chat_only_once_it_holds_it(monkeypatch):
    """Another process saved a turn between this request arriving and its lease: read before the lease, the
    record was the old one, and saving it lost that turn."""
    db = connect(":memory:")
    monkeypatch.setattr(chat_api, "stream_factory", lambda agent: lambda *request: None)   # never asked
    monkeypatch.setattr(chat_api, "store", SqliteStore(db, 30))
    leases = SqliteLeases(db, 30)
    monkeypatch.setattr(chat_api, "leases", leases)
    app = FastAPI()
    app.include_router(chat_api.router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        sid = (await client.post("/api/flows/sessions", json={"agent_id": "bright_smile_dental_mm"})).json()["session_id"]
        real_take = leases.take

        def take(session_id, run_id):
            chat_api.store.put(sid, {**chat_api.store.get(sid), "started": True})   # the other process's turn
            return real_take(session_id, run_id)
        monkeypatch.setattr(leases, "take", take)
        body = {"threadId": sid, "runId": "r", "state": {}, "tools": [], "context": [], "messages": [], "forwardedProps": {}}
        r = await client.post("/api/flows/run", json=body)
        assert r.status_code == 409 and "already started" in r.json()["detail"]
        assert real_take(sid, "next")   # refused, so the chat is free again


# ---- leases and expiry -------------------------------------------------------------------------------

class Clock:
    now = 1_000_000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


def test_a_lease_is_held_by_one_process_until_it_runs_out(tmp_path, clock):
    here, there = (SqliteLeases(connect(tmp_path / "duet.db"), 30, clock) for _ in range(2))
    assert here.take("s", "a") and not there.take("s", "b") and not here.take("s", "a")
    clock.now += 20
    assert here.renew("s", "a")
    clock.now += 20                      # 40 s after taking it, 20 after the renewal
    assert not there.take("s", "b")
    there.release("s", "b")              # not its lease to give up
    assert not there.take("s", "b")
    clock.now += 11
    assert there.take("s", "b")
    assert not here.renew("s", "a")
    here.release("s", "a")
    assert not here.take("s", "c")


def test_renewing_for_every_piece_of_a_reply_hardly_writes(clock):
    db = connect(":memory:")
    leases = SqliteLeases(db, 30, clock)
    leases.take("s", "a")
    before = db.total_changes
    for _ in range(200):                 # 20 s of pieces
        clock.now += 0.1
        assert leases.renew("s", "a")
    assert db.total_changes - before <= 2


def test_untouched_chats_are_deleted_after_the_set_time(clock):
    db = connect(":memory:")
    store = SqliteStore(db, keep_days=30, clock=clock)
    store.put("old", {"n": 1})
    SqliteLeases(db, 30, clock).take("old", "died")
    clock.now += 29 * DAY_S
    assert store.get("old") == {"n": 1}
    clock.now += 2 * DAY_S
    assert store.get("old") is None      # even before anything deletes it
    store.put("new", {"n": 2})
    assert [r[0] for r in db.execute("SELECT id FROM chat_sessions")] == ["new"]
    assert db.execute("SELECT COUNT(*) FROM chat_leases").fetchone()[0] == 0
    forever = SqliteStore(db, keep_days=0, clock=clock)
    clock.now += 10_000 * DAY_S
    assert forever.get("new") == {"n": 2}
