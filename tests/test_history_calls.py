"""Saved conversations: the path each took, how it ended, and how many came to each step and stopped there
(duet/history.py), for calls and for web chats."""

import json
import shutil
import sqlite3
import subprocess

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from duet.config import ROOT
from duet.flows import chat_api
from duet.history import AGENT, CUT_OFF, PERSON, QUIET, History, connect, walked
from duet.history_api import router

ME = {"agent_id": "a", "agent_name": "A", "channel": "voice"}


def saved(history: History, id: str, paths: list[list[str]], how: str | None = PERSON, outcome: str = "", **more) -> None:
    history.start(id, **{**ME, **more})
    for path in paths:
        history.add(id, "engine", "enter", "", {"path": path})
    if how:
        history.end(id, how, outcome)


def test_a_path_names_a_step_once_per_visit():
    assert walked([["greet"], ["greet", "ask"], ["ask"], ["ask", "check", "ask"], []]) == ["greet", "ask", "check", "ask"]


def test_only_the_ones_who_stopped_themselves_count_as_left():
    history = History(connect(":memory:"))
    saved(history, "hung_up", [["greet"], ["ask"]])
    saved(history, "quiet", [["greet", "ask"]], QUIET)
    saved(history, "done", [["greet", "ask", "bye"]], AGENT, "bye")
    saved(history, "broke", [["greet"]], CUT_OFF)
    saved(history, "going_on", [["greet"]], None)
    saved(history, "from_before", [])
    assert history.steps("a", 50) == {"conversations": 4, "steps": {
        "greet": {"reached": 4, "left": 0}, "ask": {"reached": 3, "left": 2}, "bye": {"reached": 1, "left": 0}}}
    listed = {c["id"]: c for c in history.list("a")}
    assert listed["going_on"]["open"] and not listed["hung_up"]["open"]
    assert listed["done"]["path"] == ["greet", "ask", "bye"] and listed["done"]["outcome"] == "bye"


def test_test_calls_can_be_left_out():
    history = History(connect(":memory:"))
    saved(history, "mine", [["greet"]], test=True)
    saved(history, "theirs", [["greet"]])
    assert {c["id"] for c in history.list("a")} == {"mine", "theirs"}
    assert [c["id"] for c in history.list("a", customers=True)] == ["theirs"]
    assert history.steps("a", 50, customers=True)["conversations"] == 1


def test_a_chat_is_left_only_after_a_while_and_not_one_when_nothing_was_written():
    db = connect(":memory:")
    saved(History(db), "opened", [["greet"]], channel="chat")
    saved(History(db), "wrote", [["greet"]], channel="chat")
    History(db).add("wrote", "user", "text", "hi")
    assert [(c["id"], c["open"]) for c in History(db, 30).list("a")] == [("wrote", True)]
    assert [c["open"] for c in History(db, 0).list("a")] == [False]


def test_an_old_chat_is_forgotten_with_what_was_said_and_a_call_is_not():
    db = connect(":memory:")
    history = History(db)
    saved(history, "chat", [["greet"]], channel="chat")
    saved(history, "call", [["greet"]])
    db.execute("UPDATE conversations SET ended_at = '2020-01-01T00:00:00.000+00:00'")
    history.forget("chat", 30)
    assert [c["id"] for c in history.list("a")] == ["call"]
    assert db.execute("SELECT COUNT(*) FROM messages WHERE conversation_id = 'chat'").fetchone()[0] == 0


def test_a_database_from_before_still_opens(tmp_path):
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.executescript("""CREATE TABLE conversations (id TEXT PRIMARY KEY, agent_id TEXT NOT NULL, agent_name TEXT NOT NULL,
                         channel TEXT NOT NULL, started_at TEXT NOT NULL, ended_at TEXT);
                         INSERT INTO conversations VALUES ('c', 'a', 'A', 'voice', '2026-12-01T00:00:00.000+00:00', NULL);""")
    old.commit()
    old.close()
    history = History(connect(path))
    assert history.end_unfinished() == 1 and history.get("c")["ended_how"] == CUT_OFF
    connect(path)     # and a second time


def test_the_api_gives_the_counts_and_the_lines():
    app = FastAPI()
    app.include_router(router)
    app.state.history = history = History(connect(":memory:"))
    saved(history, "c", [["greet", "ask"]])
    client = TestClient(app)
    assert client.get("/api/conversations/steps?agent=a").json()["steps"]["ask"] == {"reached": 1, "left": 1}
    one = client.get("/api/conversations/c").json()
    assert one["path"] == ["greet", "ask"] and one["messages"][0]["data"]["path"] == ["greet", "ask"]
    assert client.get("/api/conversations?agent=a&customers=1").json()[0]["ended_how"] == PERSON


def test_a_web_chat_is_saved_turn_by_turn(monkeypatch):
    for name in ("store", "leases", "write_down"):
        monkeypatch.setattr(chat_api, name, getattr(chat_api, name))
    db = connect(":memory:")
    history = History(db)
    chat_api.keep_in(db, 30, history)
    replies = ["[go get_name] Happy to help. Could I get your full name?"]

    def model(system, messages, name):
        async def gen():
            yield replies.pop(0)
        return gen()
    monkeypatch.setattr(chat_api, "stream_factory", lambda agent: model)
    app = FastAPI()
    app.include_router(chat_api.router)
    client = TestClient(app)
    agent = "bright_smile_dental_mm"
    sid = client.post("/api/flows/sessions", json={"agent_id": agent}).json()["session_id"]

    def say(*texts):
        body = {"threadId": sid, "runId": f"r{len(texts)}", "state": {}, "tools": [], "context": [], "forwardedProps": {},
                "messages": [{"id": "m", "role": "user", "content": t} for t in texts]}
        assert client.post("/api/flows/run", json=body).status_code == 200
    say()
    assert history.list(agent) == []
    say("I'd like to book")
    [chat] = history.list(agent)
    assert chat["path"][-1] == "get_name" and chat["ended_how"] == PERSON and chat["open"] and chat["channel"] == "chat"
    said = [(m["role"], m["text"]) for m in history.get(sid)["messages"] if m["role"] in ("user", "agent")]
    assert said[-2:] == [("user", "I'd like to book"), ("agent", "Happy to help. Could I get your full name?")]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_saved_conversation_replays_with_where_it_stood_at_each_line():
    builder = ROOT / "web" / "builder"
    script = f"""
import assert from "node:assert";
const {{ replay }} = await import({json.dumps((builder / "engine_view.js").as_uri())});
const {{ endingOf, leaks }} = await import({json.dumps((builder / "calls_panel.js").as_uri())});
const name = (id) => id.toUpperCase();
const lines = replay([
  {{ role: "engine", kind: "enter", text: "", data: {{ node: "greet", path: ["greet"], values: {{}} }} }},
  {{ role: "agent", kind: "speech", text: "Hi", data: null }},
  {{ role: "user", kind: "voice", text: "I'm Ana", data: null }},
  {{ role: "engine", kind: "notes", text: "", data: {{ node: "ask", path: ["ask"], values: {{ who: "Ana" }} }} }},
  {{ role: "tool", kind: "find", text: "find()", data: {{ arguments: {{}}, result: {{ ok: 1 }} }} }},
  {{ role: "engine", kind: "quiet", text: "", data: {{ node: "ask", seconds: 10, values: {{ who: "Ana" }} }} }},
], name);
assert.deepEqual(lines.slice(0, 2).map((l) => [l.role, l.text, l.at.node]), [["agent", "Hi", "greet"], ["user", "I'm Ana", "greet"]]);
assert.ok(lines.some((l) => l.text.includes("10 s")));
assert.equal(lines.at(-1).at.node, "ask");
assert.deepEqual(lines.at(-1).at.values, {{ who: "Ana" }});
const c = {{ open: false, path: ["greet", "ask"], channel: "voice", ended_how: "person", outcome: "" }};
assert.equal(endingOf(c, name), "Hung up at ASK");
assert.equal(endingOf({{ ...c, channel: "chat" }}, name), "Stopped writing at ASK");
assert.equal(endingOf({{ ...c, ended_how: "agent", outcome: "bye" }}, name), "Finished: BYE");
assert.deepEqual(leaks({{ steps: {{ a: {{ reached: 5, left: 1 }}, b: {{ reached: 4, left: 3 }}, c: {{ reached: 1, left: 0 }} }} }}).map(([id]) => id), ["b", "a"]);
"""
    done = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
