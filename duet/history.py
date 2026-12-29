"""Conversation history: every conversation with an agent, turn by turn, with what the engine did in between, in one
SQLite file (``DUET_DB_PATH``, default ``data/duet.db``). Served by duet/history_api.py, for the builder's Calls view.

A conversation is recorded as it happens (duet/runtime.py wires the pipeline events, duet/sessions.py the
page turns, duet/flows/voice/call.py what the engine did), so a call that crashes still leaves what was said. A web chat
is recorded turn by turn as it is saved (duet/flows/chat_api.py), and forgotten when the chat itself is.

SQLite because Duet is one process on one machine: no server to run, and the file is easy to copy, inspect or
delete. Writes are small and few per turn, so they run inline on the event loop. WAL mode keeps reads from
waiting on a call's writes. A database from before flows also has an ``agents`` table (single-prompt agents);
nothing reads it any more.

Message roles and kinds:
    user   voice | text | choice | photo | submit | event   how the user said it
    agent  speech | text | show              spoken, written, or shown on the page
    tool   <tool name>                       data: {"arguments": ..., "result": ...}
    engine <event>                           what the engine did (flows/watched.py); data: {"node", "values", "path", ...}

How a conversation ended (``ended_how``): AGENT, at the step in ``outcome``; PERSON, who hung up or stopped writing; QUIET,
nobody answered, so the agent hung up; CUT_OFF, the call broke or the server stopped.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id          TEXT PRIMARY KEY,
    agent_id    TEXT NOT NULL,
    agent_name  TEXT NOT NULL,
    channel     TEXT NOT NULL,
    started_at  TEXT NOT NULL,
    ended_at    TEXT,
    ended_how   TEXT NOT NULL DEFAULT '',
    outcome     TEXT NOT NULL DEFAULT '',
    test        INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS conversations_by_agent ON conversations (agent_id, started_at);
CREATE TABLE IF NOT EXISTS messages (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id  TEXT NOT NULL REFERENCES conversations (id) ON DELETE CASCADE,
    at               TEXT NOT NULL,
    role             TEXT NOT NULL,
    kind             TEXT NOT NULL,
    text             TEXT NOT NULL,
    data             TEXT
);
CREATE INDEX IF NOT EXISTS messages_by_conversation ON messages (conversation_id, id);
"""

# Columns added since the first version, for a database that was made before them.
ADDED = {"ended_how": "TEXT NOT NULL DEFAULT ''", "outcome": "TEXT NOT NULL DEFAULT ''", "test": "INTEGER NOT NULL DEFAULT 0"}

AGENT, PERSON, QUIET, CUT_OFF = "agent", "person", "quiet", "cut_off"
LEFT = (PERSON, QUIET)      # it was the person who stopped, at whatever step they were on
CHAT = "chat"               # nobody hangs up a chat: it is over once nothing has been written for a while


def connect(path: Path | str) -> sqlite3.Connection:
    """Open (and create if new) the database. ``":memory:"`` gives a throwaway one for tests."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)  # autocommit
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode = WAL")
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript(SCHEMA)
    there = {row["name"] for row in db.execute("PRAGMA table_info(conversations)")}
    for name, kind in ADDED.items():
        if name not in there:
            db.execute(f"ALTER TABLE conversations ADD COLUMN {name} {kind}")
    return db


def _ago(**time) -> str:
    return (datetime.now(timezone.utc) - timedelta(**time)).isoformat(timespec="milliseconds")


def _now() -> str:
    return _ago()


def walked(paths: Iterable[list[str]]) -> list[str]:
    """The steps a conversation went through, from what each engine event says of them: an event may name the step the
    last one ended on again."""
    path: list[str] = []
    for steps in paths:
        path += [s for i, s in enumerate(steps) if s != (steps[i - 1] if i else path[-1] if path else None)]
    return path


class History:
    def __init__(self, db: sqlite3.Connection, chat_left_after_min: float = 30):
        """``chat_left_after_min``: a chat nobody has written in for this long was left."""
        self._db, self._chat_left_after_min = db, chat_left_after_min

    def start(self, conversation_id: str, *, agent_id: str, agent_name: str, channel: str, test: bool = False) -> None:
        """``test``: made by whoever builds the agent, not by a customer. A conversation already there is left as it is."""
        self._db.execute(
            "INSERT OR IGNORE INTO conversations (id, agent_id, agent_name, channel, started_at, test) VALUES (?, ?, ?, ?, ?, ?)",
            (conversation_id, agent_id, agent_name, channel, _now(), test))

    def add(self, conversation_id: str, role: str, kind: str, text: str, data: dict | None = None) -> None:
        self._db.execute(
            "INSERT INTO messages (conversation_id, at, role, kind, text, data) VALUES (?, ?, ?, ?, ?, ?)",
            (conversation_id, _now(), role, kind, text, json.dumps(data, default=str) if data is not None else None))

    def end(self, conversation_id: str, how: str = CUT_OFF, outcome: str = "") -> None:
        """It is over, as far as is known now: a chat that goes on is ended again after each turn."""
        self._db.execute("UPDATE conversations SET ended_at = ?, ended_how = ?, outcome = ? WHERE id = ?",
                         (_now(), how, outcome, conversation_id))

    def forget(self, channel: str, days: float) -> None:
        """Delete this channel's conversations that ended more than ``days`` ago, with all that was said."""
        self._db.execute("DELETE FROM conversations WHERE channel = ? AND ended_at < ?", (channel, _ago(days=days)))

    def list(self, agent_id: str | None = None, limit: int = 50, customers: bool = False) -> list[dict]:
        """Newest first, each with how many user turns it had, the path it took and whether it is still going on. A chat
        that was opened and never written in is not one.
        ``customers``: leave out the ones made to test the agent."""
        rows = self._db.execute("""
            SELECT * FROM (SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id AND m.role = 'user')
                           AS user_turns FROM conversations c)
            WHERE (:agent IS NULL OR agent_id = :agent) AND NOT (:customers AND test) AND (channel != :chat OR user_turns)
            ORDER BY started_at DESC LIMIT :limit""",
                                {"agent": agent_id, "customers": customers, "chat": CHAT, "limit": limit})
        return [{**self._row(r), "path": self._path(r["id"])} for r in rows]

    def steps(self, agent_id: str, limit: int, customers: bool = False) -> dict:
        """How the latest conversations moved: {"conversations", "steps": {step: {"reached", "left"}}}. Reached: how many
        came to that step; left: how many the person stopped at it. Ones without a path (from before it was kept) and
        ones still going on do not count."""
        done = [c for c in self.list(agent_id, limit, customers) if c["path"] and not c["open"]]
        reached = Counter(step for c in done for step in set(c["path"]))
        left = Counter(c["path"][-1] for c in done if c["ended_how"] in LEFT)
        return {"conversations": len(done), "steps": {s: {"reached": n, "left": left[s]} for s, n in reached.items()}}

    def _row(self, row: sqlite3.Row) -> dict:
        waits = row["channel"] == CHAT and row["ended_how"] == PERSON and row["ended_at"] > _ago(minutes=self._chat_left_after_min)
        return {**dict(row), "test": bool(row["test"]), "open": row["ended_at"] is None or waits}

    def _path(self, conversation_id: str) -> list[str]:
        rows = self._db.execute("""SELECT json_extract(data, '$.path') FROM messages
                                   WHERE conversation_id = ? AND role = 'engine' ORDER BY id""", (conversation_id,))
        return walked(json.loads(path) for path, in rows if path)

    def get(self, conversation_id: str) -> dict:
        row = self._db.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
        if row is None:
            raise KeyError(conversation_id)
        messages = self._db.execute(
            "SELECT at, role, kind, text, data FROM messages WHERE conversation_id = ? ORDER BY id", (conversation_id,))
        return {**self._row(row), "path": self._path(conversation_id), "messages": [
            {**dict(m), "data": json.loads(m["data"]) if m["data"] else None} for m in messages]}

    def end_unfinished(self) -> int:
        """On start-up: conversations a previous process never closed end at their last message."""
        return self._db.execute("""
            UPDATE conversations SET ended_at = COALESCE(
                (SELECT MAX(at) FROM messages WHERE conversation_id = conversations.id), started_at),
                ended_how = 'cut_off'
            WHERE ended_at IS NULL""").rowcount
