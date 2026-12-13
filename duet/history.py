"""Conversation history: every voice call with a flow agent, turn by turn, in one SQLite file
(``DUET_DB_PATH``, default ``data/duet.db``). Served by duet/history_api.py, for the builder's Calls view.

A conversation is recorded as it happens (duet/runtime.py wires the pipeline events, duet/sessions.py the
page turns, duet/flows/voice/call.py the flow's tool calls), so a call that crashes still leaves what was said.

SQLite because Duet is one process on one machine: no server to run, and the file is easy to copy, inspect or
delete. Writes are small and few per turn, so they run inline on the event loop. WAL mode keeps reads from
waiting on a call's writes. A database from before flows also has an ``agents`` table (single-prompt agents);
nothing reads it any more.

Message roles and kinds:
    user   voice | text | choice | photo | submit   how the user said it
    agent  speech | show                     spoken, or shown on the page
    tool   <tool name>                       data: {"arguments": ..., "result": ...}
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id          TEXT PRIMARY KEY,
    agent_id    TEXT NOT NULL,
    agent_name  TEXT NOT NULL,
    channel     TEXT NOT NULL,
    started_at  TEXT NOT NULL,
    ended_at    TEXT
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


def connect(path: Path | str) -> sqlite3.Connection:
    """Open (and create if new) the database. ``":memory:"`` gives a throwaway one for tests."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)  # autocommit
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode = WAL")
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript(SCHEMA)
    return db


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class History:
    def __init__(self, db: sqlite3.Connection):
        self._db = db

    def start(self, conversation_id: str, *, agent_id: str, agent_name: str, channel: str) -> None:
        self._db.execute(
            "INSERT INTO conversations (id, agent_id, agent_name, channel, started_at) VALUES (?, ?, ?, ?, ?)",
            (conversation_id, agent_id, agent_name, channel, _now()))

    def add(self, conversation_id: str, role: str, kind: str, text: str, data: dict | None = None) -> None:
        self._db.execute(
            "INSERT INTO messages (conversation_id, at, role, kind, text, data) VALUES (?, ?, ?, ?, ?, ?)",
            (conversation_id, _now(), role, kind, text, json.dumps(data, default=str) if data is not None else None))

    def end(self, conversation_id: str) -> None:
        self._db.execute("UPDATE conversations SET ended_at = ? WHERE id = ? AND ended_at IS NULL",
                         (_now(), conversation_id))

    def list(self, agent_id: str | None = None, limit: int = 50) -> list[dict]:
        """Newest first, each with how many user turns it had."""
        where, args = ("WHERE c.agent_id = ?", [agent_id]) if agent_id else ("", [])
        rows = self._db.execute(f"""
            SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id AND m.role = 'user') AS user_turns
            FROM conversations c {where} ORDER BY c.started_at DESC LIMIT ?""", (*args, limit))
        return [dict(r) for r in rows]

    def get(self, conversation_id: str) -> dict:
        row = self._db.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
        if row is None:
            raise KeyError(conversation_id)
        messages = self._db.execute(
            "SELECT at, role, kind, text, data FROM messages WHERE conversation_id = ? ORDER BY id", (conversation_id,))
        return {**dict(row), "messages": [
            {**dict(m), "data": json.loads(m["data"]) if m["data"] else None} for m in messages]}

    def end_unfinished(self) -> int:
        """On start-up: conversations a previous process never closed end at their last message."""
        return self._db.execute("""
            UPDATE conversations SET ended_at = COALESCE(
                (SELECT MAX(at) FROM messages WHERE conversation_id = conversations.id), started_at)
            WHERE ended_at IS NULL""").rowcount
