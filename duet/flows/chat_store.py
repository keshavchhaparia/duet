"""Where the web chat keeps its conversations between requests, and which run holds each one.

    MemoryStore, Leases          in this process: tests, and anything that embeds the chat without a server
    SqliteStore, SqliteLeases    in Duet's database (duet/history.py): chats survive a restart, and two
                                 server processes on it cannot run the same conversation at once

A record is the chat's own JSON document (chat_api.py); the store never looks inside it. It is saved after a turn, and
only by the run that holds the chat. A tool run, a request that changes something outside (tool_runs.py), is saved on
its own and at once: before it goes out and when its answer is in, even if the turn it belongs to is lost.

SQLite is used as in duet/history.py: one connection, small writes made inline on the event loop. A chat nobody
has touched for DUET_CHAT_KEEP_DAYS is deleted, because it holds whatever the person said.
"""

from __future__ import annotations

import json
import sqlite3
import time
from typing import Callable, Protocol

SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_sessions (
    id          TEXT PRIMARY KEY,
    updated_at  REAL NOT NULL,
    record      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chat_sessions_by_age ON chat_sessions (updated_at);
CREATE TABLE IF NOT EXISTS chat_tool_runs (
    session_id  TEXT NOT NULL,
    run_key     TEXT NOT NULL,
    run         TEXT NOT NULL,
    PRIMARY KEY (session_id, run_key)
);
CREATE TABLE IF NOT EXISTS chat_leases (
    session_id  TEXT PRIMARY KEY,
    run_id      TEXT NOT NULL,
    until       REAL NOT NULL
);
"""
DAY_S = 24 * 60 * 60


class SessionStore(Protocol):
    def get(self, session_id: str) -> dict | None: ...
    def put(self, session_id: str, record: dict) -> None: ...
    def put_tool_run(self, session_id: str, run: dict) -> None: ...   # replaces the one with its "key"
    def tool_runs(self, session_id: str) -> list[dict]: ...           # in the order they were first sent


class LeaseStore(Protocol):
    """One run at a time per session. A lease runs out, so a run that died does not lock its session for good."""
    def take(self, session_id: str, run_id: str) -> bool: ...    # False while another run holds it
    def renew(self, session_id: str, run_id: str) -> bool: ...   # False once another run has taken it
    def release(self, session_id: str, run_id: str) -> None: ...


class MemoryStore:
    """Records kept as JSON text: every read is a fresh copy (a restored conversation mutates the
    lists it is given), and anything that would not survive a database fails here first."""

    def __init__(self):
        self._records: dict[str, str] = {}
        self._tool_runs: dict[str, dict[str, str]] = {}

    def get(self, session_id: str) -> dict | None:
        text = self._records.get(session_id)
        return json.loads(text) if text is not None else None

    def put(self, session_id: str, record: dict) -> None:
        self._records[session_id] = json.dumps(record)

    def put_tool_run(self, session_id: str, run: dict) -> None:
        self._tool_runs.setdefault(session_id, {})[run["key"]] = json.dumps(run)

    def tool_runs(self, session_id: str) -> list[dict]:
        return [json.loads(text) for text in self._tool_runs.get(session_id, {}).values()]


class Leases:
    def __init__(self, seconds: float, clock: Callable[[], float] = time.monotonic):
        self.seconds, self.clock = seconds, clock
        self._held: dict[str, tuple[str, float]] = {}

    def take(self, session_id: str, run_id: str) -> bool:
        held = self._held.get(session_id)
        if held and held[1] > self.clock():
            return False
        self._held[session_id] = (run_id, self.clock() + self.seconds)
        return True

    def renew(self, session_id: str, run_id: str) -> bool:
        if not self.holds(session_id, run_id):
            return False
        self._held[session_id] = (run_id, self.clock() + self.seconds)
        return True

    def holds(self, session_id: str, run_id: str) -> bool:
        held = self._held.get(session_id)
        return bool(held and held[0] == run_id)

    def release(self, session_id: str, run_id: str) -> None:
        if self.holds(session_id, run_id):
            del self._held[session_id]


class SqliteStore:
    def __init__(self, db: sqlite3.Connection, keep_days: float, clock: Callable[[], float] = time.time):
        """``keep_days``: how long an untouched chat is kept; 0 keeps them all."""
        db.executescript(SCHEMA)
        self._db, self.keep_s, self.clock = db, keep_days * DAY_S, clock

    def _oldest(self) -> float:
        return self.clock() - self.keep_s if self.keep_s else 0

    def get(self, session_id: str) -> dict | None:
        row = self._db.execute("SELECT record FROM chat_sessions WHERE id = ? AND updated_at >= ?",
                               (session_id, self._oldest())).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, session_id: str, record: dict) -> None:
        self._db.execute("""
            INSERT INTO chat_sessions (id, updated_at, record) VALUES (?, ?, ?)
            ON CONFLICT (id) DO UPDATE SET updated_at = excluded.updated_at, record = excluded.record""",
            (session_id, self.clock(), json.dumps(record)))
        # Old ones go as new ones come: no job to schedule, and nothing to do when nobody chats.
        if self._db.execute("DELETE FROM chat_sessions WHERE updated_at < ?", (self._oldest(),)).rowcount:
            for table in ("chat_leases", "chat_tool_runs"):
                self._db.execute(f"DELETE FROM {table} WHERE session_id NOT IN (SELECT id FROM chat_sessions)")

    def put_tool_run(self, session_id: str, run: dict) -> None:
        self._db.execute("""
            INSERT INTO chat_tool_runs (session_id, run_key, run) VALUES (?, ?, ?)
            ON CONFLICT (session_id, run_key) DO UPDATE SET run = excluded.run""", (session_id, run["key"], json.dumps(run)))

    def tool_runs(self, session_id: str) -> list[dict]:
        rows = self._db.execute("SELECT run FROM chat_tool_runs WHERE session_id = ? ORDER BY rowid", (session_id,))
        return [json.loads(text) for text, in rows]


class SqliteLeases:
    """The leases, next to the records. The clock is the wall clock: processes have to agree on it."""

    def __init__(self, db: sqlite3.Connection, seconds: float, clock: Callable[[], float] = time.time):
        db.executescript(SCHEMA)
        self._db, self.seconds, self.clock = db, seconds, clock
        self._written: dict[tuple[str, str], float] = {}  # this process's leases, and when each was last written

    def take(self, session_id: str, run_id: str) -> bool:
        now = self.clock()
        # One statement, so of two processes asking at once SQLite lets exactly one through.
        taken = self._db.execute("""
            INSERT INTO chat_leases (session_id, run_id, until) VALUES (?, ?, ?)
            ON CONFLICT (session_id) DO UPDATE SET run_id = excluded.run_id, until = excluded.until
            WHERE chat_leases.until <= ?""", (session_id, run_id, now + self.seconds, now)).rowcount == 1
        if taken:
            self._written = {k: at for k, at in self._written.items() if at + self.seconds > now}
            self._written[session_id, run_id] = now
        return taken

    def renew(self, session_id: str, run_id: str) -> bool:
        now, key = self.clock(), (session_id, run_id)
        # Called for every piece of a reply. Soon after the last write the lease is certainly still ours, since
        # nobody can take it before it runs out, so most calls touch no disk.
        if now - self._written.get(key, float("-inf")) < self.seconds / 3:
            return True
        if self._db.execute("UPDATE chat_leases SET until = ? WHERE session_id = ? AND run_id = ?",
                            (now + self.seconds, session_id, run_id)).rowcount == 0:
            self._written.pop(key, None)
            return False
        self._written[key] = now
        return True

    def release(self, session_id: str, run_id: str) -> None:
        self._written.pop((session_id, run_id), None)
        self._db.execute("DELETE FROM chat_leases WHERE session_id = ? AND run_id = ?", (session_id, run_id))
