"""Where the flow builder keeps agents: the current document of each, and every version ever saved.

    AgentStore         the interface the builder's routes use (so Postgres can replace SQLite later)
    SqliteAgentStore   one SQLite file (DUET_FLOWS_DB_PATH, default data/flows.db)

A save never overwrites history: it writes a new version and makes it current. Reverting saves the
old document again as a new version, so a revert can itself be undone. The store does not validate:
the routes run ``agents.errors`` first, the single source of truth for what an agent of either kind may be.

On start-up the store is seeded from the agents folder (``flow_config.AGENTS_DIR``): an agent file
whose id the store does not have yet is imported as that agent's first version. Agents already in
the store are never touched by the files again, so the builder's edits win.

The voice and chat shells (chat_api.py, the Pipecat bot) still read agent files. With
DUET_FLOWS_MIRROR_DIR set, every save is also written there as ``<id>.json`` so they see it.
"""

from __future__ import annotations

import json
import re
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from . import agents
from .flow_config import AGENTS_DIR, ID_RE, edges_of, global_as_text

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = Path(os.getenv("DUET_FLOWS_DB_PATH", ROOT / "data" / "flows.db"))
MIRROR_DIR = os.getenv("DUET_FLOWS_MIRROR_DIR", "")

SCHEMA = """
CREATE TABLE IF NOT EXISTS flow_agents (
    id          TEXT PRIMARY KEY,
    version_id  INTEGER NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS flow_agent_versions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_id    TEXT NOT NULL,
    saved_at    TEXT NOT NULL,
    note        TEXT NOT NULL,
    doc         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS flow_agent_versions_by_agent ON flow_agent_versions (agent_id, id);
"""


class UnknownAgent(KeyError):
    pass


class UnknownVersion(KeyError):
    pass


class AgentStore(Protocol):
    def list(self) -> list[dict]: ...   # [{id, name, kind, channels, screen, nodes, tests, knowledge_bases, tools, about, shape, updated_at}]
    def get(self, agent_id: str) -> dict: ...                # the current document; UnknownAgent
    def exists(self, agent_id: str) -> bool: ...
    def save(self, agent_id: str, doc: dict, note: str) -> int: ...   # the new version's id
    def versions(self, agent_id: str) -> list[dict]: ...     # [{id, saved_at, note, current}], newest first
    def version(self, agent_id: str, version_id: int) -> dict: ...    # that version's document; UnknownVersion
    def revert(self, agent_id: str, version_id: int) -> int: ...      # saves it again; the new version's id


def flow_shape(doc: dict) -> dict:
    """Just enough of a flow to draw it small on the Agents page: each step's type and position, the
    links between steps as index pairs, and which step the flow starts at (null when it names none)."""
    nodes = doc.get("nodes") or []
    at = {n.get("id"): i for i, n in enumerate(nodes)}
    pos = lambda n: n.get("position") or {}
    links = [[at[n.get("id")], at[e["to"]]] for n in nodes for _, e in edges_of(n) if e.get("to") in at]
    return {"nodes": [[n.get("type", ""), pos(n).get("x", 0), pos(n).get("y", 0)] for n in nodes], "links": links,
            "start": at.get(doc.get("start_node_id"))}


def first_sentence(text: str, limit: int = 160) -> str:
    """The opening sentence of a prompt, as a one-line summary of what the agent is. Markdown headings
    ("## Role") and emphasis marks are dropped: prompts are often written in Markdown."""
    lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    text = " ".join(" ".join(lines).replace("**", "").replace("__", "").split())
    end = re.search(r"[.!?](\s|$)", text)
    return (text[:end.end()].strip() if end else text)[:limit]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def connect(path: Path | str) -> sqlite3.Connection:
    """Open (and create if new) the builder's database. ``":memory:"`` gives a throwaway one for tests."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)  # autocommit
    db.row_factory = sqlite3.Row
    if str(path) != ":memory:":
        db.execute("PRAGMA journal_mode = WAL")
    db.executescript(SCHEMA)
    return db


class SqliteAgentStore:
    def __init__(self, db: sqlite3.Connection, mirror_dir: Path | str | None = None):
        self._db = db
        self._mirror = Path(mirror_dir) if mirror_dir else None

    def list(self) -> list[dict]:
        rows = self._db.execute("""
            SELECT a.id, a.updated_at, v.doc FROM flow_agents a
            JOIN flow_agent_versions v ON v.id = a.version_id ORDER BY a.id""")
        out = []
        for r in rows:
            doc = agents.drawn(json.loads(r["doc"]))
            out.append({"id": r["id"], "name": doc.get("name") or r["id"], "kind": agents.kind_of(doc),
                        "channels": doc.get("channels") or ["voice"], "screen": bool(doc.get("screen")),
                        "nodes": len(doc.get("nodes") or []), "tests": len(doc.get("tests") or []),
                        "knowledge_bases": len(doc.get("knowledge_bases") or []), "tools": len(doc.get("tools") or []),
                        "about": first_sentence(doc.get("global_prompt") or ""), "shape": flow_shape(doc),
                        "updated_at": r["updated_at"]})
        return out

    def exists(self, agent_id: str) -> bool:
        return self._db.execute("SELECT 1 FROM flow_agents WHERE id = ?", (agent_id,)).fetchone() is not None

    def get(self, agent_id: str) -> dict:
        row = self._db.execute("""
            SELECT v.doc FROM flow_agents a JOIN flow_agent_versions v ON v.id = a.version_id
            WHERE a.id = ?""", (agent_id,)).fetchone()
        if row is None:
            raise UnknownAgent(agent_id)
        doc = json.loads(row["doc"])
        return {**doc, "nodes": [global_as_text(n) for n in doc["nodes"]]} if doc.get("nodes") else doc

    def save(self, agent_id: str, doc: dict, note: str) -> int:
        if not ID_RE.match(agent_id):
            raise ValueError(f"bad agent id {agent_id!r}")
        now = _now()
        text = json.dumps(doc, indent=2)
        self._db.execute("BEGIN")
        try:
            version = self._db.execute(
                "INSERT INTO flow_agent_versions (agent_id, saved_at, note, doc) VALUES (?, ?, ?, ?)",
                (agent_id, now, note, text)).lastrowid
            self._db.execute("""
                INSERT INTO flow_agents (id, version_id, updated_at) VALUES (?, ?, ?)
                ON CONFLICT (id) DO UPDATE SET version_id = excluded.version_id, updated_at = excluded.updated_at""",
                (agent_id, version, now))
            self._db.execute("COMMIT")
        except Exception:
            self._db.execute("ROLLBACK")
            raise
        if self._mirror is not None:
            self._mirror.mkdir(parents=True, exist_ok=True)
            (self._mirror / f"{agent_id}.json").write_text(text + "\n")
        return version

    def versions(self, agent_id: str) -> list[dict]:
        if not self.exists(agent_id):
            raise UnknownAgent(agent_id)
        current = self._db.execute("SELECT version_id FROM flow_agents WHERE id = ?", (agent_id,)).fetchone()[0]
        rows = self._db.execute(
            "SELECT id, saved_at, note FROM flow_agent_versions WHERE agent_id = ? ORDER BY id DESC", (agent_id,))
        return [{**dict(r), "current": r["id"] == current} for r in rows]

    def version(self, agent_id: str, version_id: int) -> dict:
        row = self._db.execute("SELECT doc FROM flow_agent_versions WHERE agent_id = ? AND id = ?",
                               (agent_id, version_id)).fetchone()
        if row is None:
            raise UnknownVersion(version_id)
        return json.loads(row["doc"])

    def revert(self, agent_id: str, version_id: int) -> int:
        return self.save(agent_id, self.version(agent_id, version_id), f"reverted to version {version_id}")

    def seed(self, folder: Path) -> list[str]:
        """Import every agent file whose id the store does not have yet. Returns the ids imported.
        A file that is not JSON, or whose id does not match its name, is skipped (the folder is shared)."""
        added = []
        for path in sorted(Path(folder).glob("*.json")):
            if not ID_RE.match(path.stem) or self.exists(path.stem):
                continue
            try:
                doc = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if not isinstance(doc, dict) or doc.get("id", path.stem) != path.stem:
                continue
            self.save(path.stem, doc, f"imported from {path.name}")
            added.append(path.stem)
        return added


def open_store(path: Path | str = DB_PATH, seed_from: Path | None = None,
               mirror_dir: Path | str | None = MIRROR_DIR or None) -> SqliteAgentStore:
    """The store the server uses: the database file, seeded from the agents folder."""
    store = SqliteAgentStore(connect(path), mirror_dir)
    if seed_from is not None:
        store.seed(seed_from)
    return store


# ---- the process's store: the builder saves to it, the chat and voice shells read from it ----------

_default: AgentStore | None = None


def default_store() -> AgentStore:
    """Opened on first use and seeded from the agents folder."""
    global _default
    if _default is None:
        _default = open_store(seed_from=AGENTS_DIR)
    return _default


def use_store(store: AgentStore | None) -> None:
    """Swap the process's store (tests use an in-memory one); None opens the default again on next use."""
    global _default
    _default = store


def load_agent(agent_id: str) -> dict:
    """An agent's current version, validated and with defaults filled in. LookupError when there is none."""
    if not ID_RE.match(agent_id or ""):
        raise LookupError(f"no agent {agent_id!r}")
    try:
        return agents.load_agent(default_store().get(agent_id))
    except UnknownAgent:
        raise LookupError(f"no agent {agent_id!r}")


def load_version(agent_id: str, version_id: int | None = None) -> tuple[dict, int]:
    """One version of an agent, validated, and its id: the current one when ``version_id`` is None. For a shell
    that keeps a conversation on the version it started with. LookupError when there is no such version."""
    if not ID_RE.match(agent_id or ""):
        raise LookupError(f"no agent {agent_id!r}")
    try:
        if version_id is None:
            version_id = next(v["id"] for v in default_store().versions(agent_id) if v["current"])
        return agents.load_agent(default_store().version(agent_id, version_id)), version_id
    except (UnknownAgent, UnknownVersion):
        raise LookupError(f"no agent {agent_id!r}, version {version_id}")
