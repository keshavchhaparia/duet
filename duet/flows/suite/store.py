"""Where the suite keeps its data: in the builder's SQLite database, next to the agents and their versions.

    test sets      per agent; every save is a new version of the whole set (name, description, cases), so
                   an edit or a regenerated set can be undone the way an agent's save can
    personas       the library, seeded once with the built-in personas, then edited freely
    agent settings per agent: the failure modes checked on every conversation
    runs           one row per eval run (meta, status, summary) and one row per conversation, appended as
                   each finishes, so a run cut short keeps what it did

The store does not validate: the library and the routes check cases against the agent first. A run that
was still running when the process stopped is marked "interrupted" when the store opens again.
"""

from __future__ import annotations

import copy
import json
import secrets
import sqlite3
from datetime import UTC, datetime

from .personas import BUILTIN, normalize_persona

SCHEMA = """
CREATE TABLE IF NOT EXISTS suite_sets (
    id          TEXT PRIMARY KEY,
    agent_id    TEXT NOT NULL,
    version_id  INTEGER NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS suite_sets_by_agent ON suite_sets (agent_id);
CREATE TABLE IF NOT EXISTS suite_set_versions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    set_id      TEXT NOT NULL,
    saved_at    TEXT NOT NULL,
    note        TEXT NOT NULL,
    doc         TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS suite_personas (
    id          TEXT PRIMARY KEY,
    updated_at  TEXT NOT NULL,
    doc         TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS suite_seeded (
    what        TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS suite_agent_settings (
    agent_id    TEXT PRIMARY KEY,
    doc         TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS suite_runs (
    id          TEXT PRIMARY KEY,
    agent_id    TEXT NOT NULL,
    created     TEXT NOT NULL,
    status      TEXT NOT NULL,
    meta        TEXT NOT NULL,
    summary     TEXT
);
CREATE INDEX IF NOT EXISTS suite_runs_by_agent ON suite_runs (agent_id, created);
CREATE TABLE IF NOT EXISTS suite_run_rows (
    run_id      TEXT NOT NULL,
    seq         INTEGER NOT NULL,
    row         TEXT NOT NULL,
    PRIMARY KEY (run_id, seq)
);
"""

RUNNING, DONE, FAILED, STOPPED, INTERRUPTED = "running", "done", "failed", "stopped", "interrupted"


class UnknownSet(KeyError):
    pass


class UnknownRun(KeyError):
    pass


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(4)}"


class SuiteStore:
    def __init__(self, db: sqlite3.Connection):
        self._db = db
        db.executescript(SCHEMA)
        self._seed_personas()
        db.execute("UPDATE suite_runs SET status = ? WHERE status = ?", (INTERRUPTED, RUNNING))

    def _tx(self, statements: list[tuple[str, tuple]]) -> None:
        self._db.execute("BEGIN")
        try:
            for sql, args in statements:
                self._db.execute(sql, args)
            self._db.execute("COMMIT")
        except Exception:
            self._db.execute("ROLLBACK")
            raise

    # ---- test sets ------------------------------------------------------------------------------

    def sets(self, agent_id: str) -> list[dict]:
        """[{id, name, kind, description, cases: n, version, updated_at}], oldest first."""
        rows = self._db.execute("""
            SELECT s.id, s.version_id, s.updated_at, v.doc FROM suite_sets s
            JOIN suite_set_versions v ON v.id = s.version_id WHERE s.agent_id = ? ORDER BY s.rowid""", (agent_id,))
        out = []
        for r in rows:
            doc = json.loads(r["doc"])
            out.append({"id": r["id"], "name": doc["name"], "kind": doc.get("kind", ""),
                        "description": doc.get("description", ""), "cases": len(doc["cases"]),
                        "version": r["version_id"], "updated_at": r["updated_at"]})
        return out

    def get_set(self, set_id: str) -> dict:
        """{id, agent_id, version, name, kind, description, cases}."""
        r = self._db.execute("""
            SELECT s.id, s.agent_id, s.version_id, v.doc FROM suite_sets s
            JOIN suite_set_versions v ON v.id = s.version_id WHERE s.id = ?""", (set_id,)).fetchone()
        if r is None:
            raise UnknownSet(set_id)
        return {"id": r["id"], "agent_id": r["agent_id"], "version": r["version_id"], **json.loads(r["doc"])}

    def save_set(self, agent_id: str, doc: dict, note: str, set_id: str | None = None) -> dict:
        """Save ``{name, kind, description, cases}`` as a new version of ``set_id`` (a new set when None).
        Returns {id, version}."""
        set_id = set_id or new_id("set")
        body = {"name": doc["name"], "kind": doc.get("kind", ""), "description": doc.get("description", ""),
                "cases": doc["cases"]}
        now = _now()
        self._db.execute("BEGIN")
        try:
            existing = self._db.execute("SELECT agent_id FROM suite_sets WHERE id = ?", (set_id,)).fetchone()
            if existing is not None and existing["agent_id"] != agent_id:
                raise ValueError(f"set {set_id} belongs to agent {existing['agent_id']}")
            version = self._db.execute("INSERT INTO suite_set_versions (set_id, saved_at, note, doc) VALUES (?, ?, ?, ?)",
                                       (set_id, now, note, json.dumps(body))).lastrowid
            self._db.execute("""
                INSERT INTO suite_sets (id, agent_id, version_id, updated_at) VALUES (?, ?, ?, ?)
                ON CONFLICT (id) DO UPDATE SET version_id = excluded.version_id, updated_at = excluded.updated_at""",
                             (set_id, agent_id, version, now))
            self._db.execute("COMMIT")
        except Exception:
            self._db.execute("ROLLBACK")
            raise
        return {"id": set_id, "version": version}

    def set_versions(self, set_id: str) -> list[dict]:
        """[{id, saved_at, note, cases, current}], newest first."""
        current = self.get_set(set_id)["version"]
        rows = self._db.execute("SELECT id, saved_at, note, doc FROM suite_set_versions WHERE set_id = ? ORDER BY id DESC",
                                (set_id,))
        return [{"id": r["id"], "saved_at": r["saved_at"], "note": r["note"], "cases": len(json.loads(r["doc"])["cases"]),
                 "current": r["id"] == current} for r in rows]

    def set_version(self, set_id: str, version: int) -> dict:
        r = self._db.execute("SELECT doc FROM suite_set_versions WHERE set_id = ? AND id = ?", (set_id, version)).fetchone()
        if r is None:
            raise UnknownSet(f"{set_id}@{version}")
        return {"id": set_id, "version": version, **json.loads(r["doc"])}

    def delete_set(self, set_id: str) -> None:
        """The set leaves the list; its versions stay, so runs that used it can still show its cases."""
        if self._db.execute("DELETE FROM suite_sets WHERE id = ?", (set_id,)).rowcount == 0:
            raise UnknownSet(set_id)

    # ---- personas -------------------------------------------------------------------------------

    def _seed_personas(self) -> None:
        """The built-in personas, once: after that a deleted or edited one stays as the person left it."""
        if self._db.execute("SELECT 1 FROM suite_seeded WHERE what = 'personas'").fetchone():
            return
        now = _now()
        self._tx([("INSERT OR IGNORE INTO suite_personas (id, updated_at, doc) VALUES (?, ?, ?)",
                   (p["id"], now, json.dumps(normalize_persona(p)))) for p in BUILTIN]
                 + [("INSERT INTO suite_seeded (what) VALUES ('personas')", ())])

    def personas(self) -> list[dict]:
        rows = self._db.execute("SELECT doc FROM suite_personas ORDER BY rowid")
        return [json.loads(r["doc"]) for r in rows]

    def persona(self, persona_id: str) -> dict | None:
        r = self._db.execute("SELECT doc FROM suite_personas WHERE id = ?", (persona_id,)).fetchone()
        return json.loads(r["doc"]) if r else None

    def save_persona(self, persona: dict) -> None:
        p = normalize_persona(persona)
        self._db.execute("""INSERT INTO suite_personas (id, updated_at, doc) VALUES (?, ?, ?)
                            ON CONFLICT (id) DO UPDATE SET updated_at = excluded.updated_at, doc = excluded.doc""",
                         (p["id"], _now(), json.dumps(p)))

    def delete_persona(self, persona_id: str) -> bool:
        return self._db.execute("DELETE FROM suite_personas WHERE id = ?", (persona_id,)).rowcount > 0

    # ---- per-agent settings ------------------------------------------------------------------------

    def agent_settings(self, agent_id: str) -> dict | None:
        r = self._db.execute("SELECT doc FROM suite_agent_settings WHERE agent_id = ?", (agent_id,)).fetchone()
        return json.loads(r["doc"]) if r else None

    def save_agent_settings(self, agent_id: str, doc: dict) -> None:
        self._db.execute("""INSERT INTO suite_agent_settings (agent_id, doc) VALUES (?, ?)
                            ON CONFLICT (agent_id) DO UPDATE SET doc = excluded.doc""", (agent_id, json.dumps(doc)))

    # ---- runs -----------------------------------------------------------------------------------

    def create_run(self, meta: dict) -> None:
        self._db.execute("INSERT INTO suite_runs (id, agent_id, created, status, meta) VALUES (?, ?, ?, ?, ?)",
                         (meta["run_id"], meta["agent_id"], meta["created"], RUNNING, json.dumps(meta)))

    def add_row(self, run_id: str, row: dict) -> int:
        """Append one conversation's result; returns its sequence number in the run."""
        self._db.execute("BEGIN IMMEDIATE")
        try:
            seq = self._db.execute("SELECT COALESCE(MAX(seq), -1) + 1 FROM suite_run_rows WHERE run_id = ?",
                                   (run_id,)).fetchone()[0]
            self._db.execute("INSERT INTO suite_run_rows (run_id, seq, row) VALUES (?, ?, ?)",
                             (run_id, seq, json.dumps({**row, "seq": seq})))
            self._db.execute("COMMIT")
        except Exception:
            self._db.execute("ROLLBACK")
            raise
        return seq

    def finish_run(self, run_id: str, status: str, summary: dict | None, error: str = "") -> None:
        meta = self.run_meta(run_id)
        if error:
            meta["error"] = error
        self._db.execute("UPDATE suite_runs SET status = ?, summary = ?, meta = ? WHERE id = ?",
                         (status, json.dumps(summary) if summary is not None else None, json.dumps(meta), run_id))

    def run_meta(self, run_id: str) -> dict:
        r = self._db.execute("SELECT meta FROM suite_runs WHERE id = ?", (run_id,)).fetchone()
        if r is None:
            raise UnknownRun(run_id)
        return json.loads(r["meta"])

    def run(self, run_id: str) -> dict:
        """{meta, status, summary, rows} with every row in full."""
        r = self._db.execute("SELECT meta, status, summary FROM suite_runs WHERE id = ?", (run_id,)).fetchone()
        if r is None:
            raise UnknownRun(run_id)
        return {"meta": json.loads(r["meta"]), "status": r["status"],
                "summary": json.loads(r["summary"]) if r["summary"] else None, "rows": self.rows(run_id)}

    def rows(self, run_id: str) -> list[dict]:
        return [json.loads(x["row"]) for x in
                self._db.execute("SELECT row FROM suite_run_rows WHERE run_id = ? ORDER BY seq", (run_id,))]

    def row(self, run_id: str, seq: int) -> dict:
        r = self._db.execute("SELECT row FROM suite_run_rows WHERE run_id = ? AND seq = ?", (run_id, seq)).fetchone()
        if r is None:
            raise UnknownRun(f"{run_id}#{seq}")
        return json.loads(r["row"])

    def runs(self, agent_id: str) -> list[dict]:
        """[{run_id, created, status, tag, sets, personas, modes, total, summary}], newest first."""
        out = []
        for r in self._db.execute("SELECT meta, status, summary FROM suite_runs WHERE agent_id = ? ORDER BY created DESC",
                                  (agent_id,)):
            meta = json.loads(r["meta"])
            summary = json.loads(r["summary"]) if r["summary"] else None
            done = self._db.execute("SELECT COUNT(*) FROM suite_run_rows WHERE run_id = ?", (meta["run_id"],)).fetchone()[0]
            out.append({**{k: copy.deepcopy(meta.get(k)) for k in
                           ("run_id", "created", "tag", "sets", "personas", "modes", "runs", "total", "agent_version",
                            "git_sha", "models")},
                        "status": r["status"], "done": done, "overall": (summary or {}).get("overall")})
        return out
