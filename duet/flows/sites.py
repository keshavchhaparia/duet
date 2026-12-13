"""Websites an agent is embedded in: each has a site key the embed script carries (data-site-key).

    SiteStore   the sites, in the builder's database (the same file as the agents, store.DB_PATH)

A site names the flow agent its embed talks to, the panel's title, and the origins allowed to use the key
(empty: any origin, for local demos). The builder's Website panel creates and edits them (embed.py routes).
Sites listed in the seed file (``DUET_EMBED_SITES_FILE``) are imported once on first use, so a shipped
demo key works on a fresh database; after that the database wins, as with agents.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .common import env
from .store import DB_PATH, ROOT, connect

SEED_FILE = Path(env("DUET_EMBED_SITES_FILE", str(ROOT / "experiments" / "flows" / "embed_sites.json")))
KEY_BYTES = 12   # a site key's randomness: it is not a secret (it sits in the page), only hard to guess

SCHEMA = """
CREATE TABLE IF NOT EXISTS embed_sites (
    key         TEXT PRIMARY KEY,
    agent_id    TEXT NOT NULL,
    title       TEXT NOT NULL DEFAULT '',
    origins     TEXT NOT NULL DEFAULT '[]',
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS embed_sites_by_agent ON embed_sites (agent_id);
"""


class UnknownSite(KeyError):
    pass


def clean_origins(origins) -> list[str]:
    """Origins as the browser sends them: scheme://host[:port], no path or trailing slash, no duplicates."""
    out = []
    for o in origins or []:
        o = str(o).strip().rstrip("/")
        if o and o not in out:
            out.append(o)
    return out


def _row(r: sqlite3.Row) -> dict:
    return {"key": r["key"], "agent_id": r["agent_id"], "title": r["title"], "origins": json.loads(r["origins"]),
            "created_at": r["created_at"]}


class SiteStore:
    def __init__(self, db: sqlite3.Connection):
        self._db = db
        db.executescript(SCHEMA)

    def get(self, key: str) -> dict:
        r = self._db.execute("SELECT * FROM embed_sites WHERE key = ?", (key,)).fetchone()
        if r is None:
            raise UnknownSite(key)
        return _row(r)

    def for_agent(self, agent_id: str) -> list[dict]:
        rows = self._db.execute("SELECT * FROM embed_sites WHERE agent_id = ? ORDER BY created_at", (agent_id,))
        return [_row(r) for r in rows]

    def counts(self) -> dict[str, int]:
        """How many websites each agent is on (agents on none are left out)."""
        rows = self._db.execute("SELECT agent_id, COUNT(*) AS n FROM embed_sites GROUP BY agent_id")
        return {r["agent_id"]: r["n"] for r in rows}

    def create(self, agent_id: str, title: str = "", origins=(), key: str | None = None) -> dict:
        key = key or secrets.token_urlsafe(KEY_BYTES)
        self._db.execute("INSERT INTO embed_sites (key, agent_id, title, origins, created_at) VALUES (?, ?, ?, ?, ?)",
                         (key, agent_id, title.strip(), json.dumps(clean_origins(origins)),
                          datetime.now(timezone.utc).isoformat(timespec="milliseconds")))
        return self.get(key)

    def update(self, key: str, title: str, origins) -> dict:
        self.get(key)
        self._db.execute("UPDATE embed_sites SET title = ?, origins = ? WHERE key = ?",
                         (title.strip(), json.dumps(clean_origins(origins)), key))
        return self.get(key)

    def delete(self, key: str) -> None:
        self.get(key)
        self._db.execute("DELETE FROM embed_sites WHERE key = ?", (key,))

    def seed(self, path: Path) -> list[str]:
        """Import the seed file's sites whose keys are not in the database yet. Missing file: nothing."""
        try:
            sites = json.loads(Path(path).read_text())
        except FileNotFoundError:
            return []
        added = []
        for key, s in sites.items():
            if isinstance(s, dict) and s.get("agent_id") and not self._exists(key):
                self.create(s["agent_id"], s.get("title") or "", s.get("origins") or [], key=key)
                added.append(key)
        return added

    def _exists(self, key: str) -> bool:
        return self._db.execute("SELECT 1 FROM embed_sites WHERE key = ?", (key,)).fetchone() is not None


_default: SiteStore | None = None


def default_sites() -> SiteStore:
    """Opened on first use, in the builder's database, and seeded from the seed file."""
    global _default
    if _default is None:
        _default = SiteStore(connect(DB_PATH))
        _default.seed(SEED_FILE)
    return _default


def use_sites(store: SiteStore | None) -> None:
    """Swap the process's site store (tests use an in-memory one); None opens the default again."""
    global _default
    _default = store
