"""Where runs are kept: one JSONL file per run under the data dir. The first line is the run's metadata
(``"kind": "meta"``: run id, agent version hash, git sha, models, settings); each later line is one
conversation's result (``"kind": "result"``), appended as it finishes, so a run cut short keeps what it did.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .config import REPO_ROOT


def agent_hash(agent: dict) -> str:
    """A short hash of the agent's configuration, tests left out: editing a test is not a new agent version."""
    body = json.dumps({k: v for k, v in agent.items() if k != "tests"}, sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()[:12]


def git_sha(root: Path = REPO_ROOT) -> str | None:
    """The checkout's commit, with "-dirty" when it has uncommitted changes; None outside a git checkout."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True,
                             text=True, check=True, timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True,
                               text=True, check=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return f"{sha}-dirty" if dirty else sha


def new_run_id(agent_id: str, now: datetime | None = None) -> str:
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{agent_id}-{secrets.token_hex(2)}"


@dataclass
class StoredRun:
    meta: dict
    rows: list[dict]


class RunFile:
    """An open run: rows are appended (and flushed) one at a time."""

    def __init__(self, path: Path, meta: dict):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"kind": "meta", **meta}) + "\n")

    def add(self, row: dict) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps({"kind": "result", **row}) + "\n")


class ResultsStore:
    def __init__(self, root: Path):
        self.root = Path(root)

    def open(self, meta: dict) -> RunFile:
        return RunFile(self.root / f"{meta['run_id']}.jsonl", meta)

    def path_of(self, ref: str) -> Path:
        """A run by id (a file in the data dir), or a path to a run file."""
        if ref.endswith(".jsonl") or "/" in ref:
            return Path(ref)
        return self.root / f"{ref}.jsonl"

    def load(self, ref: str) -> StoredRun:
        path = self.path_of(ref)
        if not path.exists():
            raise FileNotFoundError(f"no run {ref!r} (looked for {path})")
        meta, rows = {}, []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            kind = item.pop("kind", "result")
            if kind == "meta":
                meta = item
            else:
                rows.append(item)
        return StoredRun(meta, rows)

    def runs(self) -> list[dict]:
        """Every stored run's metadata, newest first."""
        out = []
        for path in sorted(self.root.glob("*.jsonl"), reverse=True):
            with path.open() as f:
                first = f.readline()
            if first.strip():
                meta = json.loads(first)
                if meta.pop("kind", None) == "meta":
                    out.append(meta)
        return out
