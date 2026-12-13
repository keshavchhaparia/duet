"""One assistant session: the agent it works on, the draft it builds, and everything it did.

The draft is never a copy of the agent that drifts: it is the base (the saved version the session started
from, or last saved itself) plus the list of proposed operations (ops.py), rebuilt on demand. Each session
is one JSON file, so a restart loses the model's conversation thread but not the draft or the event log the
drawer shows. The folder is passed in (``Sessions``), and the last simulation is kept so the assistant can
explain it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from pathlib import Path

from .ops import apply_ops, touched_nodes


def fingerprint(agent: dict) -> str:
    """Which saved version a draft is based on: a hash of the agent as saved."""
    return hashlib.sha256(json.dumps(agent, sort_keys=True).encode()).hexdigest()[:16]


class Session:
    SAVED = ("id", "agent_id", "base", "base_fingerprint", "is_new", "ops", "events", "created", "last_simulation",
             "home")

    def __init__(self, agent_id: str, base: dict, is_new: bool, folder: Path, sid: str | None = None,
                 home: bool = False):
        self.id = sid or uuid.uuid4().hex[:12]
        self.agent_id = agent_id      # "" while no agent is open (a session started on the agents page)
        self.home = home              # started on the agents page, so it is listed there
        self.base = base
        self.base_fingerprint = fingerprint(base)
        self.is_new = is_new          # the agent does not exist yet: the first save creates it
        self.ops: list[dict] = []
        self.events: list[dict] = []
        self.created = time.time()
        self.last_simulation: list[dict] = []   # the rows of the last simulate call, for read_simulation
        self.busy = False
        self.task: asyncio.Task | None = None
        self._folder = Path(folder)
        self._wake = asyncio.Event()

    # ---- the draft -------------------------------------------------------------------------------

    def draft(self, accepted: list[int] | None = None) -> tuple[dict, list[dict]]:
        """The base with every proposed operation applied (or only the ``accepted`` ones)."""
        keep = None if accepted is None else set(accepted)
        ops = self.ops if keep is None else [op for i, op in enumerate(self.ops) if i in keep]
        return apply_ops(self.base, ops)

    def add_ops(self, ops: list[dict]) -> None:
        self.ops.extend(ops)
        self.save()

    def drop_ops(self, indexes: list[int]) -> None:
        drop = set(indexes)
        self.ops = [op for i, op in enumerate(self.ops) if i not in drop]
        self.save()

    def focus(self, agent_id: str, base: dict, is_new: bool) -> None:
        """Work on another agent from now on: its saved version (or a blank one) is the base, with no proposals."""
        self.agent_id, self.is_new, self.ops = agent_id, is_new, []
        self.rebase(base)
        self.emit("agent", agent_id=agent_id, name=base.get("name") or agent_id, is_new=is_new)
        self.save()

    def rebase(self, base: dict) -> None:
        """Start the draft from ``base`` (a newer saved version); the proposed operations replay on top."""
        self.base, self.base_fingerprint = base, fingerprint(base)

    def review(self) -> dict:
        draft, changes = self.draft()
        return {"session": self.id, "agent_id": self.agent_id, "is_new": self.is_new, "busy": self.busy,
                "base": self.base, "draft": draft, "ops": self.ops, "changes": changes,
                "touched": touched_nodes(changes)}

    def summary(self) -> dict:
        turns = sum(e["type"] == "user" for e in self.events)
        first = next((e["text"] for e in self.events if e["type"] == "user"), "")
        return {"session": self.id, "agent_id": self.agent_id, "is_new": self.is_new, "created": self.created,
                "turns": turns, "first": first, "busy": self.busy, "home": self.home}

    # ---- events: what the drawer shows while a turn runs ------------------------------------------

    def emit(self, type_: str, **data) -> dict:
        event = {"seq": len(self.events), "t": round(time.time(), 3), "type": type_, **data}
        self.events.append(event)
        self._wake.set()
        self._wake = asyncio.Event()
        return event

    async def wait(self, after_seq: int, timeout: float) -> None:
        """Until there is an event after ``after_seq``, or ``timeout`` seconds pass."""
        if len(self.events) > after_seq + 1:
            return
        try:
            await asyncio.wait_for(self._wake.wait(), timeout)
        except asyncio.TimeoutError:
            pass

    # ---- on disk ---------------------------------------------------------------------------------

    def save(self) -> None:
        self._folder.mkdir(parents=True, exist_ok=True)
        state = {k: getattr(self, k) for k in self.SAVED}
        (self._folder / f"{self.id}.json").write_text(json.dumps(state, indent=1))

    @classmethod
    def from_file(cls, path: Path) -> "Session":
        state = json.loads(path.read_text())
        s = cls(state["agent_id"], state["base"], state["is_new"], path.parent, state["id"])
        for key in cls.SAVED:
            if key in state:
                setattr(s, key, state[key])
        s.close_cut_turn()
        return s

    def close_cut_turn(self) -> None:
        """A session read from disk runs nothing in this process. A turn whose last event is not its end was
        cut off by a restart: end it, so the drawer stops showing it as working."""
        last_user = max((i for i, e in enumerate(self.events) if e["type"] == "user"), default=-1)
        if last_user >= 0 and not any(e["type"] in ("done", "error") for e in self.events[last_user:]):
            self.emit("error", text="The server restarted while I was working, so this turn stopped, with any test "
                                    "run it started. Changes from this turn were not saved. I still have our "
                                    "conversation: say carry on and I will pick up from where I stopped.")
            self.save()


class Sessions:
    """Every session, on disk in one folder and cached in memory once opened."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self._open: dict[str, Session] = {}

    def new(self, agent_id: str, base: dict, is_new: bool, home: bool = False) -> Session:
        s = Session(agent_id, base, is_new, self.folder, home=home)
        self._open[s.id] = s
        s.save()
        return s

    def get(self, sid: str) -> Session | None:
        if sid in self._open:
            return self._open[sid]
        path = self.folder / f"{sid}.json"
        if not sid.isalnum() or not path.exists():
            return None
        self._open[sid] = Session.from_file(path)
        return self._open[sid]

    def for_agent(self, agent_id: str) -> list[dict]:
        """Summaries of the agent's sessions, newest first (including one started on the agents page that
        has since opened this agent, so the conversation carries on there)."""
        return self._listed(lambda s: s.agent_id == agent_id)

    def for_home(self) -> list[dict]:
        """Summaries of the sessions started on the agents page, newest first, whatever agent they work on now."""
        return self._listed(lambda s: s.home)

    def _listed(self, keep) -> list[dict]:
        out = []
        for path in self.folder.glob("*.json"):
            s = self.get(path.stem)
            if s and keep(s):
                out.append(s.summary())
        return sorted(out, key=lambda x: x["created"], reverse=True)
