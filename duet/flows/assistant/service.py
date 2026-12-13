"""Sessions, turns and saving: everything the router does, with no HTTP and no model library in it.

A turn runs in the background. It first brings the session up to the agent's latest saved version (the
proposed operations replay on top), then lets the runner drive the model with the session's tools, and
finally saves the draft if it changed and passes ``flow_config.validate``: a new version in the builder's
store, with the version before it named so the drawer can offer Undo (a revert, itself a version). A draft
that does not validate is not saved; it stays in the session for the next message to fix.

The runner is the only part that needs the optional dependencies (agent.py); tests pass their own.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable

from duet.flows.builder_api import errors_of
from duet.flows.store import AgentStore, UnknownAgent

from .config import AssistantConfig
from .document_tools import Documents, quarry_documents
from .ops import blank_agent
from .session import Session, Sessions, fingerprint
from .tools import Simulator, Toolbox, harness_simulator

# (session, toolbox, message) -> streams one turn, emitting "text", "tool" and "tool_result" events
Runner = Callable[[Session, Toolbox, str], Awaitable[None]]


class Refused(Exception):
    """A request the service will not do as it stands; the message says why, for the person."""


def default_runner(config: AssistantConfig) -> Runner:
    from .agent import make_runner   # imported here: it needs the optional "assistant" dependencies
    return make_runner(config)


class AssistantService:
    def __init__(self, config: AssistantConfig, runner: Runner | None = None,
                 simulator: Simulator = harness_simulator, documents: Documents | None | bool = False):
        self.config = config
        self.sessions = Sessions(config.sessions_dir)
        self._runner = runner
        self.custom_runner = runner is not None
        self.simulator = simulator
        self._documents = documents   # False: look them up from Duet's settings on first use

    @property
    def documents(self) -> Documents | None:
        """The Documents page's uploads, from Duet's settings, looked up once."""
        if self._documents is False:
            self._documents = quarry_documents()
        return self._documents

    @property
    def runner(self) -> Runner:
        if self._runner is None:
            self._runner = default_runner(self.config)
        return self._runner

    # ---- sessions --------------------------------------------------------------------------------

    def start(self, store: AgentStore, agent_id: str | None = None, new: dict | None = None) -> Session:
        """A session on a saved agent, or (``new``: {id, name}) on an agent the first save will create, or
        (neither) one on the agents page with no agent open yet: it opens or creates one when it needs to."""
        if not agent_id and not new:
            return self.sessions.new("", {}, is_new=False, home=True)
        if new:
            agent_id = str(new.get("id") or "")
            if store.exists(agent_id):
                raise Refused(f"an agent called {agent_id} already exists")
            return self.sessions.new(agent_id, blank_agent(agent_id, str(new.get("name") or agent_id)), is_new=True)
        try:
            return self.sessions.new(agent_id, store.get(agent_id), is_new=False)
        except UnknownAgent:
            raise Refused(f"there is no agent {agent_id}")

    def turn(self, store: AgentStore, s: Session, text: str, screen: dict | None = None) -> None:
        """Start one turn in the background. The drawer follows it on the event stream."""
        if s.busy:
            raise Refused("the assistant is still working on the last message")
        text = text.strip()
        if not text:
            raise Refused("empty message")
        message = f"<screen>{json.dumps(screen)}</screen>\n\n{text}" if screen else text
        s.busy = True
        s.emit("user", text=text)
        s.save()   # on disk at once, so a restart mid-turn can end it (Session.close_cut_turn)
        s.task = asyncio.create_task(self._run(store, s, message))

    def stop(self, s: Session) -> bool:
        if s.task and not s.task.done():
            s.task.cancel()
            return True
        return False

    def discard(self, s: Session) -> None:
        """Drop the draft's unsaved changes."""
        if s.busy:
            raise Refused("wait until the assistant has finished, or stop it")
        s.ops = []
        s.emit("discarded")
        s.save()

    async def _run(self, store: AgentStore, s: Session, message: str) -> None:
        try:
            self._catch_up(store, s)
            box = Toolbox(s, store, self.config, self.simulator, save=lambda: self.apply(store, s),
                          documents=self.documents)
            await self.runner(s, box, message)
            if s.ops:
                self.apply(store, s)
            s.emit("done")
        except asyncio.CancelledError:
            s.emit("error", text="Stopped. The draft keeps what was proposed before the stop.")
        except Exception as e:  # shown in the drawer; the session stays usable
            s.emit("error", text=f"{type(e).__name__}: {e}"[:600])
        finally:
            s.busy = False
            s.task = None
            s.save()

    def _catch_up(self, store: AgentStore, s: Session) -> None:
        """Work from the latest saved version: the person may have saved, or undone, since the last turn."""
        if s.is_new or not s.agent_id:
            return
        try:
            saved = store.get(s.agent_id)
        except UnknownAgent:
            raise Refused(f"the agent {s.agent_id} no longer exists")
        if fingerprint(saved) != s.base_fingerprint:
            s.rebase(saved)
            s.emit("status", text="Working from the latest saved version")

    # ---- saving ----------------------------------------------------------------------------------

    def apply(self, store: AgentStore, s: Session) -> dict | None:
        """Save the draft's applicable changes as a new version, if the draft validates. Emits "applied" or
        "not_applied" and returns the applied event (None when nothing was saved)."""
        if not s.agent_id:
            s.ops = []
            return None
        _, changes = s.draft()
        good = [c for c in changes if not c["error"]]
        if not good:
            s.ops = []
            return None
        if s.is_new and store.exists(s.agent_id):
            s.emit("not_applied", errors=[f"an agent called {s.agent_id} was created meanwhile"])
            return None
        if not s.is_new and fingerprint(store.get(s.agent_id)) != s.base_fingerprint:
            s.emit("not_applied", errors=["the agent was saved in the builder while the assistant worked; "
                                          "send another message and it will redo the changes on the new version"])
            return None
        draft, _ = s.draft([c["index"] for c in good])
        errors = errors_of(draft)
        if errors:
            s.emit("not_applied", errors=errors)
            return None
        undo_to = None if s.is_new else next(v["id"] for v in store.versions(s.agent_id) if v["current"])
        note = f"assistant: {good[0]['label']}" + (f" and {len(good) - 1} more" if len(good) > 1 else "")
        version = store.save(s.agent_id, draft, note[:200])
        event = s.emit("applied", agent_id=s.agent_id, created=s.is_new, version=version, undo_to=undo_to,
                       changes=[{k: c[k] for k in ("label", "why", "kind", "id")} for c in good],
                       touched=sorted({c["id"] for c in good if c["kind"] == "node" and c["after"] is not None}))
        # The saved version is the new base. Operations that could not apply changed nothing: dropped.
        s.rebase(store.get(s.agent_id))
        s.is_new = False
        s.ops = []
        s.save()
        return event
