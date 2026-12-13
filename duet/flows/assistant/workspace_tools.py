"""What Pilot can do across every agent: see them all, read any one, and open or create the one to work on.

Pilot is the same assistant on the agents page and inside an agent. On the agents page its session has no
agent open (``session.agent_id`` is ""): these tools work there, and the rest ask it to open or create an
agent first (``Toolbox.no_agent``). Opening an agent moves the session onto it, so one conversation can look
across agents, pick one, change it, and go on to the next. The builder follows the move (the "agent" event).

A mixin of ``Toolbox`` (tools.py): it needs ``self.session``, ``self.store`` and ``self.save``.
"""

from __future__ import annotations

import re

from duet.flows.flow_config import ID_RE
from duet.flows.store import UnknownAgent
from duet.flows.suite import library

from .ops import blank_agent, compact


def free_id(store, name: str) -> str:
    """A lower_snake_case id from the name, with _2, _3... added while the id is taken (as the builder does)."""
    base = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "agent"
    if not base[0].isalpha():
        base = f"agent_{base}"
    agent_id, n = base, 2
    while store.exists(agent_id):
        agent_id, n = f"{base}_{n}", n + 1
    return agent_id


class WorkspaceTools:
    WORKSPACE_TOOLS = ("list_agents", "read_other_agent", "open_agent", "create_agent")

    async def list_agents(self) -> str:
        """Every saved agent: id, name, channels, size (steps, tools, knowledge bases), a line about what it
        does, when it was last saved, its test sets, and its latest test run's pass rate. Start here for any
        question across agents ("which agents have no tests", "which one books appointments")."""
        suite = library.default_suite()
        rows = []
        for a in self.store.list():
            runs = suite.runs(a["id"])
            latest = runs[0] if runs else None
            rows.append({**{k: a[k] for k in ("id", "name", "channels", "screen", "nodes", "tools",
                                               "knowledge_bases", "about", "updated_at")},
                         "test_sets": len(suite.sets(a["id"])),
                         "latest_run": latest and {"created": latest["created"], "status": latest["status"],
                                                   "pass_rate": (latest.get("overall") or {}).get("pass_rate")}})
        return compact({"open_now": self.session.agent_id or None, "agents": rows})

    async def read_other_agent(self, agent_id: str) -> str:
        """Any saved agent's full configuration, read only: to compare agents or borrow from one. To change
        an agent, open it with open_agent."""
        try:
            return compact(self.store.get(agent_id))
        except UnknownAgent:
            return f"There is no agent '{agent_id}'."

    async def open_agent(self, agent_id: str) -> str:
        """Work on this agent from now on: every other tool then reads and changes it, and the person's builder
        opens it. Changes you proposed on the agent open before are saved first (as when a turn ends)."""
        if agent_id == self.session.agent_id:
            return f"{agent_id} is already open."
        try:
            base = self.store.get(agent_id)
        except UnknownAgent:
            return f"There is no agent '{agent_id}'. list_agents shows them all."
        note = self._save_open()
        self.session.focus(agent_id, base, is_new=False)
        return f"Opened {base.get('name') or agent_id} ({agent_id}).{note} Read it with read_agent."

    async def create_agent(self, name: str) -> str:
        """Start a new, empty agent with this name and work on it: build it with propose. It is saved (and
        appears on the agents page) when your turn ends, if it passes check. Ask the person first if the
        brief leaves out what the agent is for."""
        name = name.strip()
        if not name:
            return "Give the agent a name."
        agent_id = free_id(self.store, name)
        if not ID_RE.match(agent_id):
            return f"'{name}' does not make a usable id; try a name with letters in it."
        note = self._save_open()
        self.session.focus(agent_id, blank_agent(agent_id, name), is_new=True)
        return f"Started {name} ({agent_id}), empty for now.{note}"

    def _save_open(self) -> str:
        """Save the open agent's proposals before moving on, so switching agents loses nothing."""
        if not (self.session.agent_id and self.session.ops and self.save):
            return ""
        saved = self.save()
        if saved:
            return f" Your changes to {self.session.agent_id} were saved first (version {saved['version']})."
        return (f" Your proposals for {self.session.agent_id} could not be saved (they did not pass check), "
                "so they were dropped; open it again to redo them.")
