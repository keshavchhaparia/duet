"""Everything the builder's routes and the build assistant do with tests, in one class over the two stores.

    suite = default_suite()
    suite.sets(agent_id)                          the agent's test sets (its file's own tests imported as one)
    await suite.generate_cases(agent_id, kinds)   drafts to review, each with its errors; nothing is saved
    suite.save_set(agent_id, name, cases)         a new set, or a new version of one (set_id=...)
    suite.start_run(agent_id, set_ids, persona_ids, modes, runs)   -> {run_id, total}, runs in the background
    suite.run_summary(run_id)                     status, progress and scores so far
    suite.compare_runs(run_a, run_b)              deltas and per-case flips
    suite.coverage(set_id) / suite.run_coverage(run_id)   which branches, endings, tool failures, options
                                                  and knowledge facts a set aims at, or a run reached
    await suite.generate_cases(agent_id, kinds, set_id=..., gaps=True)   drafts for what the set misses

The module-level functions at the bottom are the same calls on the process's default suite, for callers
that hold no suite of their own (the build assistant). Each takes an agent id or a loaded agent.

Errors a person can fix (an invalid case, a mode the agent cannot run in) raise ``SuiteError`` with every
problem as a sentence in ``errors``.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from loguru import logger

from duet.flows import agents
from duet.flows import store as agent_store
from duet.flows.flow_config import TERMINAL
from duet.flows.graph_turn import Stream, ToolCall
from duet.flows.harness.llm import JsonModel, openai_json
from duet.flows.harness.runner import UserFactory, mode_errors
from duet.flows.harness.store import git_sha
from duet.flows.harness.user import MODES
from duet.flows.mocks import mock_tool
from duet.flows.tools import failed

from . import scores
from .campaign import plan, run_campaign, run_meta, with_overrides
from . import coverage as cov
from .cases import case_warnings, from_agent_tests, normalize_case, set_errors
from .config import SuiteConfig
from .generate import GEN_KINDS, draft_from_play, generate_cases as write_cases
from .grading import DEFAULT_FAILURE_MODES
from .personas import normalize_persona, persona_errors
from .play import PlayError, Plays
from .store import RUNNING, STOPPED, SuiteStore, UnknownRun, UnknownSet

IMPORTED_PREFIX = "agent_tests_"   # the set holding an agent file's own tests: one per agent, kept in step


class SuiteError(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


class Suite:
    def __init__(self, agents: agent_store.AgentStore, store: SuiteStore, config: SuiteConfig | None = None, *,
                 llm: JsonModel = openai_json, stream: Stream | None = None, tool: ToolCall = mock_tool,
                 user: UserFactory | None = None, sha=git_sha):
        """``llm`` serves the simulated user, the judges and the case writer; ``stream`` is the agent's model
        (None: the engine's own); ``tool`` answers tools (default: their mocks). Tests pass fakes for all."""
        self.agents, self.store = agents, store
        self.config = config or SuiteConfig.from_env()
        self.llm, self.stream, self.tool, self.user, self.sha = llm, stream, tool, user, sha
        self._tasks: dict[str, asyncio.Task] = {}
        self.plays = Plays(self.config.play_sessions)

    # ---- agents and personas -------------------------------------------------------------------------

    def agent(self, agent: str | dict) -> tuple[dict, int | None]:
        """A loaded agent and its saved version (None for a dict that is not from the store)."""
        if isinstance(agent, dict):
            return agents.load_agent(agent), None
        try:
            doc = self.agents.get(agent)
        except agent_store.UnknownAgent:
            raise SuiteError([f"no agent '{agent}'"])
        version = next((v["id"] for v in self.agents.versions(agent) if v["current"]), None)
        return agents.load_agent(doc), version

    def personas(self) -> list[dict]:
        return self.store.personas()

    def library(self) -> dict[str, dict]:
        return {p["id"]: p for p in self.store.personas()}

    def save_persona(self, persona: dict, create: bool = False) -> dict:
        """``create``: a new persona, refused when the id is taken (so a new one never replaces another)."""
        p = normalize_persona(persona)
        errors = persona_errors(p)
        if create and self.store.persona(p["id"]) is not None:
            errors.append(f"a persona with the id '{p['id']}' already exists")
        if errors:
            raise SuiteError(errors)
        self.store.save_persona(p)
        return p

    def failure_modes(self, agent_id: str) -> list[str]:
        saved = self.store.agent_settings(agent_id)
        return list(saved["failure_modes"]) if saved and "failure_modes" in saved else list(DEFAULT_FAILURE_MODES)

    def save_failure_modes(self, agent_id: str, modes: list[str]) -> list[str]:
        clean = [str(m).strip() for m in modes if str(m).strip()]
        self.store.save_agent_settings(agent_id, {**(self.store.agent_settings(agent_id) or {}), "failure_modes": clean})
        return clean

    # ---- sets and cases --------------------------------------------------------------------------

    def sync_imported(self, agent_id: str) -> None:
        """The agent file's own tests as a set, saved again whenever they changed (so they keep running)."""
        loaded, _ = self.agent(agent_id)
        cases = from_agent_tests(loaded)
        set_id = IMPORTED_PREFIX + agent_id
        try:
            current = self.store.get_set(set_id)["cases"]
        except UnknownSet:
            current = None
        if not cases and current is not None:
            self.store.delete_set(set_id)   # the agent has no tests left: an old copy would only fail runs
        elif cases and cases != current:
            self.store.save_set(agent_id, {"name": "Agent file tests", "kind": "imported", "cases": cases,
                                           "description": "The tests written in the agent itself, kept in step with it."},
                                "imported from the agent's tests", set_id)

    def sets(self, agent_id: str) -> list[dict]:
        self.sync_imported(agent_id)
        return self.store.sets(agent_id)

    def get_set(self, set_id: str) -> dict:
        try:
            return self.store.get_set(set_id)
        except UnknownSet:
            raise SuiteError([f"no test set '{set_id}'"])

    def check_cases(self, agent_id: str, cases: list[dict]) -> tuple[list[dict], list[str]]:
        """The cases normalized, and everything wrong with them against the agent."""
        loaded, _ = self.agent(agent_id)
        clean = [normalize_case(c) for c in cases]
        return clean, set_errors(clean, loaded, set(self.library()))

    def save_set(self, agent_id: str, name: str, cases: list[dict], *, kind: str = "manual", description: str = "",
                 set_id: str | None = None, note: str = "") -> dict:
        """Validate, then save as a new set or a new version of ``set_id``. Returns {id, version}."""
        clean, errors = self.check_cases(agent_id, cases)
        if not str(name).strip():
            errors.insert(0, "the set needs a name")
        if set_id and set_id.startswith(IMPORTED_PREFIX):
            errors.insert(0, "this set follows the agent's own tests: edit them in the agent")
        elif set_id:
            owner = self.get_set(set_id)["agent_id"]
            if owner != agent_id:
                errors.insert(0, f"set {set_id} belongs to agent {owner}")
        if errors:
            raise SuiteError(errors)
        doc = {"name": str(name).strip(), "kind": kind, "description": description, "cases": clean}
        return self.store.save_set(agent_id, doc, note or ("saved" if set_id else "created"), set_id)

    def revert_set(self, set_id: str, version: int) -> dict:
        """Save an old version again as the newest, checked against the agent as it is now."""
        current = self.get_set(set_id)
        try:
            old = self.store.set_version(set_id, version)
        except UnknownSet:
            raise SuiteError([f"set {set_id} has no version {version}"])
        return self.save_set(current["agent_id"], old["name"], old["cases"], kind=old.get("kind") or "manual",
                             description=old.get("description", ""), set_id=set_id,
                             note=f"reverted to version {version}")

    def warnings(self, agent_id: str, cases: list[dict]) -> list[str]:
        """What would make each case grade unfairly, prefixed with its id (see ``cases.case_warnings``)."""
        loaded, _ = self.agent(agent_id)
        return [f"case {c['id']}: {w}" for c in (normalize_case(x) for x in cases) for w in case_warnings(c, loaded)]

    def coverage(self, set_id: str) -> dict:
        """What the set's cases aim at, item by item (see coverage.py)."""
        s = self.get_set(set_id)
        loaded, _ = self.agent(s["agent_id"])
        return cov.set_coverage(loaded, s["cases"])

    def run_coverage(self, run_id: str) -> dict:
        """What the run's conversations reached, item by item, against the agent as it is now."""
        run = self._run(run_id)
        loaded, _ = self.agent(run["meta"]["agent_id"])
        cases = {}
        for s in run["meta"]["sets"]:
            try:
                doc = self.store.set_version(s["id"], s["version"]) if s.get("version") else self.store.get_set(s["id"])
            except UnknownSet:
                continue   # a set deleted since: its conversations still count by path
            cases.update({f"{s['id']}/{c['id']}": c for c in doc["cases"]})
        return cov.run_coverage(loaded, run["rows"], cases)

    async def generate_cases(self, agent: str | dict, kinds: list[str] | tuple[str, ...] = GEN_KINDS, *,
                             per_kind: int | None = None, set_id: str | None = None, gaps: bool = False) -> list[dict]:
        """Drafts for review, each with ``errors`` and ``warnings``. ``set_id``: the set they will join, so their
        ids stay unique; with ``gaps``, coverage targets aim only at what that set does not cover yet."""
        loaded, _ = self.agent(agent)
        taken = {c["id"] for c in self.get_set(set_id)["cases"]} if set_id else set()
        only = {i["id"] for i in cov.gaps(self.coverage(set_id))} if set_id and gaps else None
        try:
            return await write_cases(loaded, list(kinds), llm=self.llm, config=self.config,
                                     persona_ids=set(self.library()), taken=taken, per_kind=per_kind, only=only)
        except ValueError as exc:
            raise SuiteError([str(exc)])

    # ---- a person plays the caller ----------------------------------------------------------------

    async def play_start(self, agent_id: str, mode: str, tool_overrides: dict | None = None,
                         start_values: dict | None = None) -> dict:
        """A live conversation with the agent's saved version, the person as the caller."""
        loaded, version = self.agent(agent_id)
        errors = mode_errors(loaded, [mode])
        tools = {t["id"] for t in loaded["tools"]}
        errors += [f"no tool '{t}' to override" for t in (tool_overrides or {}) if t not in tools]
        if errors:
            raise SuiteError(errors)
        play = await self.plays.start(loaded, version, mode, stream=self.stream,
                                      tool=with_overrides(self.tool, tool_overrides or {}),
                                      tool_overrides=tool_overrides, start_values=start_values)
        return play.view()

    async def play_say(self, play_id: str, text: str = "", values: dict | None = None, on_piece=None,
                       action: dict | None = None) -> dict:
        try:
            return (await self.plays.say(play_id, text, values, on_piece, action)).view()
        except PlayError as exc:
            raise SuiteError([str(exc)])

    def play_view(self, play_id: str) -> dict:
        try:
            return self.plays.get(play_id).view()
        except PlayError as exc:
            raise SuiteError([str(exc)])

    async def play_to_case(self, play_id: str, note: str = "", set_id: str | None = None) -> dict:
        """A draft case from the conversation, with ``errors`` and ``warnings``; nothing saved. ``note``: what
        should have happened, when the agent went wrong. ``set_id``: the set it will join, for a unique id."""
        return await self._draft_case(self.play_view(play_id), note, set_id)

    async def call_to_case(self, agent_id: str, call: dict, note: str = "", set_id: str | None = None) -> dict:
        """A draft case from a real conversation, as heard, like ``play_to_case``. ``call``: its ``transcript`` and, when
        it was saved, what the engine did. A tool that failed in it fails in the case too. Steps, tools and values the
        agent no longer has are left out: it may have changed since."""
        def items(key: str) -> list[dict]:
            return [x for x in call.get(key) or [] if isinstance(x, dict)] if isinstance(call.get(key), list) else []
        agent, _ = self.agent(agent_id)
        steps, known = {n["id"]: n["type"] for n in agent["nodes"]}, {t["id"] for t in agent["tools"]}
        path = call.get("path") if isinstance(call.get("path"), list) else []
        values = call.get("values") if isinstance(call.get("values"), dict) else {}
        tools = [{"tool": x["tool"], "args": x.get("args"), "result": x.get("result")} for x in items("tools") if x.get("tool") in known]
        turns = [{"role": "agent" if t.get("role") == "agent" else "user", "text": str(t.get("text") or "").strip()}
                 for t in items("transcript") if str(t.get("text") or "").strip()]
        ended = call.get("ended")
        played = {"agent_id": agent_id, "mode": "chat" if call.get("mode") == "chat" else "voice", "transcript": turns,
                  "path": [s for s in path if isinstance(s, str) and s in steps], "tools": tools,
                  "values": {k: v for k, v in values.items() if k in {x["id"] for x in agent["variables"]}},
                  "ended": ended if isinstance(ended, str) and steps.get(ended) in TERMINAL else None, "start_values": {},
                  "tool_overrides": {x["tool"]: x["result"] for x in tools if failed(x["result"])}}
        return await self._draft_case(played, note, set_id)

    async def _draft_case(self, played: dict, note: str, set_id: str | None) -> dict:
        if not any(t["role"] == "user" for t in played["transcript"]):
            raise SuiteError(["say something to the agent first"])
        loaded, _ = self.agent(played["agent_id"])
        taken = {c["id"] for c in self.get_set(set_id)["cases"]} if set_id else set()
        try:
            return await draft_from_play(loaded, played, note, llm=self.llm, config=self.config,
                                         persona_ids=set(self.library()), taken=taken)
        except ValueError as exc:
            raise SuiteError([str(exc)])

    # ---- runs ------------------------------------------------------------------------------------

    def _prepare(self, agent_id: str, set_ids: list[str] | None, persona_ids: list[str] | None,
                 modes: list[str] | None, runs: int, tag: str):
        loaded, version = self.agent(agent_id)
        modes = list(modes) if modes else [m for m in MODES if not mode_errors(loaded, [m])]
        errors = []
        if not 1 <= int(runs) <= self.config.max_runs:
            errors.append(f"runs must be a whole number from 1 to {self.config.max_runs}")
        all_sets = {s["id"] for s in self.sets(agent_id)}
        set_ids = list(set_ids) if set_ids else sorted(all_sets)
        errors += [f"no test set '{s}' for this agent" for s in set_ids if s not in all_sets]
        library = self.library()
        errors += [f"no persona '{p}'" for p in (persona_ids or []) if p not in library]
        if errors:
            raise SuiteError(errors)
        sets = [self.store.get_set(s) for s in set_ids]
        personas = [library[p] for p in persona_ids or []]
        items, errors = plan(loaded, sets, personas, library, modes, int(runs))
        if len(items) > self.config.max_conversations:
            errors.append(f"{len(items)} conversations is more than one run may hold ({self.config.max_conversations}): "
                          "choose fewer sets, personas, modes or runs")
        if errors:
            raise SuiteError(errors)
        meta = run_meta(loaded, version, sets, [p["id"] for p in personas] or sorted({i.persona["id"] for i in items}),
                        modes, int(runs), len(items), self.config, tag, self.sha())
        return loaded, items, meta

    async def run(self, agent_id: str, set_ids: list[str] | None = None, persona_ids: list[str] | None = None,
                  modes: list[str] | None = None, runs: int = 1, tag: str = "", on_row=None) -> dict:
        """Run and wait for it: {run_id, summary}."""
        loaded, items, meta = self._prepare(agent_id, set_ids, persona_ids, modes, runs, tag)
        self.store.create_run(meta)
        summary = await run_campaign(loaded, items, meta, self.failure_modes(agent_id), store=self.store,
                                     config=self.config, llm=self.llm, stream=self.stream, tool=self.tool,
                                     user=self.user, on_row=on_row)
        return {"run_id": meta["run_id"], "summary": summary}

    def start_run(self, agent_id: str, set_ids: list[str] | None = None, persona_ids: list[str] | None = None,
                  modes: list[str] | None = None, runs: int = 1, tag: str = "") -> dict:
        """Check and start a run in the background: {run_id, total}. Needs a running event loop."""
        loaded, items, meta = self._prepare(agent_id, set_ids, persona_ids, modes, runs, tag)
        self.store.create_run(meta)
        task = asyncio.create_task(run_campaign(loaded, items, meta, self.failure_modes(agent_id), store=self.store,
                                                config=self.config, llm=self.llm, stream=self.stream, tool=self.tool,
                                                user=self.user))
        self._tasks[meta["run_id"]] = task

        def forget(t: asyncio.Task) -> None:
            # The run's own row already says how it ended; this only keeps the log honest.
            self._tasks.pop(meta["run_id"], None)
            if not t.cancelled() and t.exception():
                logger.warning(f"[SUITE] run {meta['run_id']} failed: {t.exception()!r}")
        task.add_done_callback(forget)
        return {"run_id": meta["run_id"], "total": len(items)}

    def stop_run(self, run_id: str) -> bool:
        """Stop a run of this process. Marked stopped here too: a task cancelled before its first step never
        runs the code that would mark it, and the page would poll it for ever."""
        if self._run(run_id)["status"] != RUNNING:
            return False
        task = self._tasks.pop(run_id, None)
        if task:
            task.cancel()
        self.store.finish_run(run_id, STOPPED, scores.summarize(self.store.rows(run_id)))
        return True

    def runs(self, agent_id: str) -> list[dict]:
        return self.store.runs(agent_id)

    def latest_run(self, agent_id: str) -> dict | None:
        """The agent's newest test run in brief: {created, status, passed, conversations, pass_rate}, or None."""
        runs = self.runs(agent_id)
        if not runs:
            return None
        overall = runs[0].get("overall") or {}
        return {"created": runs[0]["created"], "status": runs[0]["status"], "passed": overall.get("passed"),
                "conversations": overall.get("conversations"), "pass_rate": overall.get("pass_rate")}

    def _run(self, run_id: str) -> dict:
        try:
            return self.store.run(run_id)
        except UnknownRun:
            raise SuiteError([f"no run '{run_id}'"])

    def run_summary(self, run_id: str) -> dict:
        """{meta, status, done, total, summary, rows}: rows without transcripts, scores so far while running."""
        run = self._run(run_id)
        light = [{k: v for k, v in r.items() if k not in ("transcript", "verdicts", "judge", "timings", "values")}
                 for r in run["rows"]]
        return {"meta": run["meta"], "status": run["status"], "done": len(run["rows"]), "total": run["meta"]["total"],
                "summary": run["summary"] or scores.summarize(run["rows"]), "rows": light}

    def conversation(self, run_id: str, seq: int) -> dict:
        """One conversation in full: transcript, path, checks, the judges' verdicts and reasons."""
        self._run(run_id)
        try:
            return self.store.row(run_id, seq)
        except UnknownRun:
            raise SuiteError([f"run '{run_id}' has no conversation {seq}"])

    def compare_runs(self, run_a: str, run_b: str) -> dict:
        return scores.compare(self._run(run_a), self._run(run_b))


# ---- the process's suite --------------------------------------------------------------------------

_default: Suite | None = None


def default_suite() -> Suite:
    """Over the builder's agent store and the same database file, opened on first use."""
    global _default
    if _default is None:
        path = Path(os.getenv("DUET_FLOWS_DB_PATH", agent_store.DB_PATH))
        _default = Suite(agent_store.default_store(), SuiteStore(agent_store.connect(path)))
    return _default


def use_suite(suite: Suite | None) -> None:
    """Swap the process's suite (tests use one over in-memory stores); None opens the default again."""
    global _default
    _default = suite


async def generate_cases(agent: str | dict, kinds: list[str] | tuple[str, ...] = GEN_KINDS, **kw) -> list[dict]:
    return await default_suite().generate_cases(agent, kinds, **kw)


def save_set(agent_id: str, name: str, cases: list[dict], **kw) -> dict:
    return default_suite().save_set(agent_id, name, cases, **kw)


def start_run(agent_id: str, set_ids: list[str] | None = None, persona_ids: list[str] | None = None,
              modes: list[str] | None = None, runs: int = 1, tag: str = "") -> dict:
    return default_suite().start_run(agent_id, set_ids, persona_ids, modes, runs, tag)


def run_summary(run_id: str) -> dict:
    return default_suite().run_summary(run_id)


def compare_runs(run_a: str, run_b: str) -> dict:
    return default_suite().compare_runs(run_a, run_b)
