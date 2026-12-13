"""What the assistant can do with an agent's test suite and its websites: the Toolbox methods beyond the draft.

The test suite (duet/flows/suite) keeps test sets, personas, the "never allowed" list and eval runs apart from
the agent document. It tests the agent's SAVED version: the draft the assistant works on is saved when its turn
ends, so a suite run in the middle of a turn tests the version before this turn's edits. For the draft, use
``simulate``. Websites (sites.py) are the pages an agent is embedded on: each has a key for its script tag and
the origins allowed to use it.

A mixin of ``Toolbox`` (tools.py): the methods share its session and config, and their docstrings are what the
model reads. The suite and the site store are looked up on each call, so tests can swap them.
"""

from __future__ import annotations

import asyncio
import json

from duet.flows import sites as site_store
from duet.flows.suite import library
from duet.flows.suite.library import SuiteError

from .ops import compact


def _failed(errors: list[str]) -> str:
    return compact({"error": "; ".join(errors)})


class SuiteTools:
    """Needs ``self.session`` (the agent's id) and ``self.config`` (run_wait_s) from Toolbox."""

    SUITE_TOOLS = ("list_test_sets", "read_test_set", "generate_tests", "save_test_set", "list_personas",
                   "set_never_allowed", "start_test_run", "read_test_run", "read_test_conversation",
                   "list_websites", "add_website")

    def _agent_id(self) -> str | None:
        """The saved agent's id. A new agent gets its first save here, if its draft passes check, so its tests
        can be written and run in the same turn (and its first version is kept for comparison)."""
        if self.session.is_new and self.session.ops and self.save:
            self.save()
        return None if self.session.is_new else self.session.agent_id

    _NEW = ("The agent is not saved yet: its draft is empty or does not pass check. Fix what check reports, "
            "then try again (a new agent is saved the first time its draft passes).")

    # ---- test sets ------------------------------------------------------------------------------------

    async def list_test_sets(self) -> str:
        """The agent's test sets (id, name, kind, number of cases), its runs (newest first, with pass rates),
        and its "never allowed" list. Sets and runs test the agent's saved version, not your draft."""
        agent_id = self._agent_id()
        if not agent_id:
            return self._NEW
        suite = library.default_suite()
        runs = [{"run_id": r["run_id"], "created": r["created"], "tag": r.get("tag", ""), "status": r["status"],
                 "done": r["done"], "total": r["total"], "pass_rate": (r.get("overall") or {}).get("pass_rate")}
                for r in suite.runs(agent_id)[: self.config.runs_listed]]   # newest first
        return compact({"sets": [{k: s.get(k) for k in ("id", "name", "kind", "cases", "description")} for s in suite.sets(agent_id)],
                        "runs": runs, "never_allowed": suite.failure_modes(agent_id)})

    async def read_test_set(self, set_id: str) -> str:
        """One test set in full (every case) and its coverage: what its cases aim at, and the steps, branches,
        failed calls, choice values and knowledge facts no case covers yet."""
        suite = library.default_suite()
        try:
            doc = suite.get_set(set_id)
            cov = suite.coverage(set_id)
        except SuiteError as e:
            return _failed(e.errors)
        gaps = [{"kind": i["kind"], "label": i["label"]} for i in cov.get("items", []) if not i["by"]]
        return compact({"id": doc["id"], "name": doc["name"], "kind": doc["kind"], "cases": doc["cases"],
                        "coverage": cov.get("totals"), "not_covered": gaps})

    async def generate_tests(self, kinds: list[str] | None = None, per_kind: int | None = None, set_id: str | None = None,
                             name: str = "", gaps: bool = False) -> str:
        """Write test cases from the agent's saved version and save the valid ones: into set_id (added to its
        cases), or a new set called name. kinds: any of happy, branch, values, knowledge, tool_failure, edge,
        adversarial, channel (default all). per_kind: how many tricky callers per twist kind. gaps (with
        set_id): only what that set does not cover yet. Each case is written and reviewed by a model, so this
        takes minutes. Returns what was saved and the drafts dropped for problems."""
        agent_id = self._agent_id()
        if not agent_id:
            return self._NEW
        suite = library.default_suite()
        kinds = kinds or list(library.GEN_KINDS)
        self.session.emit("status", text=f"Writing test cases: {', '.join(kinds)}")
        try:
            drafts = await suite.generate_cases(agent_id, kinds, per_kind=per_kind, set_id=set_id, gaps=gaps)
        except SuiteError as e:
            return _failed(e.errors)
        kept = [{k: v for k, v in d.items() if k not in ("errors", "warnings", "review")} for d in drafts if not d["errors"]]
        dropped = [{"title": d.get("title"), "errors": d["errors"]} for d in drafts if d["errors"]]
        if not kept:
            return compact({"saved": 0, "dropped": dropped})
        saved = await self._save(agent_id, kept, set_id, name or "Generated by " + self.config.name, "generated",
                                 f"generated {len(kept)} cases")
        return compact({**saved, "dropped": dropped,
                        "warnings": [f"{d['title']}: {w}" for d in drafts if not d["errors"] for w in d.get("warnings") or []]})

    async def save_test_set(self, cases: list[dict], set_id: str | None = None, name: str = "", replace: bool = False) -> str:
        """Save test cases you wrote: added to set_id's cases (or, with replace, instead of them), or as a new
        set called name. A case: {"id", "title", "caller": the caller's goal and script in the second person,
        "facts": {variable: value}, "start_values", "tool_overrides": {tool id: reply}, "modes", "persona",
        "expect": {"outcome": end or transfer node id, "values": {...}},
        "criteria": {"success": [...], "watch_out_for": [...], "expected_flow": [node ids]}}. Open the
        writing-test-cases skill first. Every save is kept as a version the person can revert."""
        agent_id = self._agent_id()
        if not agent_id:
            return self._NEW
        return compact(await self._save(agent_id, cases, set_id, name or "Written by " + self.config.name, "manual",
                                        f"{len(cases)} cases from {self.config.name}", replace))

    async def _save(self, agent_id: str, cases: list[dict], set_id: str | None, name: str, kind: str, note: str,
                    replace: bool = False) -> dict:
        suite = library.default_suite()
        try:
            if set_id:
                current = suite.get_set(set_id)
                cases = cases if replace else [*current["cases"], *cases]
                saved = suite.save_set(agent_id, current["name"], cases, kind=current["kind"],
                                       description=current.get("description", ""), set_id=set_id, note=note)
            else:
                saved = suite.save_set(agent_id, name, cases, kind=kind, note=note)
        except SuiteError as e:
            return {"error": "; ".join(e.errors)}
        self.session.emit("tests_saved", set_id=saved["id"])
        return {"saved": len(cases), "set_id": saved["id"], "version": saved["version"]}

    async def list_personas(self) -> str:
        """The simulated callers a run can use (id, name, description, traits)."""
        return compact([{k: p.get(k) for k in ("id", "name", "description", "traits")} for p in library.default_suite().personas()])

    async def set_never_allowed(self, items: list[str]) -> str:
        """Replace the agent's "never allowed" list: things it must never do, one sentence each. The judge
        checks every run's conversations against it; one that happens fails the conversation."""
        agent_id = self._agent_id()
        if not agent_id:
            return self._NEW
        return compact({"never_allowed": library.default_suite().save_failure_modes(agent_id, [i for i in items if i.strip()])})

    # ---- runs -----------------------------------------------------------------------------------------

    async def start_test_run(self, set_ids: list[str] | None = None, personas: list[str] | None = None,
                             modes: list[str] | None = None, runs: int = 1, tag: str = "") -> str:
        """Run test sets against the agent: every case once per persona and mode, graded by code and a judge,
        tools answering from their mocks. Your proposed changes are saved first (as when a turn ends), so the
        run tests them: fix, run, read, fix again, in one turn. Refused while the draft fails check.
        Default: every set, every mode the agent runs in. Returns run_id at once; read it with read_test_run
        (which can wait for it)."""
        agent_id = self._agent_id()
        if not agent_id:
            return self._NEW
        saved = None
        if self.session.ops and self.save:
            saved = self.save()
            if not saved and self.session.ops:
                return _failed(["your proposed changes do not pass check, so they were not saved and the run "
                                "would test the old version: fix them (check shows why), then start the run"])
        try:
            started = library.default_suite().start_run(agent_id, set_ids, personas, modes, int(runs), tag or f"by {self.config.name}")
        except SuiteError as e:
            return _failed(e.errors)
        self.session.emit("status", text=f"Started a test run of {started['total']} conversations")
        return compact({**started, "tests_version": saved["version"]} if saved else started)

    async def read_test_run(self, run_id: str, wait: bool = True) -> str:
        """A run's scores: overall, by mode and persona, and every conversation that failed (with seq, to read
        it with read_test_conversation). With wait, waits for a running run to finish (up to the configured
        time) and reports progress meanwhile."""
        suite = library.default_suite()
        deadline = asyncio.get_running_loop().time() + (self.config.run_wait_s if wait else 0)
        while True:
            try:
                run = suite.run_summary(run_id)
            except SuiteError as e:
                return _failed(e.errors)
            if run["status"] != "running" or asyncio.get_running_loop().time() >= deadline:
                break
            self.session.emit("status", text=f"Test run: {run['done']} of {run['total']} done")
            await asyncio.sleep(self.config.run_poll_s)
        s = run["summary"]
        # Rows come in run order, so a row's place is its seq.
        failed = [{"seq": seq, **{k: r.get(k) for k in ("case", "title", "mode", "persona", "score", "cause", "error", "failures", "missed")}}
                  for seq, r in enumerate(run["rows"]) if not r.get("pass")]
        return compact({"status": run["status"], "done": run["done"], "total": run["total"], "overall": s.get("overall"),
                        "by_mode": s.get("by_mode"), "by_persona": s.get("by_persona"), "failed": failed})

    async def read_test_conversation(self, run_id: str, seq: int) -> str:
        """One conversation of a run in full: the transcript, the path, the tool calls and the judge's verdicts
        and reasons."""
        try:
            convo = library.default_suite().conversation(run_id, int(seq))
        except SuiteError as e:
            return _failed(e.errors)
        transcript = convo.pop("transcript", [])
        lines = "\n".join(f"{t.get('role')}: {t.get('text')}" for t in transcript[-self.config.sim_transcript_turns:])
        from .tools import untrusted   # tools.py imports this module
        return compact({**convo, "transcript": untrusted("a simulated test conversation", lines)})

    # ---- websites -------------------------------------------------------------------------------------

    async def list_websites(self) -> str:
        """The websites this agent is embedded on: each site's key, title, allowed origins and the script tag
        to paste into its pages."""
        agent_id = self._agent_id()
        if not agent_id:
            return self._NEW
        return compact([{**s, "script_tag": self._script_tag(s["key"])} for s in site_store.default_sites().for_agent(agent_id)])

    async def add_website(self, title: str, origins: list[str]) -> str:
        """Embed the agent on a website: a new site with its own key, allowed only on these origins (each
        "https://host" or "http://localhost:port", no path). Returns the script tag to paste into its pages.
        Add only origins the person gave you."""
        agent_id = self._agent_id()
        if not agent_id:
            return self._NEW
        bad = [o for o in origins if not str(o).startswith(("http://", "https://"))]
        if bad or not origins:
            return _failed([f"origins must start with http:// or https://: {', '.join(bad) or '(none given)'}"])
        site = site_store.default_sites().create(agent_id, title, origins)
        return compact({**site, "script_tag": self._script_tag(site["key"])})

    @staticmethod
    def _script_tag(key: str) -> str:
        # The builder's Website panel shows the same tag with its own origin in place of {DUET_URL}.
        return f'<script type="module" src="{{DUET_URL}}/static/embed/duet-embed.js" data-site-key={json.dumps(key)}></script>'
