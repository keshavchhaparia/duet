"""An eval run: every case of the chosen sets, once per persona, in every chosen mode, ``runs`` times.

    plan()          the conversations a run holds, or why it cannot run (before anything runs)
    run_campaign()  plays them through the harness's loop, grades each, appends each row to the store as
                    it finishes, then stores the run's scores

Each conversation is the harness's own (``harness.loop.play`` with the engine's ``FlowConversation`` and the
simulated user, then the harness's code checks, blind judge and channel judge), with three things from the
case: its start values go into the call, its tool overrides answer in place of those tools' mocks, and its
criteria and the agent's failure modes are graded on top (``grading.py``). A conversation passes when every
code check passes and its judged half is ok.

Voice is simulated as text: the agent runs in its voice channel and words its replies for a call, the
simulated user speaks in turns. There is no audio, so speech-to-text and barge-in are not tested here.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from loguru import logger

from duet.flows.graph_turn import Stream, ToolCall
from duet.flows.harness.llm import JsonModel
from duet.flows.harness.loop import flow_conversation, play
from duet.flows.harness.runner import UserFactory, judge_and_score, mode_errors
from duet.flows.harness.store import agent_hash, new_run_id
from duet.flows.harness.user import SimulatedUser

from .cases import harness_test, set_errors
from .config import SuiteConfig
from .grading import grade, what_the_agent_was_told
from .personas import DEFAULT_PERSONA
from .scores import summarize
from .store import DONE, FAILED, STOPPED, SuiteStore

OnRow = Callable[[dict], Any]


@dataclass
class Item:
    """One conversation of a run."""
    case: dict
    set_id: str
    set_name: str
    persona: dict
    mode: str
    run_no: int


def plan(agent: dict, sets: list[dict], personas: list[dict], library: dict[str, dict], modes: list[str],
         runs: int) -> tuple[list[Item], list[str]]:
    """The run's conversations. ``sets`` are stored sets ({id, name, cases}); ``personas`` the run's choice
    (empty: the default persona); ``library`` every persona by id, for cases that pin one. A case that names
    modes runs only in those of the run's modes; one that pins a persona runs only with it."""
    errors = mode_errors(agent, modes)
    if not sets:
        errors.append("choose at least one test set")
    for s in sets:
        errors += [f"set {s['name']}: {e}" for e in set_errors(s["cases"], agent, set(library))]
    chosen = personas or ([library[DEFAULT_PERSONA]] if DEFAULT_PERSONA in library else [])
    if not chosen:
        errors.append("choose at least one persona")
    if errors:
        return [], errors
    items = []
    for s in sets:
        for case in s["cases"]:
            who = [library[case["persona"]]] if case["persona"] else chosen
            where = [m for m in modes if not case["modes"] or m in case["modes"]]
            items += [Item(case, s["id"], s["name"], p, m, i) for p in who for m in where for i in range(runs)]
    if not items:
        errors.append("nothing to run: no case runs in the chosen modes")
    return items, errors


def with_overrides(tool: ToolCall, overrides: dict) -> ToolCall:
    """The case's tool replies first, every other tool as usual. Each call gets its own copy of the reply."""
    if not overrides:
        return tool

    async def call(spec: dict, args: dict):
        if spec["id"] in overrides:
            return copy.deepcopy(overrides[spec["id"]])
        return await tool(spec, args)
    return call


def path_of(entered: list[str]) -> list[str]:
    """The steps a conversation went through, in order, without repeats in a row."""
    path: list[str] = []
    for node in entered:
        if not path or path[-1] != node:
            path.append(node)
    return path


def run_meta(agent: dict, version: int | None, sets: list[dict], personas: list[str], modes: list[str], runs: int,
             total: int, config: SuiteConfig, tag: str, sha: str | None) -> dict:
    h = config.harness
    return {"run_id": new_run_id(agent["id"]), "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "agent_id": agent["id"], "agent_name": agent["name"], "agent_version": version,
            "agent_hash": agent_hash(agent), "git_sha": sha,
            "models": {"agent": agent["llm"]["model"], "agent_reasoning": agent["llm"].get("reasoning_effort", ""),
                       "user": h.user_model, "judge": h.judge_model},
            "sets": [{"id": s["id"], "name": s["name"], "version": s.get("version"), "cases": len(s["cases"])} for s in sets],
            "personas": personas, "modes": modes, "runs": runs, "total": total, "tag": tag,
            "settings": {"weights": list(config.weights), "pass_score": config.pass_score,
                     "require_success": config.require_success, "require_watch": config.require_watch,
                     "max_turns": h.max_turns,
                         "concurrency": h.concurrency, "user_effort": h.user_effort, "judge_effort": h.judge_effort}}


async def play_item(agent: dict, item: Item, failure_modes: list[str], *, config: SuiteConfig, llm: JsonModel,
                    stream: Stream | None, tool: ToolCall, make_user: UserFactory) -> dict:
    """One conversation, played and graded, as a stored row (engine events left out: the path and the tool
    calls are kept). One the model provider failed is played again, up to ``config.replays`` times."""
    case = item.case
    test = harness_test(case, item.persona)
    base = {"case": case["id"], "title": case["title"], "kind": case["kind"], "set_id": item.set_id,
            "set_name": item.set_name, "persona": item.persona["id"], "mode": item.mode, "run": item.run_no}
    for attempt in range(config.replays + 1):
        row = await _play_and_grade(agent, item, failure_modes, test, base, config=config, llm=llm, stream=stream,
                                    tool=tool, make_user=make_user)
        if not row.get("provider_error") or attempt == config.replays:
            row.pop("provider_error", None)
            return row
        logger.warning(f"[SUITE] {case['id']} {item.mode}: the model provider failed, playing it again")
    return row


def _provider_failed(exc: BaseException) -> bool:
    """The model provider failed the call (overloaded, cut off, rate limited), by type: worth playing again.
    Anything else is a real error in the agent or the engine."""
    try:
        import openai
    except ImportError:
        return False
    return isinstance(exc, openai.APIError) and not isinstance(exc, openai.BadRequestError)


async def _play_and_grade(agent: dict, item: Item, failure_modes: list[str], test: dict, base: dict, *,
                          config: SuiteConfig, llm: JsonModel, stream: Stream | None, tool: ToolCall,
                          make_user: UserFactory) -> dict:
    h, case = config.harness, item.case
    try:
        make = flow_conversation(stream, with_overrides(tool, case["tool_overrides"]), values=case["start_values"] or None)
        played = await play(agent, test, item.mode, make_user(agent, test, item.mode), make,
                            max_turns=h.max_turns, screen_mention=h.screen_mention)
        row = await judge_and_score(agent, test, item.mode, item.run_no, played, llm, h)
        path = path_of(row.pop("entered", []))
        calls = [{"tool": e["tool"], "args": e.get("args", {}), "result": e.get("result")}
                 for e in row.pop("events", []) if e["type"] == "tool"]
        graded = await grade(case, played.transcript, path, failure_modes, llm=llm, model=h.judge_model,
                             effort=h.judge_effort, weights=config.weights, pass_score=config.pass_score,
                             require_success=config.require_success, require_watch=config.require_watch,
                             tool_calls=calls, tool_chars=config.judge_tool_chars,
                             told=what_the_agent_was_told(agent, config.judge_context_chars),
                             kinds={n["id"]: n.get("type", "conversation") for n in agent.get("nodes", [])})
    except Exception as exc:  # one broken conversation is a result, not the end of the run
        return {**base, "pass": False, "error": repr(exc), "checks": {}, "score": None, "failures": [],
                "provider_error": _provider_failed(exc)}
    return {**row, **base, "path": path, "tools": calls, "code_pass": row["pass"], "pass": row["pass"] and graded["ok"],
            "score": graded["score"], "parts": graded["parts"], "criteria": case["criteria"], "expect": case["expect"],
            "verdicts": graded["judged"], "failures": graded["failures"], "missed": graded["missed"],
            "cause": (graded["judged"] or {}).get("cause", "") if not graded["ok"] else ""}


async def run_campaign(agent: dict, items: list[Item], meta: dict, failure_modes: list[str], *, store: SuiteStore,
                       config: SuiteConfig, llm: JsonModel, stream: Stream | None, tool: ToolCall,
                       user: UserFactory | None = None, on_row: OnRow | None = None) -> dict:
    """Play every item (``config.harness.concurrency`` at once), storing each row as it finishes; returns the
    run's scores. The caller creates the run in the store (``store.create_run(meta)``) first, so it can be
    read the moment it is started; it is marked done (or failed) here at the end."""
    h = config.harness
    make_user = user or (lambda a, t, m: SimulatedUser(a, t, m, llm=llm, model=h.user_model, effort=h.user_effort))
    sem = asyncio.Semaphore(h.concurrency)
    rows: list[dict] = []

    async def one(item: Item) -> None:
        async with sem:
            row = await play_item(agent, item, failure_modes, config=config, llm=llm, stream=stream, tool=tool,
                                  make_user=make_user)
        row["seq"] = store.add_row(meta["run_id"], row)
        rows.append(row)
        if on_row:
            done = on_row(row)
            if inspect.isawaitable(done):
                await done

    tasks = [asyncio.ensure_future(one(i)) for i in items]
    try:
        await asyncio.gather(*tasks)
    except BaseException as exc:  # stopped or broken: keep what finished, stop the rest, say why
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        stopped = isinstance(exc, asyncio.CancelledError)
        store.finish_run(meta["run_id"], STOPPED if stopped else FAILED, summarize(rows),
                         error="" if stopped else repr(exc))
        raise
    summary = summarize(rows)
    store.finish_run(meta["run_id"], DONE, summary)
    return summary
