"""``run_tests``: every chosen test of one agent, in every chosen mode, ``runs`` times each.

This is the stable entry point for the CLI and the builder's Simulation tab. It keeps no state between
calls: the settings, the model call, the engine's stream, the tools and the store all come in as
arguments, with the live ones as defaults.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from duet.flows.flow_config import load_flow, resolve
from duet.flows.graph_turn import Stream, ToolCall
from duet.flows.mocks import mock_tool

from .checks import blind_judge, channel_judge, code_checks, judge_checks
from .config import HarnessConfig
from .llm import JsonModel, openai_json
from .loop import ConversationFactory, flow_conversation, play
from .metrics import summarize
from .persona import persona_errors
from .single_prompt import is_single_prompt, single_prompt_agent
from .store import ResultsStore, agent_hash, git_sha, new_run_id
from .user import MODES, SimulatedUser, User

# (agent, test, mode) -> the user for that conversation
UserFactory = Callable[[dict, dict, str], User]
OnResult = Callable[[dict], Any]


@dataclass
class RunSummary:
    meta: dict
    rows: list[dict]
    metrics: dict[str, dict]       # per mode, see metrics.mode_metrics
    path: Path | None              # the run file, when a store was given


def load_agent(source: str | Path | dict) -> dict:
    """A flow file, a flow id, or a single-prompt spec (a JSON with "prompt" and no "nodes")."""
    if isinstance(source, dict):
        raw = source
    else:
        path = Path(source) if str(source).endswith(".json") else resolve(str(source))
        raw = json.loads(path.read_text())
    return single_prompt_agent(raw) if is_single_prompt(raw) else load_flow(raw)


def mode_errors(agent: dict, modes: list[str]) -> list[str]:
    errors = []
    for m in modes:
        if m not in MODES:
            errors.append(f"unknown mode '{m}' (use {', '.join(MODES)})")
        elif m == "screen" and not ("voice" in agent["channels"] and agent["screen"]):
            errors.append(f"agent {agent['id']} has no screen (needs the voice channel and \"screen\": true)")
        elif m != "screen" and m not in agent["channels"]:
            errors.append(f"agent {agent['id']} does not run in {m}")
    return errors


def run_meta(agent: dict, modes: list[str], runs: int, tests: list[str], config: HarnessConfig, tag: str,
             sha: str | None) -> dict:
    return {"run_id": new_run_id(agent["id"]), "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "agent_id": agent["id"], "agent_name": agent["name"], "agent_hash": agent_hash(agent), "git_sha": sha,
            "models": {"agent": agent["llm"]["model"], "agent_reasoning": agent["llm"].get("reasoning_effort", ""),
                       "user": config.user_model, "judge": config.judge_model},
            "modes": modes, "runs": runs, "tests": tests, "tag": tag,
            "settings": {"max_turns": config.max_turns, "concurrency": config.concurrency,
                         "user_effort": config.user_effort, "judge_effort": config.judge_effort}}


async def judge_and_score(agent: dict, test: dict, mode: str, run_no: int, played, llm: JsonModel,
                          config: HarnessConfig) -> dict:
    expect = test["expect"]
    verdict, channel = await asyncio.gather(
        blind_judge(llm, config.judge_model, config.judge_effort, played.transcript, list(expect.get("values", {}))),
        channel_judge(llm, config.judge_model, config.channel_judge_effort, played.transcript, mode))
    outcome = played.ended["id"] if played.ended else None
    checks = {**code_checks(expect, outcome, played.values, played.user_turns), **judge_checks(verdict)}
    events = played.events
    return {"agent": agent["id"], "test": test["id"], "mode": mode, "run": run_no, "pass": all(checks.values()),
            "checks": checks, "outcome": outcome, "values": played.values, "stopped": played.stopped,
            "user_turns": played.user_turns, "agent_turns": sum(m["role"] == "agent" for m in played.transcript),
            "channel_wrong": channel["wrong_turns"], "channel_examples": channel["examples"],
            "components_shown": sum(len(e["items"]) for e in events if e["type"] == "components"),
            "components_used": played.components_used, "unusable_uses": played.unusable, "app_events": played.app_events,
            "pages_opened": played.pages_opened,
            "screen_seen_at": played.screen_seen_at,
            "latency_ms": [round(x) if x is not None else None for x in played.latency_ms],
            "timings": [e["timing"] for e in events if e["type"] == "agent" and "timing" in e],
            "redo_turns": sum(e.get("mode") == "redo" for e in events if e["type"] == "notes"),
            # Moves the model chose come as "notes", moves code made (start, function nodes) as "enter".
            "entered": [p for e in events if e["type"] in ("enter", "notes") for p in e.get("path", [])],
            "judge": verdict, "transcript": played.transcript, "events": events}


async def run_tests(agent: dict, modes: list[str] | tuple[str, ...] = MODES, runs: int = 1,
                    tests: list[str] | None = None, on_result: OnResult | None = None, *,
                    config: HarnessConfig | None = None, llm: JsonModel = openai_json,
                    stream: Stream | None = None, tool: ToolCall = mock_tool,
                    conversation: ConversationFactory | None = None, user: UserFactory | None = None,
                    store: ResultsStore | None = None, tag: str = "",
                    sha: Callable[[], str | None] = git_sha) -> RunSummary:
    """Run ``tests`` (all when None) of ``agent`` (a flow or single-prompt dict, raw or loaded) in each mode,
    ``runs`` times. ``on_result`` gets each result row as it finishes (it may be async). A conversation that
    raises is a failed row with its error, not a failed run. Raises ValueError for unknown tests or modes the
    agent cannot run in, before anything runs."""
    config = config or HarnessConfig.from_env()
    agent = load_agent(agent)
    modes = list(modes)
    chosen = [t for t in agent["tests"] if tests is None or t["id"] in tests]
    errors = mode_errors(agent, modes)
    errors += [f"agent {agent['id']} has no test '{t}'" for t in (tests or []) if t not in {x["id"] for x in agent["tests"]}]
    errors += [f"test {t['id']}: {e}" for t in chosen for e in persona_errors(t.get("persona"))]
    if not chosen and not errors:
        errors.append(f"agent {agent['id']} has no tests to run")
    if errors:
        raise ValueError("; ".join(errors))

    make = conversation or flow_conversation(stream, tool)
    make_user = user or (lambda a, t, m: SimulatedUser(a, t, m, llm=llm, model=config.user_model, effort=config.user_effort))
    meta = run_meta(agent, modes, runs, [t["id"] for t in chosen], config, tag, sha())
    run_file = store.open(meta) if store else None
    sem = asyncio.Semaphore(config.concurrency)

    async def one(test: dict, mode: str, i: int) -> dict:
        async with sem:
            try:
                played = await play(agent, test, mode, make_user(agent, test, mode), make,
                                    max_turns=config.max_turns, screen_mention=config.screen_mention)
                row = await judge_and_score(agent, test, mode, i, played, llm, config)
            except Exception as exc:  # one broken conversation is a result, not the end of the run
                row = {"agent": agent["id"], "test": test["id"], "mode": mode, "run": i, "pass": False,
                       "error": repr(exc), "checks": {}, "latency_ms": []}
        if run_file:
            run_file.add(row)
        if on_result:
            done = on_result(row)
            if inspect.isawaitable(done):
                await done
        return row

    rows = await asyncio.gather(*(one(t, m, i) for t in chosen for m in modes for i in range(runs)))
    return RunSummary(meta=meta, rows=list(rows), metrics=summarize(list(rows)), path=run_file.path if run_file else None)
