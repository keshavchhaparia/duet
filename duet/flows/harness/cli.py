"""The harness from a shell.

    python -m duet.flows.harness run <agent> [--modes voice,chat,screen] [--runs N] [--tests a,b]
                                             [--model M] [--reasoning low|-] [--tag T]
    python -m duet.flows.harness compare <run_a> <run_b>
    python -m duet.flows.harness runs

<agent> is a flow id (under experiments/flows/agents), a flow file, or a single-prompt spec file. A run or
run file is named by its id (a file under FF_HARNESS_DIR) or by its path. Live runs need OPENAI_API_KEY:
    uv run --env-file .env python -m duet.flows.harness run bright_smile_dental_mm --runs 1
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from duet import logs
from duet.flows.tools import log_details

from .compare import compare, format_compare
from .config import HarnessConfig
from .runner import RunSummary, load_agent, run_tests
from .store import ResultsStore
from .user import MODES

SHOWN = ("pass_rate", "passed", "conversations", "errors", "channel_wrong_turns", "agent_turns",
         "components_shown", "components_used", "first_text_p50_ms", "first_text_p90_ms", "redo_turns")


def format_summary(summary: RunSummary) -> str:
    meta = summary.meta
    lines = [f"run {meta['run_id']}  agent {meta['agent_id']} ({meta['agent_hash']})  git {meta['git_sha']}",
             f"models {json.dumps(meta['models'])}"]
    for mode, m in summary.metrics.items():
        lines.append(f"\n{mode}: " + "  ".join(f"{k}={m[k]}" for k in SHOWN))
        lines.append("  by test: " + ", ".join(f"{t} {v}" for t, v in m["by_test"].items()))
    failed = [r for r in summary.rows if not r["pass"] or r.get("channel_wrong")]
    if failed:
        lines.append("")
    for r in sorted(failed, key=lambda r: (r["mode"], r["test"], r["run"])):
        what = r.get("error") or {k: v for k, v in r["checks"].items() if not v}
        note = (r.get("judge") or {}).get("note", "")
        lines.append(f"{'FAIL' if not r['pass'] else 'CHAN'} {r['mode']:6s} {r['test']:24s} run{r['run']} {what} "
                     f"{note} {r.get('channel_examples') or ''}".rstrip())
    if summary.path:
        lines.append(f"\nsaved {summary.path}")
    return "\n".join(lines)


def _list(text: str | None) -> list[str] | None:
    return [x.strip() for x in text.split(",") if x.strip()] if text else None


async def _run(args: argparse.Namespace, config: HarnessConfig) -> int:
    agent = load_agent(args.agent)
    if args.model:
        agent["llm"]["model"] = args.model
    if args.reasoning:
        agent["llm"]["reasoning_effort"] = "" if args.reasoning == "-" else args.reasoning

    def progress(row: dict) -> None:
        mark = "ok  " if row["pass"] else "FAIL"
        print(f"{mark} {row['mode']:6s} {row['test']:24s} run{row['run']}", file=sys.stderr, flush=True)

    summary = await run_tests(agent, _list(args.modes) or list(MODES), args.runs, _list(args.tests), progress,
                              config=config, store=ResultsStore(config.data_dir), tag=args.tag)
    print(format_summary(summary))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m duet.flows.harness", description="Test a flow agent in voice, chat and screen modes.")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run an agent's tests")
    run.add_argument("agent")
    run.add_argument("--modes", default=",".join(MODES))
    run.add_argument("--runs", type=int, default=1)
    run.add_argument("--tests", help="test ids, comma separated (default: all)")
    run.add_argument("--model", help="the agent's model for this run, instead of its own")
    run.add_argument("--reasoning", help="the agent's reasoning effort for this run; '-' sends none")
    run.add_argument("--tag", default="", help="a free label stored with the run")
    cmp_ = sub.add_parser("compare", help="compare two stored runs")
    cmp_.add_argument("run_a")
    cmp_.add_argument("run_b")
    sub.add_parser("runs", help="list stored runs, newest first")
    args = parser.parse_args(argv)

    logs.configure(log_details())
    config = HarnessConfig.from_env()
    store = ResultsStore(config.data_dir)
    try:
        if args.command == "run":
            return asyncio.run(_run(args, config))
        if args.command == "compare":
            print(format_compare(compare(store.load(args.run_a), store.load(args.run_b))))
            return 0
        for meta in store.runs():
            print(f"{meta['run_id']}  {meta['agent_hash']}  {meta.get('git_sha')}  {','.join(meta['modes'])}  "
                  f"x{meta['runs']}  {meta.get('tag', '')}")
        return 0
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
