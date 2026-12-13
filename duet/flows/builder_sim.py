"""How the builder runs an agent's tests: a thin adapter over the harness (duet/flows/harness).

The builder keeps its own small job API (one mode per job, rows streamed to the page); this file maps it onto
``harness.run_tests``, adds the path each conversation took (for lighting it up on the canvas), and boils the
harness's per-mode metrics down to what the Simulation panel shows. Tools run from their mocks
(duet/flows/mocks.py), so a simulation never reaches a real endpoint unless a tool has no mock at all.
"""

from __future__ import annotations

from typing import Callable

from .harness import runner

MODES = runner.MODES


def mode_errors(agent: dict, mode: str) -> list[str]:
    """Why an agent cannot be simulated in a mode, if it cannot."""
    return runner.mode_errors(agent, [mode])


def _for_page(row: dict) -> dict:
    """The harness row plus ``path``: the steps the conversation went through, in order, without repeats in a row."""
    path: list[str] = []
    for node in row.get("entered", []):
        if not path or path[-1] != node:
            path.append(node)
    return {**row, "path": path}


async def run_tests(agent: dict, mode: str, runs: int, only: set[str] | None,
                    on_result: Callable[[dict], None]) -> list[dict]:
    """Run the agent's tests (all, or ``only``) ``runs`` times each in one mode; each row reaches ``on_result``
    as it finishes. How many conversations run at once is the harness's setting (FF_SIM_CONCURRENCY)."""
    summary = await runner.run_tests(agent, [mode], runs, sorted(only) if only else None,
                                     on_result=lambda row: on_result(_for_page(row)))
    return [_for_page(r) for r in summary.rows]


def summarize(rows: list[dict]) -> dict:
    """Pass count and first-words latency for the panel."""
    lat = sorted(x for r in rows for x in r.get("latency_ms", []) if x is not None)
    pct = lambda q: round(lat[min(len(lat) - 1, int(q * len(lat)))]) if lat else None
    return {"pass": f"{sum(bool(r.get('pass')) for r in rows)}/{len(rows)}",
            "first_word_p50_ms": pct(0.5), "first_word_p90_ms": pct(0.9),
            "redo_turns": sum(r.get("redo_turns", 0) for r in rows),
            "errors": sum("error" in r for r in rows)}
