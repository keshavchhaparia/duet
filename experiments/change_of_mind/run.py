"""Plays conversations and writes one JSON line per finished one.

    python -m experiments.change_of_mind.run scripted [--ids a,b]
    python -m experiments.change_of_mind.run model --arms P,D,F --reps 1 --out FILE [--minutes 60] [--ids a,b] [--split dev]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from loguru import logger

from .arms import DuetArm, PromptArm, SplitArm, engine_stream, split_stream
from .grade import grade
from .model import LocalModel, Settings
from .perfect import PerfectReader
from .scenarios import Scenario, freeze, pack

REPO = Path(__file__).resolve().parents[2]
ARMS = ("P", "R", "D", "F")


def label(name: str, p_style: str) -> str:
    """The name a row is saved under: the prompt-only arm with native tool calls is its own arm."""
    return "PN" if (name, p_style) == ("P", "native") else name


def build(name: str, s: Scenario, world, model: LocalModel, p_style: str = "text"):
    if name == "P":
        return PromptArm(s.workflow, world, model, p_style)
    if name == "R":
        return SplitArm(s.workflow, world, split_stream(model))
    return DuetArm(s.workflow, world, engine_stream(model), depends=name == "F")


async def play(s: Scenario, arm, world, reader: PerfectReader | None = None, requests: list[dict] = ()) -> dict:
    """One conversation to its end: {"turns", "calls", "ledger", "grade", ...}. ``requests``: the model's log, as it grows."""
    person, turns, error = s.person(), [], None
    trace_at = 0

    async def listen(pieces) -> tuple[str, float | None, float]:
        t0, first, text = time.perf_counter(), None, ""
        async for p in pieces:
            if first is None and p.strip():
                first = time.perf_counter() - t0
            text += p
        return text.strip(), first and round(first * 1000), round((time.perf_counter() - t0) * 1000)

    agent, _, _ = await listen(arm.start())
    opening = agent
    try:
        while len(turns) < s.max_turns and not arm.ended:
            said = person.next(agent, committed=bool(world.ledger))
            if said is None:
                break
            world.turn, before = len(turns) + 1, agent
            row = {"turn": world.turn, "agent_before": before, "said": said.text, "gives": said.gives, "acts": sorted(said.acts),
                   "changed": said.changed, "truth": dict(person.facts), "agent": "", "ledger": []}
            turns.append(row)
            if reader:
                reader.said = said
            asked = len(requests)
            agent, first_ms, ms = await listen(arm.send(said.text))
            row.update(agent=agent, reused=sum(bool(q.get("reused")) for q in requests[asked:]), first_ms=first_ms, ms=ms, ledger=world.active(), state=arm.state(),
                       trace=[{k: v for k, v in e.items() if k not in ("timing", "parts")} for e in arm.trace[trace_at:]])
            trace_at = len(arm.trace)
    except Exception as e:   # a crash is a failed run with its reason, never a missing one
        error = f"{type(e).__name__}: {e}"[:300]
        if turns:
            turns[-1].update(ledger=world.active(), state=arm.state())
    if turns and not turns[-1].get("ledger"):
        turns[-1]["ledger"] = world.active()
    customer = {"fallbacks": person.fallbacks, "gave_up": person.gave_up, "events_left": len(person.events)}
    out_of_turns = len(turns) >= s.max_turns and not person.finished and not arm.ended
    return {"scenario": s.id, "workflow": s.workflow, "behaviour": s.behaviour, "opening": opening, "turns": turns, "calls": world.calls,
            "ledger": world.active(), "customer": customer, "out_of_turns": out_of_turns, "error": error,
            "grade": grade(s, turns, world.calls, world.active(), customer, error)}


async def scripted(s: Scenario, depends: bool) -> dict:
    """The real engine with a reader that never misreads."""
    world, reader = s.world(), PerfectReader(s.workflow)
    arm = DuetArm(s.workflow, world, reader.stream, depends)
    reader.conv = arm.conv
    return {"arm": "F" if depends else "D", "decisions": "scripted", **await play(s, arm, world, reader)}


async def trial(s: Scenario, name: str, seed: int, settings: Settings, p_style: str = "text", heard: dict | None = None) -> dict:
    model, world = LocalModel(settings, seed, heard=heard), s.world()
    t0 = time.perf_counter()
    try:
        out = await play(s, build(name, s, world, model, p_style), world, requests=model.requests)
    finally:
        await model.close()
    return {"arm": label(name, p_style), "decisions": "model", "seed": seed, "wall_s": round(time.perf_counter() - t0, 1), **out, "requests": model.requests}


def commit() -> str:
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "duet", "experiments/change_of_mind"], capture_output=True, text=True).stdout
    return head + ("-dirty" if dirty.strip() else "")


def append(path: Path, row: dict) -> None:
    """One whole line at a time, on disk before the next conversation starts."""
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


async def run_model(args) -> None:
    settings, out = Settings(), Path(args.out)
    cases = [s for s in pack(args.split) if not args.ids or s.id in args.ids.split(",")]
    arms, probe = args.arms.split(","), LocalModel(settings)
    identity = await probe.verify()
    await probe.close()
    done = set()
    if out.exists():
        done = {(r["scenario"], r["arm"], r["seed"]) for r in map(json.loads, out.read_text().splitlines()) if "scenario" in r}
    append(out, {"meta": True, "started": datetime.now(timezone.utc).isoformat(), "commit": commit(), "pack": freeze(pack("test")),
                 "model": identity, "settings": vars(settings), "arms": arms, "p_style": args.p_style, "reps": args.reps, "from_rep": args.from_rep,
                 "order_seed": args.order_seed, "python": sys.version.split()[0]})
    deadline = time.monotonic() + args.minutes * 60
    for rep in range(args.from_rep, args.from_rep + args.reps):
        # A block is one case with every arm, in a shuffled order; the cases are shuffled so that stopping early
        # still leaves whole blocks from every kind of case.
        rng = random.Random(f"{args.order_seed}-{rep}")
        order = cases[:]
        rng.shuffle(order)
        for i, s in enumerate(order):
            names = arms[:]
            rng.shuffle(names)
            if time.monotonic() > deadline:
                print(f"time is up after {i} of {len(order)} blocks in repeat {rep}", flush=True)
                return
            heard: dict = {}   # shared by this block's designs only
            for name in names:
                if (s.id, label(name, args.p_style), rep) in done:
                    continue
                row = await trial(s, name, rep, settings, args.p_style, heard)
                append(out, {"finished": datetime.now(timezone.utc).isoformat(), **row})
                g = row["grade"]
                print(f"rep {rep} {i + 1}/{len(order)} {s.id} {row['arm']} {'PASS' if g['passed'] else 'fail'} {row['wall_s']}s "
                      f"{len(row['requests'])} req {'; '.join(g['reasons'])}", flush=True)


async def run_scripted(args) -> None:
    cases = [s for s in pack(None if args.split == "all" else args.split) if not args.ids or s.id in args.ids.split(",")]
    for s in cases:
        for depends in ([False, True] if args.arms == "both" else [args.arms == "F"]):
            row = await scripted(s, depends)
            if args.out:
                append(Path(args.out), row)
            print(f"{s.id:8} {row['arm']} {'PASS' if row['grade']['passed'] else 'fail'} {'; '.join(row['grade']['reasons'])}")
            if args.show:
                show(row)


def show(row: dict) -> None:
    print(f"  AGENT {row['opening']}")
    for t in row["turns"]:
        print(f"  {t['turn']:>2} CUST  {t['said']}   {t['acts'] or ''}")
        for c in row["calls"]:
            if c["turn"] == t["turn"]:
                print(f"     tool  {c['tool']} {json.dumps(c['args'])} -> {json.dumps(c['result'])}")
        for e in t.get("trace", []):
            if e.get("type") == "notes":
                print(f"     notes {e['notes']} {e['before']} -> {e['after']} ({e['why']}, {e['mode']})")
        print(f"     AGENT {t['agent']}")


def main() -> None:
    logger.remove()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=("scripted", "model"))
    p.add_argument("--ids", default="")
    p.add_argument("--split", default="test")
    p.add_argument("--arms", default=None)
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--from-rep", type=int, default=1)
    p.add_argument("--order-seed", type=int, default=7)
    p.add_argument("--minutes", type=float, default=30)
    p.add_argument("--p-style", default="text", choices=("text", "native"))
    p.add_argument("--out", default="")
    p.add_argument("--show", action="store_true")
    args = p.parse_args()
    if args.what == "scripted":
        args.arms = args.arms or "both"
        asyncio.run(run_scripted(args))
    else:
        args.arms = args.arms or "P,D,F"
        if not args.out:
            p.error("model runs need --out")
        asyncio.run(run_model(args))


if __name__ == "__main__":
    main()
