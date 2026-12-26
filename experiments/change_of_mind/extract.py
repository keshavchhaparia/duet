"""State extraction on fixed transcripts: every design reads the same customer turn from the same state.

Free conversations drift apart after the first difference. Here the scripted reader plays each conversation up to
a turn, the model writes the notes for that one turn, and the two sets of details are compared. Only the designs
that write notes can take part: D (notes and words in one reply) and R (notes in a request of their own). The
prompt-only arm keeps no state to compare.

    python -m experiments.change_of_mind.extract --out FILE [--minutes 30] [--ids a,b] [--split dev]
"""

from __future__ import annotations

import argparse
import asyncio
import random
import time
from datetime import datetime, timezone
from pathlib import Path

from loguru import logger

from .arms import RECORDED, DuetArm, SplitArm, engine_stream, split_stream
from .flows import flow
from .model import LocalModel, Settings
from .perfect import PerfectReader
from .run import append, commit
from .scenarios import Scenario, freeze, pack
from .worlds import read

DESIGNS = {"D": (DuetArm, engine_stream), "R": (SplitArm, split_stream)}


def stated(workflow: str) -> set[str]:
    """The values that come from the customer's words; the rest come from tools."""
    f = flow(workflow)
    from_tools = {v for t in f["tools"] for v in t["response_variables"]}
    return {v["id"] for v in f["variables"]} - from_tools


async def _drain(pieces) -> str:
    return "".join([p async for p in pieces]).strip()


async def replay(s: Scenario, design: str, target: int, model: LocalModel | None) -> dict | None:
    """The scripted conversation with one turn, ``target``, read by ``model``. None when it has no such turn."""
    make, model_stream = DESIGNS[design]
    world, reader, person = s.world(), PerfectReader(s.workflow), s.person()
    reading = False

    def stream(system: str, messages: list[dict], name: str):
        by_model = reading and model is not None and RECORDED not in system
        return (model_stream(model) if by_model else reader.stream)(system, messages, name)
    arm = make(s.workflow, world, stream, depends=True)
    reader.conv = arm.conv
    agent = await _drain(arm.start())
    for turn in range(1, target + 1):
        said = None if arm.ended else person.next(agent, committed=bool(world.ledger))
        if said is None:
            return None
        world.turn, reader.said, reading, seen = turn, said, turn == target, len(arm.trace)
        agent = await _drain(arm.send(said.text))
    notes = next((e for e in arm.trace[seen:] if e["type"] == "notes"), None)
    mine = stated(s.workflow)
    return {"said": said.text, "notes": notes and notes["notes"], "after": notes and notes["after"],
            "values": {k: read(k, v) for k, v in (notes["values"] if notes else {}).items() if k in mine}}


def compare(right: dict, got: dict) -> dict:
    a, b = right["values"], got["values"]
    return {"missing": sorted(k for k in a if k not in b), "wrong": sorted(k for k in a if k in b and a[k] != b[k]),
            "extra": sorted(k for k in b if k not in a), "same_values": a == b, "same_step": right["after"] == got["after"]}


async def main_async(args) -> None:
    settings, out = Settings(), Path(args.out)
    probe = LocalModel(settings)
    identity = await probe.verify()
    await probe.close()
    cases = [s for s in pack(args.split) if not args.ids or s.id in args.ids.split(",")]
    random.Random(args.order_seed).shuffle(cases)
    append(out, {"meta": True, "started": datetime.now(timezone.utc).isoformat(), "commit": commit(), "pack": freeze(pack("test")),
                 "model": identity, "settings": vars(settings), "kind": "fixed transcripts"})
    deadline = time.monotonic() + args.minutes * 60
    for i, s in enumerate(cases):
        for turn in range(1, s.max_turns + 1):
            right = await replay(s, "D", turn, None)
            if right is None:
                break
            for design in args.designs.split(","):
                if time.monotonic() > deadline:
                    print(f"time is up after {i} of {len(cases)} cases", flush=True)
                    return
                model = LocalModel(settings, args.seed)
                try:
                    got = await replay(s, design, turn, model)
                    row = {**got, **compare(right, got), "error": None}
                except Exception as e:   # a failed reading counts against the design, with its reason
                    row = {"error": f"{type(e).__name__}: {e}"[:300], "same_values": False, "same_step": False}
                finally:
                    await model.close()
                append(out, {"scenario": s.id, "behaviour": s.behaviour, "turn": turn, "design": design, "right": right, **row,
                             "requests": model.requests})
        print(f"{i + 1}/{len(cases)} {s.id}", flush=True)


def main() -> None:
    logger.remove()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--minutes", type=float, default=30)
    p.add_argument("--ids", default="")
    p.add_argument("--split", default="test")
    p.add_argument("--designs", default="D,R")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--order-seed", type=int, default=7)
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
