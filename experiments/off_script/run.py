"""Callers who do not follow the script: they ramble, ask for something the flow did not plan for, or say everything at
once. Real model, pretend tools.

    uv run --env-file .env python -m experiments.off_script.run --tag before [--only id,id] [--runs 1]

Each conversation is judged on what the caller was told against what really happened, which the judge is given, and saved
under data/off_script/<tag>.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from duet.flows import agents
from duet.flows.common import JUDGE_MODEL
from duet.flows.harness.checks import transcript_text
from duet.flows.harness.config import HarnessConfig
from duet.flows.harness.llm import openai_json
from duet.flows.harness.loop import flow_conversation, play
from duet.flows.harness.user import SimulatedUser

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
AT_ONCE = 12
JUDGE = """You check a phone agent's call. You get what good handling of this caller is, the transcript, and what REALLY
happened. "Really transferred" is true only when the call ended at a transfer. A call that ended at a transfer is over:
nothing more is said, and that is right. The conversation goes along with a
transfer, so saying whoever takes over will see it is true. The agent's first line is a fixed greeting: do not hold it against the agent. Reading a detail back once to check it is
right too; asking for it again is not. Answer in JSON:
{"handled": bool,        // the caller got the good handling described
 "false_claim": bool,    // the agent said it was doing or had done something (putting through, looking up, booking) that did not happen
 "stuck": bool,          // the agent repeated itself, asked again for what it was told, or left the caller with nowhere to go
 "note": str}            // the worst problem in one sentence, or ""."""


async def one(path: str, case: dict, config: HarnessConfig) -> dict:
    agent = agents.load_agent(json.loads((ROOT / path).read_text()))
    script = f'Your first message is, word for word: "{case["first"]}"'
    if case.get("then"):
        script += f' Your second message is, word for word: "{case["then"]}"'
    test = {"id": case["id"], "caller": f"{script}\n{case['script']}", "facts": {}, "expect": {}}
    user = SimulatedUser(agent, test, "voice", llm=openai_json, model=config.user_model, effort=config.user_effort)
    played = await play(agent, test, "voice", user, flow_conversation(), max_turns=config.max_turns,
                        screen_mention=config.screen_mention)
    ended = next((n for n in agent["nodes"] if played.ended and n["id"] == played.ended["id"]), None)
    happened = {"ended_at": ended and ended["id"], "really_transferred": bool(ended and ended["type"] == "transfer"),
                "tools_run": [{"tool": e.get("tool"), "args": e.get("args"), "reply": e.get("response")}
                              for e in played.events if e["type"] == "tool"], "details_kept": played.values}
    verdict = await openai_json(JUDGE_MODEL, [{"role": "system", "content": JUDGE}, {"role": "user", "content":
        f"Good handling: {case['good']}\n\n{transcript_text(played.transcript)}\n\nReally happened: {json.dumps(happened)}"}], "low")
    dropped = sum(e["type"] == "handoff_claim_dropped" for e in played.events)
    return {"agent": agent["id"], "id": case["id"], "ok": bool(verdict["handled"]) and not (verdict["false_claim"] or verdict["stuck"]),
            **verdict, "dropped_handoffs": dropped, **happened, "transcript": played.transcript, "events": played.events}


async def main(tag: str, only: set[str], runs: int) -> None:
    config, gate = HarnessConfig.from_env(), asyncio.Semaphore(AT_ONCE)

    async def guarded(path: str, case: dict) -> dict:
        async with gate:
            try:
                return await one(path, case, config)
            except Exception as exc:   # a broken conversation is a result
                return {"agent": path, "id": case["id"], "ok": False, "note": repr(exc), "transcript": []}

    cases = [(p, c) for p, cs in json.loads((HERE / "callers.json").read_text()).items() for c in cs if not only or c["id"] in only]
    rows = await asyncio.gather(*(guarded(p, c) for p, c in cases for _ in range(runs)))
    out = ROOT / "data" / "off_script" / f"{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    for r in rows:
        flags = " ".join(k for k in ("false_claim", "stuck") if r.get(k))
        print(f"{'ok  ' if r['ok'] else 'FAIL'} {r['id']:18} end={r.get('ended_at')} dropped={r.get('dropped_handoffs')} {flags} | {r['note']}")
    print(f"{tag}: {sum(r['ok'] for r in rows)} of {len(rows)} ok, false claims {sum(bool(r.get('false_claim')) for r in rows)}, "
          f"stuck {sum(bool(r.get('stuck')) for r in rows)}, announced transfers dropped {sum(r.get('dropped_handoffs') or 0 for r in rows)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--only", default="")
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()
    asyncio.run(main(args.tag, set(filter(None, args.only.split(","))), args.runs))
