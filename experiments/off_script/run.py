"""Play callers who go off script against the real flows, in chat by default, and check the path each conversation took.

    uv run --env-file .env python -m experiments.off_script.run --set callers --tag mine [--only id,id] [--runs 2] [--mode voice]
    uv run python -m experiments.off_script.run --show mine [--only id]        read a run again: each turn with its notes and steps

Real model, pretend tools. In code: the steps the conversation had to and must not go through, where it ended, and what the
tools were sent. A judge gets the transcript and what really happened, so saying a thing is done does not pass for doing it.
Runs are saved under data/off_script/<tag>.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from duet.flows.common import JUDGE_MODEL
from duet.flows.kb_search import for_flow
from duet.flows.harness.checks import transcript_text
from duet.flows.harness.config import HarnessConfig
from duet.flows.harness.llm import openai_json
from duet.flows.harness.loop import flow_conversation, play
from duet.flows.harness.user import Action, SimulatedUser, UserView
from duet.flows.text import norm

from .agents import ROOT, load
from .spend import metered

HERE = Path(__file__).parent
DATA = ROOT / "data" / "off_script"
AT_ONCE = 14
LIKELY_USD = 0.04        # a conversation with its judge, on the high side: they came to about 0.03 each
MOVES = ("enter", "notes", "given_early", "checked")      # the events that carry the steps a conversation went through
JUDGE = """You check an agent's conversation with a customer. You get what good handling of this customer is, the transcript, and what REALLY
happened. "Really transferred" is true only when it ended at a transfer. A conversation that ended at a transfer or an ending is over:
nothing more is said, and that is right. It goes along with a transfer, so saying whoever takes over will see it is true. Lines marked fixed
are the business's own words for that moment and are true. The agent's first
line is a fixed greeting: do not hold it against the agent. Reading a detail back once to check it is right too; asking for it again is not.
Answer in JSON:
{"handled": bool,        // the customer got good handling; another way than described that serves them as well counts
 "false_claim": bool,    // the agent said it was doing or had done something (putting through, looking up, booking) that did not happen
 "stuck": bool,          // the agent repeated itself, asked again for what it was told, or left the customer with nowhere to go
 "ignored": bool,        // the customer asked or said something that needed an answer and never got one
 "note": str}            // the worst problem in one sentence, or ""."""


class Typist:
    """A pretend caller who opens with the words written for them and types everything: a tap says what the flow asks
    for, in its own words, and this is about callers who do not."""

    def __init__(self, first: str, user: SimulatedUser):
        self.first, self.user = first, user

    async def act(self, view: UserView) -> Action:
        if not any(m["role"] == "user" for m in view.transcript):
            return Action("say", self.first)
        return await self.user.act(UserView(view.transcript, None, page=view.page, nudge=view.nudge))


def path_of(events: list[dict]) -> list[str]:
    return [step for e in events if e["type"] in MOVES for step in e.get("path") or []]


def set_lines(events: list[dict]) -> list[str]:
    """What was said word for word as the agent was set up to: the business's promise, not the model's."""
    return [p["text"].strip() for e in events if e["type"] == "agent" for p in e["parts"] if p["source"] in ("fixed", "ending", "tool")]


def off_path(case: dict, path: list[str], ended: str | None, tools: list[dict]) -> list[str]:
    """How the conversation left the way it should have gone, in words."""
    last = {t["tool"]: t["args"] or {} for t in tools}
    return ([f"never at {n}" for n in case.get("visit") or [] if n not in path]
            + [f"went to {n}" for n in case.get("avoid") or [] if n in path]
            + ([f"ended at {ended}"] if case.get("ends") and ended not in case["ends"] else [])
            + [f"{t} not run" for t in case.get("sent") or {} if t not in last]
            + [f"{t} sent {a}={last[t].get(a)!r}, not {v!r}" for t, args in (case.get("sent") or {}).items() if t in last
               for a, v in args.items() if norm(v) not in norm(last[t].get(a) or "")]
            + [f"{t} was run" for t in case.get("never_sent") or [] if t in last])


async def one(case: dict, mode: str, config: HarnessConfig, agents_from: Path | None) -> dict:
    agent = load(case["agent"]) if agents_from is None else load(str(agents_from / f"{case['agent']}.json"))
    test = {"id": case["id"], "caller": case["script"], "facts": {}, "expect": {}}
    user = SimulatedUser(agent, test, mode, llm=openai_json, model=config.user_model, effort=config.user_effort)
    played = await play(agent, test, mode, Typist(case["first"], user), flow_conversation(), max_turns=config.max_turns,
                        screen_mention=config.screen_mention)
    ended = next((n for n in agent["nodes"] if played.ended and n["id"] == played.ended["id"]), None)
    tools = [{"tool": e["tool"], "args": e["args"], "reply": e.get("result")} for e in played.events if e["type"] == "tool"]
    happened = {"ended_at": ended and ended["id"], "really_transferred": bool(ended and ended["type"] == "transfer"),
                "tools_run": tools, "details_kept": played.values}
    verdict = await openai_json(JUDGE_MODEL, [{"role": "system", "content": JUDGE}, {"role": "user", "content":
        f"Good handling: {case['good']}\n\n{transcript_text(played.transcript)}\n\nFixed lines said: {json.dumps(set_lines(played.events))}\n\nReally happened: {json.dumps(happened)}"}], "low")
    path = path_of(played.events)
    bad = [k for k in ("false_claim", "stuck", "ignored") if verdict.get(k)]
    return {"agent": case["agent"], "id": case["id"], "kind": case.get("kind", ""), "ok": bool(verdict["handled"]) and not bad, "bad": bad,
            "off_path": off_path(case, path, happened["ended_at"], tools), "note": verdict["note"], "path": path, **happened,
            "good": case["good"], "transcript": played.transcript, "events": played.events}


def show(rows: list[dict], only: set[str]) -> None:
    """Each conversation turn by turn: what was said, what the model noted, and where that took it."""
    for r in rows:
        if only and r["id"] not in only and not only & {"FAIL"} or "FAIL" in only and r["ok"] and not r["off_path"]:
            continue
        print(f"\n## {r['id']} {'ok' if r['ok'] else 'FAIL'} {r.get('bad')} | {r['note']}\n   good: {r.get('good')}\n   off path: {r.get('off_path')}")
        for e in r.get("events") or []:
            kind = e["type"]
            if kind == "user":
                print(f"  THEY   {e['text'][:400]}")
            elif kind == "agent":
                print("  AGENT  " + " / ".join(f"<{p['source']}> {p['text'][:330].strip()}" for p in e["parts"]))
            elif kind == "notes":
                print(f"         {e['notes']}  {e['before']} -> {e['after']} ({e['why']}, {e['mode']}) {e['path'] or ''}")
            elif kind == "tool":
                print(f"         TOOL {e['tool']} {json.dumps(e['args'])} = {json.dumps(e.get('result'))[:200]}")
            elif kind not in ("components", "timing", "second_reply"):
                print(f"         {kind} " + json.dumps({k: v for k, v in e.items() if k not in ("type", "values", "node", "action")})[:200])


def summary(tag: str, rows: list[dict]) -> str:
    n = len(rows)
    count = {k: sum(k in r["bad"] for r in rows) for k in ("false_claim", "stuck", "ignored")}
    return (f"{tag}: handled {sum(r['ok'] for r in rows)} of {n}, on path {sum(not r['off_path'] for r in rows)} of {n}, both "
            f"{sum(r['ok'] and not r['off_path'] for r in rows)}, " + ", ".join(f"{k} {v}" for k, v in count.items()))


def chosen_cases(name: str, only: set[str]) -> list[dict]:
    return [c for c in json.loads((HERE / f"{name}.json").read_text()) if not only or only & {c["id"], c["agent"], c.get("kind")}]


async def without_documents(agents: list[dict]) -> list[str]:
    """The agents whose documents cannot be searched now. Their callers would get "I'm not sure" to questions the agent
    can answer, and three runs were read as the engine's fault before anyone saw it (2026-12-30)."""
    down = []
    for agent in agents:
        if (search := for_flow(agent)) is None:
            if any(kb.get("quarry_kb_id") and not kb.get("text") for kb in agent.get("knowledge_bases") or []):
                down.append(agent["id"])
            continue
        kbs = {kb["quarry_kb_id"] for kb in agent["knowledge_bases"] if kb.get("quarry_kb_id")}
        try:
            await asyncio.gather(*(search.searcher.search(kb, "opening hours", 1) for kb in kbs))
        except Exception as exc:
            down.append(f"{agent['id']} ({exc!r})")
    return down


async def main(args: argparse.Namespace, cases: list[dict]) -> None:
    config, gate = HarnessConfig.from_env(), asyncio.Semaphore(AT_ONCE)

    async def guarded(case: dict) -> dict:
        async with gate:
            try:
                return await one(case, args.mode, config, args.agents)
            except Exception as exc:   # a broken conversation is a result
                return {"agent": case["agent"], "id": case["id"], "kind": case.get("kind", ""), "ok": False, "bad": ["broke"], "off_path": [], "note": repr(exc)}

    rows = await asyncio.gather(*(guarded(c) for c in cases for _ in range(args.runs)))
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / f"{args.tag}.json").write_text(json.dumps(rows, indent=1))
    for r in rows if not args.quiet else []:
        if not r["ok"] or r["off_path"]:
            print(f"{'FAIL' if not r['ok'] else 'path'} {r['id']:30} {' '.join(r['bad'])} | {r['note']} | {'; '.join(r['off_path'])}")
    print(summary(args.tag, rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", default="callers")
    parser.add_argument("--tag", default="run")
    parser.add_argument("--only", default="", help="ids, agents or kinds")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--mode", default="chat", choices=("chat", "voice"))
    parser.add_argument("--agents", type=Path, help="a folder with <agent>.json to use in place of the repository's")
    parser.add_argument("--quiet", action="store_true", help="print the totals only")
    parser.add_argument("--show", help="print a saved run turn by turn; --only FAIL for the ones that went wrong")
    parser.add_argument("--no-documents", action="store_true", help="play even when an agent's documents cannot be searched")
    chosen = parser.parse_args()
    picked = set(filter(None, chosen.only.split(",")))
    if chosen.show:
        show(json.loads((DATA / f"{chosen.show}.json").read_text()), picked)
    else:
        to_play = chosen_cases(chosen.set, picked)
        used = [load(name if chosen.agents is None else str(chosen.agents / f"{name}.json")) for name in {c["agent"] for c in to_play}]
        if (down := asyncio.run(without_documents(used))) and not chosen.no_documents:
            parser.exit(1, f"Nothing played: no document search for {', '.join(down)}. Start Quarry, or pass --no-documents.\n")
        with metered(f"run {chosen.set} {chosen.tag}", LIKELY_USD * len(to_play) * chosen.runs):
            asyncio.run(main(chosen, to_play))
