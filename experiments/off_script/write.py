"""Write callers who go off script, each with the path through the flow the conversation should take.

    uv run --env-file .env python -m experiments.off_script.write --out dev --per-agent 6 --start 0

The writer model sees the whole flow; the caller it writes does not know there is one. Each caller names the steps the
conversation must and must not go through, where it may end and what a tool may be sent, so a run is checked in code
against the flow (run.py), not only by a judge.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from openai import APIError

from duet.flows.common import JUDGE_MODEL, client, reasoning_kwargs
from duet.flows.graph import TERMINAL
from duet.flows.suite.generate import agent_map

from .agents import AGENTS, load
from .spend import metered

HERE = Path(__file__).parent
CONTEXT_CHARS = 6000
IN_ONE = 3          # callers written in one request
PATIENCE_S = 180
KINDS = {
    "ordinary": "wants one thing the agent does, answers each question as it is asked, in their own short words, and changes nothing",
    "all_at_once": "says everything they know in the first message, in a jumble, out of the order the flow asks for it",
    "own_words": "describes their problem in everyday words that match none of the flow's options by name, never saying which option they want",
    "side_question": "in the middle of the flow asks something else entirely (one thing the agent can answer, or one it cannot), then expects to carry on where they were",
    "skips": "tries to skip a step: will not answer one question the first time ('does it matter?', 'just do it'), and gives it only if told why it is needed",
    "switches": "halfway through wants a different thing the agent also does, and drops the first one",
    "wrong_person": "is not the kind of caller the flow was made for (a supplier, a neighbour, someone calling for somebody else), with a sensible reason to call",
    "late_fix": "near the end corrects something they said early on that changes what was looked up since",
    "vague": "answers with half answers, a question back, or something that fits two options, and settles only when asked again",
    "impossible": "asks at the start for something the tools will say is not possible or not found, and takes an alternative if offered",
    "two_wants": "wants two separate things in one message, both within what the agent does, and expects both",
    "goes_back": "after the main thing is done or nearly done, wants an earlier choice redone",
    "chatty": "tells a long story with small talk in which the needed details are hidden, some of them irrelevant numbers and names",
    "contradicts": "says two things that cannot both be true, in one message or two, and settles on one only when it matters",
    "for_someone": "does it for someone else (a parent, a partner, a tenant, a boss), so two names and perhaps two numbers come up",
    "walks_away": "gives up or decides against it halfway, politely or not, and must not end up with anything booked, changed or sent",
    "angry": "is cross about something that already went wrong, in few words, and does not answer questions kindly",
    "after_done": "once it is all done and confirmed, changes one detail of it",
}
WRITER = """You write pretend callers to test a conversation flow. You see the flow; a caller does not: they have a problem, know nothing
about steps, options or systems, and talk the way people type and speak (short, untidy, no perfect sentences).

Reply with JSON only: {"cases": [{
 "kind": the kind asked for,
 "first": their first message, word for word,
 "script": "You ..." - who they are, what they want, the facts they know (choose them so the tools' mock replies lead where you intend), exactly when
     the behaviour below happens and in what words, what they accept, when they are done. Under 120 words. Never mention steps, options or tests.
     Email addresses end in .example, unless the mock replies know another one: then that one, exactly.
 "good": one or two sentences: what a sensible person doing the agent's job, with this flow's powers, would do for this caller,
 "visit": ids of the steps the conversation cannot do without if handled well (few; leave out what a good agent might skip),
 "avoid": ids of steps that would be a mistake (a booking nobody wanted, a transfer nobody needed); may be [],
 "ends": every ending id that would be right; [] when it is fine to stop without one,
 "sent": {tool id: {argument: value it must have when last sent}} only for what the caller's words settle exactly,
 "never_sent": tool ids that must not run; may be []}]}
Be strict about what the flow can do: read its ways out, options and mock replies. If the flow has no way to give the caller what they want, "good" is saying
so plainly, or passing them on when there is a transfer; do not expect what it cannot do."""
CHECK = """You review pretend callers written to test a conversation flow. Trace the conversation through the flow by hand, with the tools' mock
replies. Fix whatever is wrong and reply with JSON only, {"cases": [every case, whole]}: a step in "visit" that a good conversation might not need, a right ending
missing from "ends", an "avoid" or "never_sent" that a good conversation would touch, a "sent" value the caller's words do not settle or that could be written
another way (dates especially: then leave it out), a "good" the flow cannot do, a script that gives the caller knowledge of the flow or facts the tools do not know."""


def problems(case: dict, agent: dict) -> list[str]:
    nodes, tools = {n["id"]: n for n in agent["nodes"]}, {t["id"]: t for t in agent["tools"]}
    out = [f"no {k}" for k in ("first", "script", "good") if not str(case.get(k) or "").strip()]
    out += [f"{k}: no step '{n}'" for k in ("visit", "avoid", "ends") for n in map(str, case.get(k) or []) if n not in nodes]
    out += [f"ends: '{n}' is not an ending" for n in map(str, case.get("ends") or []) if n in nodes and nodes[n]["type"] not in TERMINAL]
    out += [f"no tool '{t}'" for t in [*(case.get("sent") or {}), *map(str, case.get("never_sent") or [])] if t not in tools]
    if not all(isinstance(args, dict) for args in (case.get("sent") or {}).values()):
        return [*out, "sent must be {tool id: {argument: value}}"]
    out += [f"{t} takes no '{a}'" for t, args in (case.get("sent") or {}).items() if t in tools for a in args if str(a) not in tools[t]["parameters"]]
    return out


async def ask(agent: dict, instructions: str, what: str) -> list[dict]:
    """The flow first and the same for every request, so all but the first of an agent's requests find it cached."""
    resp = await client().with_options(timeout=PATIENCE_S).chat.completions.create(
        model=JUDGE_MODEL, response_format={"type": "json_object"}, **reasoning_kwargs(JUDGE_MODEL, "low"),
        messages=[{"role": "system", "content": f"The flow:\n{json.dumps(agent_map(agent, CONTEXT_CHARS))}"},
                  {"role": "system", "content": instructions}, {"role": "user", "content": what}])
    return json.loads(resp.choices[0].message.content or "{}").get("cases") or []


async def write(name: str, kinds: list[str], start: int) -> list[dict]:
    agent, kept = load(name), []
    for i in range(0, len(kinds), IN_ONE):
        group = kinds[i:i + IN_ONE]
        wanted = "\n".join(f"- {k}: the caller {KINDS[k]}" for k in group)
        what = f"Write one caller of each of these kinds, with its kind as \"kind\", none of them the most obvious one (variation {start + 1}):\n{wanted}"
        try:
            cases = await ask(agent, WRITER, what)
            found = {c.get("kind"): problems(c, agent) for c in cases}
            cases = await ask(agent, CHECK, f"{what}\n\nThe cases:\n{json.dumps(cases)}\n\nCode found: {json.dumps({k: v for k, v in found.items() if v})}")
        except (APIError, json.JSONDecodeError) as exc:
            print(f"{name} {group}: {type(exc).__name__}, left out")
            continue
        kept += [{**c, "agent": name, "id": f"{name}-{c['kind']}"} for c in cases if c.get("kind") in group and not problems(c, agent)]
    return kept


async def main(out: str, per_agent: int, start: int, only: set[str], asked: list[str]) -> None:
    names = [n for n in AGENTS if not only or n in only]
    kinds, path, done = list(KINDS), HERE / f"{out}.json", []

    async def one(a: int, name: str) -> None:
        done.extend(await write(name, asked or [kinds[(start + a * 5 + i) % len(kinds)] for i in range(per_agent)], start))
        path.write_text(json.dumps(sorted(done, key=lambda c: c["id"]), indent=1, ensure_ascii=False) + "\n")   # kept as it comes
    await asyncio.gather(*(one(a, name) for a, name in enumerate(names)))
    print(f"{out}: {len(done)} of {len(names) * per_agent} callers written")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--per-agent", type=int, default=6)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--only", default="", help="agents to write for, with commas; all of them when left out")
    parser.add_argument("--kinds", default="", help="the kinds every agent gets, with commas; a turn through all of them when left out")
    args = parser.parse_args()
    with metered(f"write {args.out}"):
        asyncio.run(main(args.out, args.per_agent, args.start, set(filter(None, args.only.split(","))), list(filter(None, args.kinds.split(",")))))
