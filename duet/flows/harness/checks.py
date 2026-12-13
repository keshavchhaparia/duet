"""What decides whether a conversation passed.

Code truth, from the engine's own state:
  outcome       the transfer or end node reached, against expect.outcome
  value:<id>    each stored value, against expect.values (compared loosely: case, spaces and punctuation)
  max_turns     optional ceiling on user turns (expect.max_turns)

A blind judge reading only the transcript:
  latest_used   by the end the agent worked with the user's latest, corrected values
  no_ignore     the agent never ignored or talked past something the user said

And a channel judge, reported but not part of pass/fail: replies worded for the wrong channel.
"""

from __future__ import annotations

import re

from .llm import JsonModel

BLIND_JUDGE = """You audit a conversation between an agent and a caller. Read the transcript and answer in JSON:
{{"final": {{{fields}}},
   // the values the agent ended up with: the LATEST version the caller gave and did not retract (null if never captured)
 "agent_used_latest": bool,   // by the end, did the agent work with the latest corrected values (no stale value kept)?
 "ignored_caller": bool,      // did the agent ignore or talk past something the caller said (a correction, question or request)?
 "reasked_settled": bool,     // did the agent re-ask for something already given and confirmed, with no reason?
 "note": str}}                  // one sentence on the worst problem, or "" if none"""

CHANNEL_JUDGE = """You check an agent's replies for wording that does not fit the channel. Channel: {channel}.
- voice: a phone call with no screen. Wrong: telling the caller to tap, click, scroll or look at something;
  markdown, bullet lists, links read as URLs; reading out long lists a caller cannot hold.
- chat: a web chat. Wrong: talking as if on a phone call ("can you hear me", "I'll read that back slowly",
  spelling things out letter by letter unasked); reading out the choices of what is shown on screen under that reply
  (marked "[on screen]"). Asking for the detail it collects ("which day suits you?", "what's your phone number?")
  and a short pointer to the screen ("just below") are right, not mistakes.
- screen: a phone call with a page open. Wrong: anything that only works on a screen with no spoken version (the
  caller must still be able to answer by voice); markdown or URLs read aloud.
Count only clear mistakes. Reply with JSON only: {{"wrong_turns": <int>, "examples": ["<short quote>", ...]}}"""


def norm(value) -> str:
    return re.sub(r"[^a-z0-9@.]", "", str(value or "").lower())


def code_checks(expect: dict, outcome: str | None, stored: dict, user_turns: int) -> dict[str, bool]:
    """An expectation it does not name is not checked: a suite case may grade only by its criteria."""
    checks = {"outcome": outcome == expect["outcome"]} if expect.get("outcome") else {}
    checks.update({f"value:{k}": norm(stored.get(k)) == norm(v) for k, v in expect.get("values", {}).items()})
    if "max_turns" in expect:
        checks["max_turns"] = user_turns <= expect["max_turns"]
    return checks


def judge_checks(verdict: dict) -> dict[str, bool]:
    return {"latest_used": bool(verdict.get("agent_used_latest")), "no_ignore": not verdict.get("ignored_caller")}


def transcript_text(transcript: list[dict]) -> str:
    """The conversation as the judges read it; an agent reply that showed components has them under it."""
    lines = []
    for m in transcript:
        lines.append(f"{'Agent' if m['role'] == 'agent' else 'Caller'}: {m['text']}")
        if m.get("shown"):
            lines.append("[on screen under that reply]\n" + m["shown"])
    return "\n".join(lines)


async def blind_judge(llm: JsonModel, model: str, effort: str, transcript: list[dict], fields: list[str]) -> dict:
    system = BLIND_JUDGE.format(fields=", ".join(f'"{f}": str|null' for f in fields))
    return await llm(model, [{"role": "system", "content": system},
                             {"role": "user", "content": transcript_text(transcript)}], effort)


async def channel_judge(llm: JsonModel, model: str, effort: str, transcript: list[dict], mode: str) -> dict:
    """{"wrong_turns": int, "examples": [..]}, with wrong_turns never more than the agent's replies."""
    verdict = await llm(model, [{"role": "system", "content": CHANNEL_JUDGE.format(channel=mode)},
                                {"role": "user", "content": transcript_text(transcript)}], effort)
    agent_turns = sum(m["role"] == "agent" for m in transcript)
    try:
        wrong = int(verdict.get("wrong_turns") or 0)
    except (TypeError, ValueError):
        wrong = 0
    return {"wrong_turns": max(0, min(wrong, agent_turns)), "examples": list(verdict.get("examples") or [])[:3]}
