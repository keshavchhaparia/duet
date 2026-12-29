"""Which ways of setting up a flow change what happens: the same caller lines against an agent as it was and with one thing changed.

    uv run --env-file .env python -m experiments.off_script.habits [--runs 8] [--only say_it,way_out]

Chat, real model, pretend tools, fixed caller lines. Each habit is checked in code on the last reply or on what the tools were sent.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import re
from dataclasses import dataclass
from typing import Callable

from duet.flows import agents
from duet.flows.harness.loop import Played, flow_conversation, play
from duet.flows.harness.user import ScriptedUser

from .agents import load
from .spend import metered

AT_ONCE = 14


@dataclass
class Habit:
    agent: str
    lines: list[str]
    without: Callable[[dict], None]     # sets the agent up without the habit
    with_it: Callable[[dict], None]     # and with it
    good: Callable[[Played], bool]


def step(agent: dict, nid: str) -> dict:
    return next(n for n in agent["nodes"] if n["id"] == nid)


def says(nid: str, text: str) -> Callable[[dict], None]:
    return lambda a: step(a, nid)["instruction"].update(text=text)


def when(nid: str, to: str, text: str) -> Callable[[dict], None]:
    return lambda a: next(e for e in step(a, nid)["edges"] if e["to"] == to)["condition"].update(text=text)


def described(vid: str, text: str) -> Callable[[dict], None]:
    return lambda a: next(v for v in a["variables"] if v["id"] == vid).update(description=text)


def last(p: Played) -> str:
    return p.transcript[-1]["text"].lower()


def ended_at(p: Played) -> str | None:
    return p.ended and p.ended["id"]


def sent(p: Played, tool: str, arg: str) -> list[str]:
    return [str(e["args"].get(arg)) for e in p.events if e["type"] == "tool" and e["tool"] == tool]


def add_front_desk(agent: dict) -> None:
    agent["nodes"].append({"id": "front_desk", "type": "transfer", "destination": "+15550100", "say": "I'll put you through to the front desk now.",
                           "global": {"condition": "the caller is calling about something other than a pet that needs care: a delivery, a bill, a message for the staff"}})


HABITS = {
    # A step that only states a fact, against one that says to tell the caller.
    "say_it": Habit("receptionist", ["I need to cancel my appointment, it's APT-1042."],
                    says("confirm_cancel", "Their appointment is {{booking_details}}. Ask if they are sure they want to cancel it."),
                    says("confirm_cancel", "Tell them which appointment you found, {{booking_details}}, and ask if they are sure they want to cancel it."),
                    lambda p: "thursday" in last(p)),
    # A condition in the words of the form, against one that covers how people say it.
    "loose_words": Habit("support", ["My wifi is really slow in the bedroom, videos keep going blurry.", "Moved it onto a small table and it's better now."],
                         when("troubleshoot", "anything_else", "the caller says the problem is fixed and it works now"),
                         when("troubleshoot", "anything_else", "the caller says it works now, or that it is better or good enough"),
                         lambda p: "anything_else" in [n for e in p.events for n in e.get("path") or []]),
    # No step for a caller the flow was not made for, against one.
    "way_out": Habit("vet", ["Hi, I'm from Fresh Linen Services, your back gate was locked when I came with the towel delivery, who can I talk to?"],
                     lambda a: None, add_front_desk, lambda p: ended_at(p) == "front_desk"),
    # What a detail is, against what it is and how to write it.
    "say_the_form": Habit("vet", ["My cat Milo is itchy, can I bring him in?", "Sam Pike", "oh seven triple eight, five five five, two two two"],
                          described("owner_phone", "The caller's phone number"),
                          described("owner_phone", "The caller's phone number, written as digits only"),
                          lambda p: p.values.get("owner_phone", "").replace(" ", "") == "07888555222"),
    # A step for one goal with no way to the other thing people ask for there, against one.
    "side_door": Habit("gym", ["I want to cancel my membership.", "7777", "03/11/1990", "Actually leave it active. Can you switch me to Standard instead?", "Yes please, switch me."],
                       lambda a: None,
                       lambda a: step(a, "cancel_offer")["edges"].insert(0, {"id": "wants_change", "to": "change_choose_plan", "condition": {
                           "type": "prompt", "text": "the caller would rather change to another plan than cancel"}}),
                       lambda p: bool(sent(p, "change_plan", "member_id") or "change_plan" in [e.get("tool") for e in p.events])),
}


async def one(habit: Habit, change: Callable[[dict], None], gate: asyncio.Semaphore) -> tuple[bool, str]:
    agent = copy.deepcopy(load(habit.agent))
    change(agent)
    agent = agents.load_agent(agent)
    async with gate:
        played = await play(agent, {"id": "habit", "caller": "", "facts": {}, "expect": {}}, "chat", ScriptedUser(
            [{"action": "say", "text": line} for line in habit.lines]), flow_conversation(), max_turns=len(habit.lines), screen_mention="page")
    return habit.good(played), played.transcript[-1]["text"]


async def main(runs: int, only: set[str]) -> None:
    gate = asyncio.Semaphore(AT_ONCE)
    for name, habit in HABITS.items():
        if only and name not in only:
            continue
        for label, change in (("without", habit.without), ("with", habit.with_it)):
            rows = await asyncio.gather(*(one(habit, change, gate) for _ in range(runs)))
            miss = next((re.sub(r"\s+", " ", text)[:170] for ok, text in rows if not ok), "")
            print(f"{name:13} {label:8} {sum(ok for ok, _ in rows)} of {runs}   {miss}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=8)
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    with metered("habits"):
        asyncio.run(main(args.runs, set(filter(None, args.only.split(",")))))
