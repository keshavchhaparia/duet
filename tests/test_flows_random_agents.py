"""Random replies of the model through the real agents (templates, demos, the ones Pilot built): whatever the notes say, a turn
never breaks and the caller always hears something. test_flows_random.py checks deeper rules, on one flow made for it.

A longer run: ``DUET_FUZZ_PER_AGENT=1500 pytest tests/test_flows_random_agents.py``."""

import asyncio
import json
import os
import random

import pytest

from duet.flows.conversation import FlowConversation
from duet.flows.graph import CallState, edges_of
from experiments.off_script.agents import AGENTS, load

PER_AGENT = int(os.getenv("DUET_FUZZ_PER_AGENT", "60"))
TURNS, PATIENCE_S = 14, 10
SAID = ["Tuesday", "9 am", "5550142", "Maya Chen", "4", "APT-1042", "x@y.example", "4, maybe 5", "no", "yes"]


def value(r: random.Random, detail: dict) -> str:
    return r.choice(detail["options"] if detail["type"] == "enum" else ["yes", "no"] if detail["type"] == "boolean" else SAID)


def notes(r: random.Random, st: CallState) -> str:
    """Notes a model could write here, sensible or not: this step's details, any other's, and a way out that may not be one."""
    if st.to_check:
        return f"[set fits={r.choice(['yes', 'no'])}]"
    asked = [v for v in st.var_defs if v not in st.found_by_system]
    ops = [f"set {v}={value(r, st.var_defs[v])}" for v in asked if r.random() < (.6 if v in (st.cur().get("collects") or []) else .05)]
    ops += [f"wrong {v}" for v in asked if r.random() < .02]
    # One step is made up, as a real model does ("go get_slots").
    # An ending has no way out: there a model names a global step, or the one the call has just come from.
    ways = [e["to"] for _, e in edges_of(st.cur())] or [*st.globals(), *st.visited[-3:], "back"]
    ops.append(r.choice([f"go {r.choice(ways)}"] * 5 + [f"go {r.choice(list(st.nodes))}", "go back", "go get_slots"] + ["stay"] * 3))
    return f"[{'; '.join(ops)}]"


async def play(name: str, seed: int) -> None:
    r, agent = random.Random(seed), load(name)

    def model(*_):
        async def words():
            yield f"{notes(r, conv.state)} {r.choice(['Okay.', 'One moment.', 'What else?'])}"
        return words()

    async def tool(spec: dict, _args: dict) -> dict:
        mock = spec.get("mock") or {}
        return r.choice([{"error": "down"}, mock.get("default") or {"ok": True}, *(c["reply"] for c in mock.get("cases") or [])])

    conv = FlowConversation(agent, r.choice(["chat", "voice"]), stream=model, tool=tool)
    async for _ in conv.start():
        pass
    for turn in range(TURNS):
        if conv.ended:
            break
        async with asyncio.timeout(PATIENCE_S):
            said = "".join([p async for p in conv.send(r.choice(SAID))])
        assert said.strip(), f"{name}, conversation {seed}, turn {turn}: the caller heard nothing at {conv.state.node}"
    json.dumps(conv.snapshot())     # a chat is saved between turns


@pytest.mark.parametrize("name", AGENTS)
async def test_no_notes_break_a_turn_or_leave_the_caller_in_silence(name):
    for seed in range(PER_AGENT):
        await play(name, seed)
