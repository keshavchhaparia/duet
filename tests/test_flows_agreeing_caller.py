"""A caller who agrees to everything, and a model that notes each detail its step asks for and takes one of its ways out,
through the real agents (templates, demos, the ones Pilot built). Nothing here is hard for the agent, so the call must get
on: it never stands still, and never waits in front of a system step that has all it needs. No model is asked.

test_flows_random_agents.py sends notes of any kind and checks only that a turn never breaks. This one sends sensible
notes and checks that the job gets done. It found, with no model, why a caller heard "Sorry, I lost that" in a real call.

A longer run: ``DUET_AGREEING_PER_AGENT=300 pytest tests/test_flows_agreeing_caller.py``."""

import asyncio
import os
import random
import re

import pytest

from duet.flows.conversation import FlowConversation
from duet.flows.graph import CallState, component_options, edges_of
from duet.flows.tools import is_optional
from experiments.off_script.agents import AGENTS, load

PER_AGENT = int(os.getenv("DUET_AGREEING_PER_AGENT", "30"))
TURNS, PATIENCE_S, STANDS_STILL_AFTER = 16, 10, 3
# What a caller would say for a detail, by what its name and description call it.
KINDS = [(r"e-?mail", "x@y.example"), (r"phone|mobile|number to call", "5550142"), (r"date|day|when", "2099-03-04"),
         (r"time|slot", "10:00 am"), (r"how many|number of|count|months|nights|guests|people", "2")]


def value(st: CallState, detail: str) -> str:
    """A sensible value: one of the choices on offer when there are any."""
    spec, offers = st.var_defs[detail], st.offers(detail)
    offered = component_options(st, offers) if offers else None
    if offered:
        return offered[0]
    if spec["type"] == "enum":
        return spec["options"][0]
    if spec["type"] == "boolean":
        return "yes"
    text = f"{detail} {spec.get('description', '')}".lower().replace("_", " ")
    return next((say for what, say in KINDS if re.search(what, text)), "Maya Chen")


class Model:
    """Notes a careful model would write: this step's details, a yes to what was read back or asked before sending, and one
    way out, never the same one twice from a step. A further reply in the same turn moves nothing."""

    def __init__(self, r: random.Random, go_ahead: str = "yes", at_once: int | None = None):
        self.r, self.replies, self.first, self.tried, self.go_ahead = r, 0, True, set(), go_ahead
        self.at_once = at_once     # how many new details a turn gives; None = all the step asks for

    def notes(self, st: CallState) -> str:
        if st.to_check:
            return "[set fits=yes]"
        node = st.cur()
        wanted = [*(node.get("collects") or []), *(v for v in (st.not_sent or {}).get("missing", []) if v in st.vars)]
        ops = [f"set {v}={value(st, v)}" for v in dict.fromkeys(wanted) if not st.vars[v].value][:self.at_once]
        ops += [f"confirm {v}" for v in st.vars if st.vars[v].status == "heard"]
        ops += [f"set {tool}={self.go_ahead}" for tool in st.questions.open]
        ways = [e["to"] for _, e in edges_of(node) if e["to"] != st.node] or [g for g in st.globals() if g != st.node]
        ways = [w for w in ways if st.nodes[w]["type"] != "end"] or ways
        ways = [w for w in ways if (st.node, w) not in self.tried] or ways
        # One detail a turn: a careful model leaves a step only once it has what the step collects.
        unfinished = self.at_once and any(not st.vars[v].value for v in node.get("collects") or [])
        if ways and self.first and not unfinished:
            way = self.r.choice(ways)
            self.tried.add((st.node, way))
            ops.append(f"go {way}")
        self.first = False
        return f"[{'; '.join(ops)}]"


async def play(name: str, seed: int) -> str | None:
    """One call, until a request that needed a yes is sent or the call comes back to where it has been. Returns what went
    wrong, if anything did."""
    model, sent, been, same = Model(random.Random(seed)), [], set(), 0

    def stream(*_):
        async def words():
            model.replies += 1
            yield f"{model.notes(conv.state)} Reply {model.replies}."     # never the same words twice
        return words()

    async def tool(spec: dict, _args: dict) -> dict:
        sent.append(spec["id"])
        return (spec.get("mock") or {}).get("default") or {"ok": True}

    def state() -> tuple:
        st = conv.state
        return st.node, tuple(sorted((k, v.value) for k, v in st.vars.items())), bool(st.questions.now), len(sent)

    conv = FlowConversation(load(name), "chat", stream=stream, tool=tool)
    async for _ in conv.start():
        pass
    for _ in range(TURNS):
        if conv.ended:
            return None
        before, model.first = state(), True
        async with asyncio.timeout(PATIENCE_S):
            said = "".join([p async for p in conv.send("yes")])
        st, after = conv.state, state()
        if any(st.tool(t)["ask_first"] for t in sent) or after[0] != before[0] and after[0] in been:
            return None
        been |= {before[0], after[0]}
        same = same + 1 if before == after and not conv.ended else 0
        if same >= STANDS_STILL_AFTER:
            return f"stands still at {st.node}, saying: {said[:120]}"
        node = st.cur()
        ahead = (node.get("always_edge") or {}).get("to")
        # A step that only tells (a price) may wait for their reply before a lookup; before a request that needs a yes it asks.
        if (not conv.ended and node["type"] == "conversation" and ahead and st.nodes[ahead]["type"] == "function"
                and (node.get("collects") or st.asks_first(ahead))
                and all(st.vars[v].status == "done" for v in node.get("collects") or [])
                and not (st.questions.now or st.not_sent or st.missing(ahead) or st.nodes[ahead]["tool"] in sent)):
            return f"waits at {st.node} in front of {ahead}, which has all it needs, saying: {said[:120]}"
    return None


@pytest.mark.parametrize("name", AGENTS)
async def test_a_call_with_nothing_hard_in_it_gets_on(name):
    for seed in range(PER_AGENT):
        wrong = await play(name, seed)
        assert not wrong, f"{name}, conversation {seed}: {wrong}"


async def refuse(name: str, seed: int) -> str | None:
    """One call in which the caller gives everything and says no each time a yes is asked for before sending."""
    model, sent, refused = Model(random.Random(seed), go_ahead="no"), [], 0

    def stream(*_):
        async def words():
            model.replies += 1
            yield f"{model.notes(conv.state)} Reply {model.replies}."
        return words()

    async def tool(spec: dict, _args: dict) -> dict:
        sent.append(spec["id"])
        return (spec.get("mock") or {}).get("default") or {"ok": True}

    conv = FlowConversation(load(name), "chat", stream=stream, tool=tool)
    async for _ in conv.start():
        pass
    for _ in range(TURNS):
        if conv.ended:
            break
        asked, model.first = bool(conv.state.questions.now), True
        async with asyncio.timeout(PATIENCE_S):
            said = "".join([p async for p in conv.send("no" if asked else "yes")])
        st = conv.state
        if unasked := [t for t in sent if st.tool(t)["ask_first"]]:
            return f"sent {unasked[0]} though the caller said no"
        refused += asked
        if asked and st.questions.now and refused >= STANDS_STILL_AFTER:
            return f"asks for the same yes again at {st.node}, saying: {said[:120]}"
    return None


@pytest.mark.parametrize("name", AGENTS)
async def test_nothing_is_sent_after_a_no_and_the_yes_is_not_asked_for_ever(name):
    for seed in range(PER_AGENT):
        wrong = await refuse(name, seed)
        assert not wrong, f"{name}, conversation {seed}: {wrong}"


async def one_at_a_time(name: str, seed: int) -> str | None:
    """One call in which each turn gives one detail. Returns the first request sent with a detail nobody had given."""
    model, empty = Model(random.Random(seed), at_once=1), []

    def stream(*_):
        async def words():
            model.replies += 1
            yield f"{model.notes(conv.state)} Reply {model.replies}."
        return words()

    async def tool(spec: dict, args: dict) -> dict:
        empty.extend(f"{spec['id']} sent with no {p}" for p, d in spec["parameters"].items()
                     if p in args and not str(args[p]).strip() and not is_optional(d))
        return (spec.get("mock") or {}).get("default") or {"ok": True}

    conv = FlowConversation(load(name), "chat", stream=stream, tool=tool)
    async for _ in conv.start():
        pass
    for _ in range(2 * TURNS):
        if conv.ended or empty:
            break
        model.first = True
        async with asyncio.timeout(PATIENCE_S):
            async for _ in conv.send("yes"):
                pass
    return empty[0] if empty else None


@pytest.mark.parametrize("name", AGENTS)
async def test_nothing_is_sent_with_a_detail_nobody_gave(name):
    """Three steps that each always moved on were left before they had their details, and slots were looked up for a postcode
    nobody had given (2027-01-01). A model that gives everything at once never saw it."""
    for seed in range(PER_AGENT):
        wrong = await one_at_a_time(name, seed)
        assert not wrong, f"{name}, conversation {seed}: {wrong}"
