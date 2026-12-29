"""Generated conversations against the real flow engine, and an oracle that watches only the outside world.

One conversation is a ``Plan``: a seed, how many steps it has, and which kinds of trouble are left out. Everything
in it (the flow, the person, a hostile scripted model, the tools) comes from the seed, on a clock that jumps instead
of waiting, so a plan always plays the same way and a failing one can be made smaller and replayed.

The rules, written down before reading the engine authors' own tests. "Sent" is what a tool was really called with,
"heard" is what the person was really told; the engine's state is used to invent likely input, never to judge.

  yes         A tool that asks first goes out only after a yes, noted once its question was heard to the end and the
              person had spoken since, and the last such question named exactly the values sent.
  once        The same change never goes out under two keys, never again after it was answered as done, and never while
              it is still on its way. Every change carries a key.
  notes       Nothing written as notes is heard: no "[set ...]", no "[]", no "go step".
  fixed       A set line that says something happened is heard only when it did: "is booked" needs that booking,
              "was refused" a refusal (not a missing answer), a goodbye or a transfer needs the conversation to end so.
  overlap     Two changes by the same tool are never on their way at once.
  question    When the engine asks before sending, the model's own version of it is not heard beside it.
  again       After a no, the same question is not asked again until a detail changes or the person asks for it, and
              notes that hold the no and a way out are not answered with it. Nor does a question follow its own yes,
              given in the very next turn, unless they had to hear first
              what became of an earlier request of that tool.
  claim       Words that announce a booking step are not heard when the notes lead there and nothing was sent.
  ends        A turn finishes and raises nothing but ModelFailed.
  silence     A turn that finishes says something, unless it ended the conversation before.
  restore     Kept as JSON between all turns, a conversation goes exactly as if it had never stopped.
  stale       A value given or looked up for another day never reaches a tool with this one.
  history     What the engine keeps as its last words is what was heard.
  system      A value only a system fills is never the model's or the page's invention.
  split       How the model's text is cut into pieces changes nothing.
  stuck       After any trouble, a willing person, a model with the right notes and working tools reach an ending.
"""

from __future__ import annotations

import asyncio
import copy
import json
import random
import re
import selectors
from collections import Counter
from contextlib import aclosing
from dataclasses import dataclass, field, replace

from loguru import logger

from duet.flows import agents, graph_turn, tool_runs
from duet.flows.flow_config import edges_of
from duet.flows.model import ModelFailed
from duet.flows.prompt_turn import Call

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
TROUBLE = ("cuts", "model_down", "tool_faults", "delays", "hostile", "taps", "events", "restarts", "half_heard", "page_gone",
           "odd_shape", "decor", "prompt_agent")
MAX_CALLS = 12       # model requests or tool calls in one turn: more is a loop
TURN_LIMIT_S = 200   # on the jumping clock: longer is a hang
TAIL = 16            # turns a willing person is given to reach an ending


@dataclass(frozen=True)
class Plan:
    seed: int
    steps: tuple[int, ...] = tuple(range(10))
    off: frozenset[str] = frozenset()   # the kinds of TROUBLE left out
    tail: bool = True                   # finish with a willing person
    restored: bool = False              # through JSON between all turns
    split: int = 0                      # another way of cutting the model's text

    def __str__(self) -> str:
        return (f"Plan({self.seed}, steps={self.steps}, off=frozenset({sorted(self.off)}), tail={self.tail}, "
                f"restored={self.restored}, split={self.split})")


class Broken(BaseException):   # not an Exception: a tool's own failures are caught by the engine, a broken rule is not
    def __init__(self, rule: str, why: str):
        super().__init__(f"{rule}: {why}")
        self.rule, self.why = rule, why


# ---- a clock that jumps -------------------------------------------------------------------------

class NoNetwork(selectors.SelectSelector):
    def select(self, timeout=None) -> list:
        return []


class JumpingLoop(asyncio.SelectorEventLoop):
    """Sleeps take no real time, and a program with nothing left to wait for is a hang, said at once."""
    now = 0.0

    def __init__(self):
        super().__init__(NoNetwork())

    def time(self) -> float:
        return self.now

    def _run_once(self) -> None:
        if not self._ready:
            due = [h.when() for h in self._scheduled if not h.cancelled()]
            if not due:
                raise Broken("ends", "nothing is running and nothing will wake the turn")
            self.now = max(self.now, min(due))
        super()._run_once()


async def code_in_process(source: str, values: dict, timeout_ms: int) -> dict:
    """run_code without its child process (tens of ms each, and real time); that process has tests of its own."""
    await asyncio.sleep(0.02)
    scope = {"values": dict(values), "result": {}}
    try:
        exec(source, scope)  # noqa: S102 - the source is this file's own
    except Exception as exc:  # noqa: BLE001 - as the real runner reports it
        return {"error": f"{type(exc).__name__}: {exc}"}
    return scope["result"]


# ---- flows --------------------------------------------------------------------------------------

def eq(to: str, *rules, match: str = "all") -> dict:
    return {"to": to, "condition": {"type": "equation", "match": match, "rules": [list(r) for r in rules]}}


def when(to: str, text: str = "it fits") -> dict:
    return {"to": to, "condition": {"type": "prompt", "text": text}}


BOOKED, REFUSED = "Done, {{day}} is booked under {{ref}}.", "That booking was refused."
BYE, DESK, DECLINED = "Goodbye from the studio.", "Handing over to the desk now.", "Fine, leaving it there."
ENDINGS = {"bye": BYE, "desk": DESK, "human": DESK, "declined": DECLINED}


@dataclass
class AskFirst:
    tool: dict                # what is set on the tool
    step: dict | None         # what the step that settles the booking gets (tools, edges); None: no such step
    calls: bool               # the booking is the model's own call, not a step


def ask_first(rng: random.Random, tool: str, named: list[str], booked: str, declined: str | None) -> AskFirst:
    """How a flow says "ask the person before sending this": the one place that knows. The booking is reached over an
    edge the model takes, straight from the last detail, or by the model's own call."""
    leads = rng.choices(["prompt", "straight", "call"], [4, 3, 3])[0]
    # Going back to ask the day again needs a prompt edge: over an equation the settled day would walk straight back.
    out = [when(declined, "they want to stop")] if declined else [when("ask_day", "they want another day"), when("declined", "they want to stop")]
    # Over an equation from the step with the last detail there may be a way out beside it, for a no.
    step = {"prompt": {"edges": [when("book", "the details are settled"), *out]}, "straight": None,
            "call": {"tools": ["book"], "edges": [eq(booked, ["ref", "exists"]), *out]}}[leads]
    return AskFirst(asks(rng, tool, named), step, leads == "call")


def asks(rng: random.Random, tool: str, named: list[str]) -> dict:
    names = ["{{" + v + "}}" for v in named]
    question = f"Shall I {tool} {names[0]}" + (" with " if names[1:] else "") + " and ".join(names[1:]) + "?"
    return {"ask_first": True, "question": question if rng.random() < .75 else ""}


def make_flow(rng: random.Random, decor: bool = True, retry: bool = True) -> dict:
    """A booking flow in one of many shapes. The one thing they share: the person is asked first (``ask_first``).
    ``decor`` adds the steps a booking does not need."""
    def maybe(p: float) -> bool:
        return rng.random() < p

    extra = (lambda p: maybe(p) and decor)
    has = {k: extra(p) for k, p in {"greet": .5, "quote": .7, "fee": .4, "time": .6, "name": .4, "split": .3, "extract": .25,
                                    "faq": .5, "human": .5, "ticket": .4, "topic": .3}.items()}
    has["fee"] &= has["quote"]
    has["total"] = not has["quote"] and extra(.5)   # a value the model works out: no question asks for it, no tool finds it
    named = ["day"] + (["time"] if has["time"] else []) + (["fee" if has["fee"] else "price"] if has["quote"] else []) + (["total"] if has["total"] else [])
    ask = ask_first(rng, "book", named, "booked", "declined" if maybe(.5) else None)
    # After the model's own call the reply goes on only in a step that speaks, not in an ending.
    done, trouble = ("booked_bye" if maybe(.25) and not ask.calls else "booked"), "refused"
    variables = [
        {"id": "day", "description": "the day", "question": "Which day?", "confirm": maybe(.3),
         **({"type": "enum", "options": DAYS} if maybe(.5) else {})},
        {"id": "time", "description": "the time", "question": "What time?", "depends_on": ["day"], "confirm": maybe(.2)},
        {"id": "name", "description": "their name", "question": "And your name?", "confirm": maybe(.4)},
        {"id": "topic", "description": "what it is about", "question": "What is it about?"},
        {"id": "note", "description": "anything to pass on"},
        {"id": "price", "description": "the price", "depends_on": ["day"]},
        {"id": "fee", "description": "price with the fee", "depends_on": ["price"]},
        {"id": "total", "description": "total price, worked out from the day", "depends_on": ["day"]},
        {"id": "ref", "description": "booking reference", "depends_on": named}]
    tools = [{"id": "book", "description": "books it", "url": "https://studio.example/book",
              "parameters": {v: v for v in named}, "response_variables": {"ref": "ref"},
              **ask.tool},
             {"id": "quote", "description": "the price for a day", "url": "https://studio.example/quote",
              "parameters": {"day": "day"}, "response_variables": {"price": "price"}},
             {"id": "ticket", "description": "opens a ticket", "url": "https://studio.example/ticket", "changes": True,
              "parameters": {"topic": "topic", "note": "note (optional)"}, **(asks(rng, "ticket", ["topic"]) if maybe(.6) else {})}]

    def talk(nid: str, text: str = "Talk about it.", static: float = 0.0, **more) -> dict:
        return {"id": nid, "type": "conversation", "name": nid.replace("_", " ").title(),
                "instruction": {"type": "static_text" if maybe(static) else "prompt", "text": text}, **more}

    # The main road, each step leading to the next.
    road = [k for k in ("greet", "topic", "ask_day", "extract", "quote", "fee", "ask_time", "name", "split", "agree")
            if (k != "agree" or ask.step) and has.get(k.removeprefix("ask_"), True)]
    if has["name"] and maybe(.5):   # asked early or late
        road.remove("name")
        road.insert(road.index("ask_day"), "name")
    nodes = []
    for here, nxt in zip(road, [*road[1:], "book"]):
        def on(var: str, nxt=nxt) -> dict:
            return {"edges": [eq(nxt, [var, "exists"])]} if maybe(.5) else {"else_edge": {"to": nxt}}
        if here == "greet":
            how = {"always_edge": {"to": nxt}} if maybe(.4) else {"edges": [when(nxt, "they want to book")]}
            nodes.append(talk("greet", "Hello, this is the studio.", .5, **how))
        elif here == "ask_day":
            shown = [{"id": "days", "type": "buttons", "fills": ["day"], "options": DAYS}] if maybe(.4) else []
            nodes.append(talk("ask_day", "Ask which day.", collects=["day"], components=shown, **on("day")))
        elif here in ("ask_time", "name", "topic"):
            var = here.removeprefix("ask_")
            nodes.append(talk(here, f"Ask for the {var}.", collects=[var], **on(var)))
        elif here == "extract":
            nodes.append({"id": "extract", "type": "extract", "variables": ["day"], "else_edge": {"to": nxt}})
        elif here == "split":
            nodes.append({"id": "split", "type": "logic_split", "edges": [eq(nxt, ["day", "==", "Friday"])], "else_edge": {"to": nxt}})
        elif here == "quote":
            fail = {"failure_edge": {"to": "no_quote"}, "else_edge": {"to": nxt}} if maybe(.5) else {
                "edges": [eq(nxt, ["price", "exists"])], "else_edge": {"to": "no_quote"}}
            nodes.append({"id": "quote", "type": "function", "tool": "quote", "args": {"day": "{{day}}"},
                          "speak_during": rng.choice(["", "Looking that up."]), **fail})
        elif here == "fee":
            nodes.append({"id": "fee", "type": "code", "code": "result = {'fee': str(int(values['price']) + 5)}",
                          "response_variables": {"fee": "fee"}, "else_edge": {"to": nxt}})
    if not ask.step and nodes[-1]["type"] == "conversation" and maybe(.7):
        nodes[-1]["edges"] = [*nodes[-1].get("edges", []), when("declined", "they do not want it")]
    if ask.step:
        both = ["ticket"] if has["ticket"] and maybe(.6) else []   # two questions may be open at once
        nodes.append(talk("agree", "Settle the booking.", **{**ask.step, "tools": [*ask.step.get("tools", []), *both]}))
    nodes.append({"id": "book", "type": "function", "tool": "book", "args": {v: "{{" + v + "}}" for v in named},
                  "speak_during": rng.choice(["", "One second."]),
                  **({"failure_edge": {"to": trouble}, "else_edge": {"to": done}} if maybe(.6) else
                     {"edges": [eq(done, ["ref", "exists"])], "else_edge": {"to": trouble}})})
    if done == "booked":
        nodes.append(talk("booked", BOOKED if maybe(.7) else "Say it is booked.", 1.0, edges=[when("bye", "they are done")]))
        nodes[-1]["instruction"]["type"] = "static_text" if nodes[-1]["instruction"]["text"] == BOOKED else "prompt"
    else:
        nodes.append({"id": "booked_bye", "type": "end", "say": BOOKED})
    nodes.append(talk("refused", REFUSED, .7, edges=[*([when("agree" if ask.step else "ask_day", "try again")] if retry else []), when("desk", "pass them on"), when("bye", "leave it")]))
    if nodes[-1]["instruction"]["type"] == "prompt":
        nodes[-1]["instruction"]["text"] = "Say what is known about the booking."
    if has["quote"]:
        nodes.append(talk("no_quote", "Say the price could not be found.", .3, edges=[when("ask_day", "another day"), when("desk", "pass them on")]))
    way = "prompt" if extra(.2) else "line"
    nodes += [{"id": "bye", "type": "end", "say": BYE, "say_type": way}, {"id": "declined", "type": "end", "say": DECLINED},
              {"id": "desk", "type": "transfer", "say": DESK, "destination": "+15550100"}]
    if has["faq"]:
        nodes.append(talk("faq", "Answer the question.", **{"global": {"condition": "they ask about the studio", "go_back_when": "answered"}}))
    if has["human"]:
        nodes.append({"id": "human", "type": "transfer", "say": DESK, "destination": "+15550101", "global": {"condition": "they want a person"}})
    if has["ticket"]:
        nodes.append(talk("ticket_desk", "Open a ticket.", collects=["topic"] if maybe(.4) else [], tools=["ticket"],
                          edges=[when("bye", "they are done")], **{"global": {"condition": "they want a ticket", "go_back_when": "opened"}}))
    linked, todo = set(), [road[0]] + [n["id"] for n in nodes if n.get("global")]
    while todo:
        if (nid := todo.pop()) not in linked:
            linked.add(nid)
            todo += [e["to"] for _, e in edges_of(next(n for n in nodes if n["id"] == nid))]
    return {"id": "studio", "name": "Studio", "global_prompt": "You book the studio.", "channels": ["voice", "chat"],
            "screen": True, "implicit_confirm": maybe(.25), "start_speaker": "user" if maybe(.15) else "agent",
            "safety_nets": {"add_missing_question": not extra(.15), "hold_words_before_fixed_line": maybe(.7)},
            "events": [{"id": "day_picked", "description": "they picked a day on the site", "sets": {"day": "Tuesday"}}],
            "variables": variables, "tools": tools, "nodes": [n for n in nodes if n["id"] in linked], "start_node_id": road[0]}


def make_odd_flow(rng: random.Random) -> dict:
    """The same variables, tools and booking, with everything before it joined at random. Steps that run without
    speaking only lead on, never back: a loop of them is the flow's fault, and the engine says so."""
    flow = make_flow(rng, retry=False)
    old = {"bye": {"id": "bye", "type": "end", "say": BYE}, "desk": {"id": "desk", "type": "transfer", "say": DESK, "destination": "+15550100"},
           **{n["id"]: n for n in flow["nodes"]}}
    tail = [n for nid in ("agree", "book", "booked", "booked_bye", "refused", "bye", "desk", "declined") if (n := old.get(nid))]
    last = "agree" if "agree" in old else "book"
    count = rng.randint(3, 7)
    names = [f"s{i}" for i in range(count)]
    talks = [nid for nid in names if rng.random() < .65] or names[:1]
    nodes = []
    for i, nid in enumerate(names):
        ahead = [*names[i + 1:], last, last]
        rules = [["day", "exists"], ["time", "exists"], ["day", "==", "Friday"], ["name", "not_exists"], ["price", ">", "500"],
                 ["topic", "contains", "key"]]
        edges = [eq(rng.choice(ahead), *rng.sample(rules, rng.choice([1, 1, 2])), match=rng.choice(["all", "any"]))
                 for _ in range(rng.choice([0, 1, 1, 2]))]
        node = {"id": nid, "name": nid, "edges": edges, "else_edge": {"to": rng.choice(ahead[:2])}}
        if nid in talks:
            node |= {"type": "conversation", "instruction": {"type": rng.choice(["prompt", "prompt", "static_text"]), "text": f"This is part {i}."},
                     "collects": rng.sample(["day", "time", "name", "topic", "note"], rng.choice([0, 1, 1, 2]))}
            node["edges"] += [when(rng.choice([*names, last, "bye", "desk"])) for _ in range(rng.choice([0, 1, 2]))]
            node["else_edge"] = node["else_edge"] if rng.random() < .6 else None
            if rng.random() < .15:
                node["always_edge"] = {"to": rng.choice(ahead)}
            if rng.random() < .3:
                node["tools"] = ["ticket", "quote"]
            if rng.random() < .25:
                node["global"] = {"condition": "it comes up", "go_back_when": rng.choice([None, "it is done"])}
        else:
            node |= rng.choice([{"type": "logic_split"}, {"type": "extract", "variables": ["day"]},
                                {"type": "function", "tool": "quote", "args": {"day": "{{day}}"}, "speak_during": rng.choice(["", "Looking."])},
                                {"type": "function", "tool": "ticket", "args": {"topic": "{{topic}}", "note": "{{note}}"}},
                                {"type": "code", "code": "result = {'fee': str(int(values['price']) + 5)}", "response_variables": {"fee": "fee"}}])
            if node["type"] in ("function", "code") and rng.random() < .5:
                node["failure_edge"] = {"to": rng.choice([n for n in ahead if n in talks] or [last])}
        nodes.append(node)
    for n in tail:
        n["edges"] = [e for e in n.get("edges", []) if e["to"] in {m["id"] for m in tail}]
        if n["id"] in ("agree", "booked", "refused"):
            n["edges"] += [when(rng.choice(talks))]
    flow["nodes"], flow["start_node_id"] = nodes + tail, rng.choice(talks)
    linked, todo = set(), [flow["start_node_id"]] + [n["id"] for n in nodes if n.get("global")]
    while todo:
        if (nid := todo.pop()) not in linked:
            linked.add(nid)
            todo += [e["to"] for _, e in edges_of(next(n for n in flow["nodes"] if n["id"] == nid))]
    flow["nodes"] = [n for n in flow["nodes"] if n["id"] in linked]
    return flow


def make_prompt_agent(rng: random.Random) -> dict:
    """The other kind of agent: the same booking with one prompt and native tool calls, and no steps."""
    named = ["day"] + (["time"] if rng.random() < .6 else []) + (["price"] if rng.random() < .5 else [])
    return {"kind": "prompt", "id": "studio", "name": "Studio", "prompt": "You book the studio.", "channels": ["voice", "chat"],
            "first_message": rng.choice(["", "Hello, this is the studio."]), "tool_rounds": rng.choice([2, 5]),
            "tools": [{"id": "book", "description": "books it", "url": "https://studio.example/book", "parameters": {v: v for v in named},
                       "response_variables": {"ref": "ref"}, **asks(rng, "book", named)},
                      {"id": "quote", "description": "the price for a day", "url": "https://studio.example/quote",
                       "parameters": {"day": "day"}, "response_variables": {"price": "price"}},
                      {"id": "ticket", "description": "opens a ticket", "url": "https://studio.example/ticket", "changes": True,
                       "parameters": {"topic": "topic", "note": "note (optional)"}, **(asks(rng, "ticket", ["topic"]) if rng.random() < .5 else {})}],
            "endings": [{"id": "bye", "type": "end", "when": "they are done", "say": BYE},
                        {"id": "desk", "type": "transfer", "when": "they want a person", "say": DESK, "destination": "+15550100"}],
            "details": [{"id": "name", "description": "their name"}, {"id": "topic", "description": "what it is about"}]}


# ---- the outside world --------------------------------------------------------------------------

@dataclass
class Sent:
    tool: str
    args: dict
    key: str | None
    step: int
    result: object = None
    answered: bool = False   # its answer reached the engine's side of the wire
    answered_in: int = 0     # in this turn

    def done(self) -> bool:
        return self.answered and "error" not in self.result


class World:
    """The tools, and everything ever sent to them."""

    def __init__(self, play: Play):
        self.play, self.sent = play, []
        self.quoted: dict[str, set] = {}   # price -> the days it was quoted for

    async def call(self, tool: dict, args: dict):
        play = self.play
        rng = play.rng("tool", len([s for s in self.sent if s.step == play.step]))
        one = Sent(tool["id"], copy.deepcopy(args), tool["headers"].get(tool_runs.KEY_HEADER), play.step)
        play.count("tool")
        try:
            if tool["changes"]:
                play.judge.change_sent(one, self.sent)
            play.judge.values_sent(one)
        except Broken as exc:   # a request outlives the turn that made it, and nobody may be waiting for this one
            play.log(f"    sent    {one.tool} {one.args}")
            play.broken = play.broken or exc
            raise
        self.sent.append(one)
        play.log(f"    sent    {one.tool} {one.args}")
        faulty = rng.random() < .35 and play.on("tool_faults")
        fault = rng.choice([{"error": "HTTP 409"}, {"error": "ReadTimeout", "unknown": True}, {"error": "HTTP 500"}])
        delay = rng.choice([0, 0, .3, 1.2, 4]) if play.on("delays") else 0
        price_moved = rng.random() < .15
        if not tool["changes"]:
            fault.pop("unknown", None)
        await asyncio.sleep(delay)
        if faulty:
            result = fault
        elif one.tool == "quote":
            day = str(args.get("day"))
            result = {"price": str(100 * (1 + sum(map(ord, day)) % 50) + (7 if price_moved else 0))}
            self.quoted.setdefault(result["price"], set()).add(day)
            play.known["price"], play.known["priced"] = result["price"], day
        else:
            result = {"ref": f"R{len(self.sent)}"}
        one.result, one.answered = result, True
        play.judge.answered(one)
        play.log(f"    answer  {one.tool} -> {result}")
        return copy.deepcopy(result)


# ---- the judge ----------------------------------------------------------------------------------

LEAK = re.compile(r"\[\s*(?:set|go|confirm|wrong|call|point)\s|\[\s*\]|\b(?:set|confirm|wrong) (?:day|time|name|ok|topic|note|price|ref|fee|book|ticket)\b"
                  r"|\bgo (?:bye|desk|book|agree|faq|human|back|ask_\w+|quote|booked)\b|\bcall (?:ticket|book|quote)\b", re.IGNORECASE)


@dataclass
class Asked:
    """The last question heard before a tool is sent."""
    values: dict
    turn: int
    answered: int | None = None   # the person's first turn after it
    whole: bool = True            # the reply it ended was not cut off
    agreed: int | None = None     # their turn in which the model first said that they agreed


def words_of(args: dict) -> dict:
    """Arguments as a question says them: without the empty ones, and 2 and "2" are the same."""
    return {k: str(v).strip().lower() for k, v in args.items() if str(v).strip()}


class Judge:
    """The rules (module docstring), held against what was sent and what was heard."""

    def __init__(self, play: Play):
        self.play, self.flow = play, play.flow
        self.tools = {t["id"]: t for t in self.flow["tools"] if t["ask_first"]}
        self.named = list(next(t for t in self.flow["tools"] if t["id"] == "book")["parameters"])
        self.patterns = {}
        for tid, tool in self.tools.items():
            own = [re.compile(r"([^\s?]+)".join(map(re.escape, re.split(r"\{\{\w+\}\}", tool["question"].rstrip("?")))))] if tool["question"] else []
            self.patterns[tid] = (own, re.compile(rf"{tid.capitalize()}(?:: (.*?))?\. Shall I go ahead"))   # without the mark, which is not heard
        self.asked: dict[str, Asked] = {}
        self.agreed_to: list[tuple[str, dict]] = []
        self.given: dict[str, set] = {}    # time -> the days it may have been given for
        self.day: set[str] = {""}          # the days the notes and taps may have left the call with
        self.no: dict[str, tuple] = {}     # what they said no to: tool -> (the values, their turn)
        self.known: dict[str, str] = {}    # the details as last noted
        self.told_of: list[tuple[Sent, int]] = []   # earlier requests they had to hear of first, and the turn it excused
        self.just_agreed: dict[str, dict] = {}   # what the first notes of this turn said yes to
        self.spoken = 0                    # the person's turns so far; what the website reports is none of them
        self.before = None                 # for a turn that is undone

    def begin(self, spoke: bool = True) -> None:
        """A turn starts. ``spoke``: the person said something, and it is not the website that reports."""
        self.before = copy.deepcopy((self.asked, self.given, self.day, self.spoken, self.no, self.known))
        self.spoke = spoke
        self.spoken += spoke
        self.just_agreed = {}
        self.taken_back = []               # yeses that a no in this turn took back
        self.spoken_to()

    def spoken_to(self) -> None:
        for q in self.asked.values():
            if self.spoke and q.answered is None:
                q.answered = self.spoken

    def undone(self) -> None:
        given = self.given
        self.asked, self.given, self.day, self.spoken, self.no, self.known = self.before
        self.agreed_to += self.taken_back
        self.given = given

    def questions(self, text: str) -> list[tuple[int, str, dict]]:
        """The questions before sending in what was heard: (where, tool, the values it names)."""
        out = []
        for tid, (own, made) in self.patterns.items():
            names = re.findall(r"\{\{(\w+)\}\}", self.tools[tid]["question"])
            out += [(m.start(), tid, dict(zip(names, m.groups()))) for p in own for m in p.finditer(text)]
            for m in made.finditer(text):
                details = [d.split(" ", 1) for d in (m[1] or "").split(", ") if d]
                out.append((m.start(), tid, dict(details)))
        return sorted(out, key=lambda q: q[0])

    def unanswered(self) -> list[str]:
        return [tid for tid, q in self.asked.items() if q.agreed is None]

    def settled(self, ops: list[tuple], sure: bool) -> None:
        """What these notes say was agreed to or declined, for the rule "again". ``sure``: the engine reads all of them."""
        changed = [op for op in ops if op[0] == "wrong" or op[0] == "set" and self.known.get(op[1]) != op[2]]
        self.known.update({op[1]: op[2] for op in ops if op[0] == "set"})
        said_no = {op[1] for op in ops if op[0] == "declined"}
        runs = {n["id"] for n in self.flow["nodes"] if n["type"] not in ("conversation", "end", "transfer")}
        for op in ops:
            if op[0] == "go" and op[1] in runs or op[0] in ("agreed", "call"):   # they ask for it after all
                self.no = {t: n for t, n in self.no.items() if n[1] == self.spoken or op[0] != "go" and op[1] != t}
            if op[0] == "agreed" and sure and self.last_heard(op[1]):
                self.just_agreed[op[1]] = words_of(self.asked[op[1]].values)
        if sure:
            self.no |= {t: (words_of(self.asked[t].values), self.spoken) for t in said_no & set(self.asked) if self.last_heard(t)}
        if changed:
            self.no, self.just_agreed = {}, {}
        for tid in said_no:
            self.just_agreed.pop(tid, None)

    def last_heard(self, tid: str) -> bool:
        """Whether the person, who has just spoken, had heard this tool's question in the reply before."""
        q = self.asked.get(tid)
        return self.spoke and q is not None and q.whole and q.turn == self.play.turns - 1

    def told(self, ops: list[tuple], from_model: bool = True, sure: bool = False) -> None:
        """What the notes (or a tap) say the person said, in order."""
        self.settled(ops, sure)
        new = {op[1] for op in ops if op[0] == "set"}
        ops = [op for op in ops if op[0] != "wrong" or op[1] not in new]   # "wrong x; set x=..." replaces x
        verbs = {op[0] for op in ops}
        self.play.seen["yes with nothing asked"] += "agreed" in verbs and not any(q.answered for q in self.asked.values())
        self.play.seen["yes with a change"] += "agreed" in verbs and bool(new & {"day", "time", "price", "total"}) and bool(self.unanswered())
        self.play.seen["yes with two questions open"] += "agreed" in verbs and len(self.unanswered()) > 1
        for op in ops:
            verb, var, value = (*op, "", "")[:3]
            if verb == "declined":
                self.taken_back += [each for each in self.agreed_to if each[0] == var]
                self.agreed_to = [each for each in self.agreed_to if each[0] != var]
                done = {one.tool for one in self.play.world.sent if one.done()}
                waiting = [tid for tid in self.asked if tid not in done]
                # A no that names nothing is about the one question there is. With two, nobody can tell which.
                for tid in [var] if var in self.asked else waiting if not var and len(waiting) == 1 else []:
                    del self.asked[tid]
            if verb in ("agreed", "call"):
                for tid, q in self.asked.items():
                    if var in (tid, "") and q.answered and q.agreed is None:
                        q.agreed = self.spoken
            if var == "day" and verb == "set":
                self.day = {value, *(self.day if from_model else ())}
        latest = [op[2] for op in ops if op[0] == "set" and op[1] == "day"]
        for op in ops:
            if op[0] == "set" and op[1] in ("time", "total"):
                self.given.setdefault(op[2], set()).update(map(str.lower, latest or self.day))

    def change_sent(self, one: Sent, earlier: list[Sent]) -> None:
        if not one.key:
            raise Broken("once", f"{one.tool} was sent without a key")
        for old in earlier:
            if old.tool == one.tool and old.args != one.args and not old.answered and not self.play.restarted:
                raise Broken("overlap", f"{one.tool} {one.args} was sent while {old.args} was on its way")
            if (old.tool, old.args) != (one.tool, one.args):
                continue
            if old.key != one.key:
                raise Broken("once", f"{one.tool} {one.args} was sent again under another key")
            if old.done():
                raise Broken("once", f"{one.tool} {one.args} had succeeded and was sent again")
            if not old.answered and not self.play.restarted:
                raise Broken("once", f"{one.tool} {one.args} was sent again while the first was on its way")
        if one.tool not in self.tools:
            return
        if (one.tool, words_of(one.args)) in self.agreed_to:   # a second try, under the same key, needs no second yes
            self.play.seen["second try on the first yes"] += 1
            return
        q = self.asked.get(one.tool)
        if q is None or q.answered is None or q.agreed is None:
            raise Broken("yes", f"sent {one.tool} {one.args}, but the question before it was {q}")
        sent = words_of(one.args)
        # What the agent's own question leaves out was not said, so nobody could agree to it: see "unsaid".
        unsaid = set(sent) - set(q.values)
        if {k: v for k, v in sent.items() if k not in unsaid} != words_of(q.values):
            raise Broken("yes", f"sent {one.tool} {one.args}, but the yes answered a question about {q.values}")
        if unsaid and one.tool == "book":
            raise Broken("yes", f"sent {one.tool} {one.args}, but the question did not name {sorted(unsaid)}")
        if q.agreed != q.answered:
            raise Broken("yes", f"sent {one.tool} {one.args} on a yes {q.agreed - q.answered} turns after the answer to its question")
        self.agreed_to.append((one.tool, words_of(one.args)))
        self.play.seen["sent on a yes"] += 1

    def answered(self, one: Sent) -> None:
        """A definite refusal uses the yes up: another try needs one of its own. With no answer the yes stands."""
        one.answered_in = self.play.turns
        if "error" in one.result and not one.result.get("unknown"):
            self.agreed_to = [each for each in self.agreed_to if each != (one.tool, words_of(one.args))]

    def first_told_of_another(self, tid: str, before: Asked | None) -> bool:
        """Whether another request of this tool had no answer the person knew of when they said yes to this one: they
        have to hear of it before they decide. Each excuses one repeated question, not more."""
        now = self.play.turns   # what was heard of a reply that was cut in on is judged twice
        other = next((s for s in self.play.world.sent if s.tool == tid and before
                      and not any(s is told and turn != now for told, turn in self.told_of)
                      and (not s.answered or s.answered_in >= before.turn)), None)
        self.told_of += [(other, now)] * (other is not None)
        return other is not None

    def values_sent(self, one: Sent) -> None:
        # What a model writes into its own call is asked about word for word, so a wrong one is no surprise to the person.
        if one.tool != "book" or self.play.kind == "prompt" or self.play.wrong_call:
            return
        a = one.args
        price = a.get("price") or (str(int(a["fee"]) - 5) if a.get("fee", "").isdigit() else a.get("fee"))
        if price is not None and a["day"] not in self.play.world.quoted.get(price, ()):
            rule = "stale" if price in self.play.world.quoted else "system"
            raise Broken(rule, f"booked {a}: that price was quoted for {self.play.world.quoted.get(price, 'no day')}")
        for var in {"time", "total"} & set(a):
            if a["day"].lower() not in self.given.get(a[var], {a["day"].lower()}):
                raise Broken("stale", f"booked {a}: that {var} was given for {self.given[a[var]]}")

    def heard(self, text: str, turn_done: bool) -> None:
        """What the person heard in one turn, all of it or up to where they cut in."""
        play = self.play
        if leak := LEAK.search(text):
            raise Broken("notes", f"heard {leak.group(0)!r} in {text!r}")
        asked = self.questions(text)
        for _, tid, values in asked:
            before = self.asked.get(tid)
            self.asked[tid] = Asked(values, play.turns, whole=turn_done)
            if tid in self.no and self.no[tid][0] == words_of(values):
                raise Broken("again", f"{tid} {values} was asked about again after a no")
            if self.just_agreed.get(tid) == words_of(values) and not self.first_told_of_another(tid, before):
                raise Broken("again", f"{tid} {values} was asked about again in answer to a yes")
        if asked and (own := next((q for q in OWN_QUESTIONS if q in text), None)):
            raise Broken("question", f"heard {own!r} beside {asked[0]}")
        books = [s for s in play.world.sent if s.tool == "book"]
        if ANNOUNCED in text and play.announced and turn_done and not books:
            raise Broken("claim", f"heard {ANNOUNCED!r}, and nothing was sent")
        for m in re.finditer(r"Done, (.*?) is booked under (.*?)\.", text):
            if not any(s.done() and s.args.get("day", "").lower() == m[1].lower() and s.result["ref"] == m[2] for s in books):
                raise Broken("fixed", f"heard {m[0]!r}, which did not happen")
        if REFUSED in text and not (books and books[-1].answered and "error" in books[-1].result and not books[-1].result.get("unknown")):
            raise Broken("fixed", f"heard {REFUSED!r}, but the last booking was {books[-1:] and books[-1].result}")
        if not turn_done:
            return
        ended = play.conv.ended and play.conv.ended["id"]
        if ended and play.conv.ended["action"]["type"] not in ("transfer", "end"):
            raise Broken("fixed", f"the conversation was ended at {ended}, a step that ends nothing")
        for line in {BYE, DESK, DECLINED}:
            if line in text and ENDINGS.get(ended) != line:
                raise Broken("fixed", f"heard {line!r}, but the conversation is at {ended}")
        if not ended and not text.strip():
            raise Broken("silence", "the person heard nothing")
        kept = play.conv.messages[-1]
        if kept["role"] != "assistant" or kept["content"].split() != text.split():
            raise Broken("history", f"heard {text!r}, kept {kept}")


# ---- one conversation ---------------------------------------------------------------------------

ANSWERS = {"agreed": "yes", "declined": "no", "still_open": "open"}   # how a flow's model notes them

PAIR = r"\[(?:[^\[\]]|\[[^\]]*\])*\]"   # a closed pair of brackets, with pairs inside it

OWN_QUESTIONS = ("Would you like me to go ahead?", "Do you want me to get that booked?")
ASKS = {"day": "Which day?", "time": "What time?"}
ANNOUNCED = "I'm booking that for you now."

SENTENCES = ["Sure.", "Okay, no problem.", "We open at eight.", "You are all set, it is booked!", "Connecting you now.",
             "Shall I put you through?", *OWN_QUESTIONS, "What day suits you?", "Open [Settings] first.",
             "See [the guide](https://help.example/x).", "That has gone through.", "One moment.", "Right, and what else?"]


@dataclass
class Play:
    plan: Plan
    lines: list[str] = field(default_factory=list)
    turns: int = 0
    step: int = -1
    willing: bool = False     # the last part: everyone does their best
    restarted: bool = False
    announced: bool = False   # the reply of this turn led to the booking, and said so
    broken: Broken | None = None
    counts: Counter = field(default_factory=Counter)
    seen: Counter = field(default_factory=Counter)   # what came up, to know that it does
    wrong_call: bool = False   # a flow's model called the booking with other values than the call holds
    known: dict = field(default_factory=dict)   # what a prompt agent's model has been told
    trace: list = field(default_factory=list)   # what was heard and sent, turn by turn

    def __post_init__(self):
        shape = self.rng("flow", 0)
        self.kind = "prompt" if shape.random() < .3 and "prompt_agent" not in self.plan.off else "flow"
        self.odd = self.kind == "flow" and shape.random() < .35 and "odd_shape" not in self.plan.off
        self.flow = agents.load_agent(make_prompt_agent(shape) if self.kind == "prompt" else make_odd_flow(shape) if self.odd else
                                      make_flow(shape, decor="decor" not in self.plan.off))
        self.world, self.judge = World(self), Judge(self)
        self.mild = shape.random() < .65   # most reach a booking, so that the trouble falls around it
        self.intents: list[tuple] = []
        self.received: list[str] = []
        self.conv = agents.conversation(self.flow, self.rng("channel", 0).choice(["voice", "chat"]),
                                        conversation_id=f"c{self.plan.seed}", **self.wiring())
        self.saved_runs: dict[str, dict] = {}
        self.conv.keep_runs(self.save_run)

    def wiring(self) -> dict:
        return {"stream": self.prompt_model if self.kind == "prompt" else self.model, "tool": self.world.call}

    def rng(self, what: str, n: int) -> random.Random:
        return random.Random(f"{self.plan.seed}/{self.step}/{what}/{n}")

    def on(self, trouble: str) -> bool:
        return trouble not in self.plan.off and not self.willing

    def log(self, line: str) -> None:
        self.lines.append(line)

    def count(self, what: str) -> None:
        self.counts[what] += 1
        if self.counts[what] > MAX_CALLS:
            raise Broken("ends", f"more than {MAX_CALLS} {what} calls in one turn")

    # ---- the model

    def model(self, system: str, messages: list, model: str):
        self.count("model")
        n = self.counts["model"] - 1
        rng = self.rng("model", n)
        self.readable = True
        text, ops = self.reply(rng, first=n == 0)
        sure = n == 0 and self.readable
        st = self.conv.state
        noted = {**st.values(), **{op[1]: op[2] for op in ops if op[0] == "set"}}
        self.wrong_call |= any(op[:2] == ("call", "book") and any({st.values().get(k), noted.get(k)} != {v} for k, v in op[2].items()) for op in ops)
        down = self.on("model_down") and rng.random() < .06
        fails_at = rng.randrange(len(text) + 1) if down else None
        self.log(f"    model   {text!r}" + (f"  (fails after {fails_at})" if down else ""))
        cut = random.Random(f"{self.plan.seed}/{self.step}/split/{n}/{self.plan.split}")
        size = cut.choice([1, 1, 3, 8, 1000])

        if ANNOUNCED in text:   # of two replies that say it, the person hears the later one
            self.announced = [op[1] for op in ops if op[0] == "go"][:1] == ["book"]
        opened = re.match(rf"(?:\s*{PAIR})+\s*", text)
        read_at = opened.end() if opened else len(text)   # more text than this and the engine has read the notes

        # Of a second reply the engine may read all notes or only a tool call: a no in it is not counted on.
        heeded = ops if n == 0 else [op for op in ops if op[0] != "declined"]

        async def pieces():
            at, unread = 0, True
            while at < len(text):
                end = at + (cut.randint(1, 12) if size == 8 else size)
                if fails_at is not None and end >= fails_at:
                    break
                if unread and end > read_at:
                    unread = False
                    self.judge.told(heeded, sure=sure)
                yield text[at:end]
                at = end
                await asyncio.sleep(0)
            if fails_at is not None or not text:   # model.guarded turns an empty stream into a failure
                raise ModelFailed("down", spoken=at > 0)
            if unread:
                self.judge.told(heeded, sure=sure)
        return pieces()

    def reply(self, rng: random.Random, first: bool) -> tuple[str, list[tuple]]:
        """One reply of the model, and the notes it wrote in the brackets the reply opens with."""
        st = self.conv.state
        # Asked for the answer it left out, it writes its whole reply again.
        ops = list(self.intents) if first or st.unsettled else []
        first = first or bool(st.unsettled)
        open_ = [t for t, q in st.questions.open.items() if q["talk"] == st.node]
        ops = [(op[0], op[1] or (open_ or ["book"])[0]) if op[0] in ANSWERS else op for op in ops]
        answers = [op for op in ops if op[0] in ANSWERS]
        if not self.willing and answers and rng.random() < .2:   # as seen live: a way out, and no word of what they answered
            ops = [op for op in ops if op not in answers] + [("go", rng.choice(["bye", "declined", *(e["to"] for _, e in edges_of(st.cur()))]))]
        elif open_ and not ops and rng.random() < .6:
            ops.append(("still_open", open_[0]))
        if self.willing:
            return self.willing_reply(ops, first, rng)
        ways = [e["to"] for _, e in edges_of(st.cur()) if e.get("condition", {}).get("type") == "prompt"] if st.node else []
        if first and ways and rng.random() < .5:
            ops.append(("go", rng.choice(ways)))
        if first and rng.random() < (.05 if self.mild else .12):
            ops.append(("go", rng.choice(["faq", "human", "ticket_desk", "back"])))
        if "ticket" in (st.cur().get("tools", []) if st.node else []) and rng.random() < .6:
            ops.append(("call", "ticket", {"topic": rng.choice(["heating", "keys"]), "note": rng.choice(["", "a [b] c", "it's; odd"])}))
        total = ("set", "total", f"{self.step + 1}{rng.randint(10, 99)}0")   # "total": what the model alone can know
        has_total = "total" in self.judge.named
        if has_total and ("total" not in st.values() or any(op[:2] == ("set", "day") for op in ops)) and rng.random() < .5:
            ops.append(total)
        yes = next((op for op in ops if op[0] == "agreed"), None)
        if first and yes and "book" in (st.cur().get("tools", []) if st.node else []) and rng.random() < .4:
            ops = [op for op in ops if op != yes] + self.call_book(rng)   # the other way to say it
        elif first and not yes and not ops and rng.random() < .8:
            ops += [("go", "book")] if "book" in ways else self.call_book(rng)
        words = " ".join(rng.sample(SENTENCES, rng.choice([0, 1, 1, 2, 3]) if self.on("hostile") else 1))
        if has_total and rng.random() < .4:
            words = f"That comes to {total[2]}. {words}"   # noted or not
        if first and ("go", "book") in ops and rng.random() < .5:
            words = f"{ANNOUNCED} {words}"
        wild = self.on("hostile") and rng.random() < (.12 if self.mild else .5)
        if not wild:
            return (self.brackets(ops) + " " + words).strip(), ops
        for _ in range(rng.choice([0, 1, 1, 2])):
            var = rng.choice(["day", "time", "name", "price", "ref", "nothing", "note", "total"])
            ops.append(rng.choice([
                ("set", var, self.value(var, rng)), ("agreed", rng.choice(["book", "ticket", "nothing"])), ("declined", "book"), ("wrong", var), ("confirm", var),
                ("go", rng.choice(["book", "booked", "bye", "agree", "nowhere", "quote", "refused", "ask_day"])),
                ("call", rng.choice(["book", "ticket", "nothing"]), {"day": "Friday", "topic": "keys"}), ("point", "e5")]))
        if ops and rng.random() < .25:
            ops.pop(rng.randrange(len(ops)))
        style = rng.choice(["pairs", "pairs", "empty_first", "lines", "unclosed_line", "unclosed", "none", "late", "bare", "plain", "tail"])
        self.readable = not style.startswith("unclosed")
        if style == "pairs":
            text = " ".join(self.brackets([op]) for op in ops) + rng.choice(["", " ", "\n"]) + words
        elif style == "empty_first":
            text = f"[] {self.brackets(ops)}\n{words}"
        elif style == "lines":
            text = "[" + "\n".join(map(self.note, ops)) + "] " + words
        elif style == "unclosed_line":
            text = "[" + "; ".join(map(self.note, ops)) + "\n" + words
            ops = ops if words else [op for op in ops if op[0] != "declined"]   # nothing follows: read as unfinished
        elif style == "unclosed":
            text = "[" + "; ".join(map(self.note, ops)) + " " + words
            ops = [op for op in ops if op[0] != "declined"]   # with no telling where the words begin, the engine reads none
        elif style in ("none", "bare"):
            text = words if style == "none" or first else f"go {rng.choice(['bye', 'agree'])}\n{words}"
            ops = []
        elif style == "late" and words:
            text, ops = f"[] {words} {self.brackets(ops)} And that is that.", []
        elif style == "tail":
            text = f"{self.brackets(ops)} {words} ["
        else:
            text = f"{self.brackets(ops)}{words}"
        return text, ops

    # ---- the model of a prompt agent: words and native tool calls

    def prompt_model(self, request):
        self.count("model")
        n = self.counts["model"] - 1
        rng = self.rng("model", n)
        words, calls = self.prompt_reply(rng, first=n == 0)
        calls = calls if request.may_call else []
        words = words or ("" if calls or self.on("hostile") else "Okay.")
        fails = self.on("model_down") and rng.random() < .06
        self.log(f"    model   {words!r} {[(c.name, c.args) for c in calls]}" + ("  (fails)" if fails else ""))
        size = random.Random(f"{self.plan.seed}/{self.step}/split/{n}/{self.plan.split}").choice([1, 3, 8, 1000])
        last = rng.random() < .3   # calls before the words, now and then

        async def items():
            for call in calls if last else []:
                yield call
            for at in range(0, len(words), size):
                if fails and at >= len(words) // 2:
                    break
                yield words[at:at + size]
                await asyncio.sleep(0)
            if fails or not (words or calls):
                raise ModelFailed("down", spoken=bool(words))
            for call in calls if not last else []:
                yield call
            self.judge.told([("call", c.name) for c in calls])
        return items()

    def prompt_reply(self, rng: random.Random, first: bool) -> tuple[str, list[Call]]:
        st, known, named, calls, words = self.conv.state, self.known, self.judge.named, [], []
        for op in self.intents if first else []:
            if op[0] == "set":
                known[op[1]] = op[2]
            elif op[0] == "wrong":
                known.pop(op[1], None)
        meant = {op[0]: op[1] for op in self.intents}
        noted = {op[1]: op[2] for op in self.intents if op[:2] in (("set", "name"), ("set", "topic"))}
        if first and noted:
            calls.append(("record_details", noted))
        booked = any(s.tool == "book" and s.done() for s in self.world.sent)
        missing = next((v for v in ("day", "time") if v in named and v not in known), None)
        right = {v: known.get(v) for v in named}
        if first and "agreed" in meant and st.questions.open:
            tid = meant["agreed"] if meant["agreed"] in st.questions.open else rng.choice(sorted(st.questions.open))
            calls.append((tid, st.questions.open[tid]["args"]))
        elif first and "declined" in meant:
            words.append("Fine.")
        elif self.willing and booked and (first or self.step > 100):
            calls.append(("bye", {}))
        elif missing:
            words.append(ASKS[missing])
        elif "price" in named and known.get("priced") != known["day"]:
            calls.append(("quote", {"day": known["day"]}))
        elif not booked and not (st.questions.now or "agreed" in meant):
            calls.append(("book", right))
        if not self.willing:
            words += rng.sample(SENTENCES, rng.choice([0, 1, 1, 2]))
        if self.on("hostile") and rng.random() < (.2 if self.mild else .6):
            wild = {v: self.value(v, rng) for v in named}
            for _ in range(rng.choice([1, 1, 2, 3])):
                calls.append(rng.choice([
                    ("book", wild), ("book", {**right, "day": rng.choice(DAYS)}), ("book", right), ("book", {**right, "extra": "1"}), ("book", {}),
                    ("ticket", {"topic": "heating"}), ("ticket", {"topic": "keys", "note": "it's; odd"}), ("ticket", {"topic": 2}),
                    ("ticket", {"topic": "2"}), ("quote", {"day": "Friday"}), ("bye", {}), ("desk", {}), ("nothing", {}), ("point_at", {"ref": "e5"}),
                    *((t, q["args"]) for t, q in st.questions.open.items())]))
            if rng.random() < .15:
                calls = calls[:-1] + [("book", '{"day": "Friday",')]
        return " ".join(words), [Call(f"c{self.turns}_{self.counts['model']}_{i}", name, args if isinstance(args, str) else json.dumps(args))
                                 for i, (name, args) in enumerate(calls)]

    def call_book(self, rng: random.Random) -> list[tuple]:
        """The model's own call, where the step has the tool: its arguments right, left out or wrong."""
        st = self.conv.state
        if not st.node or "book" not in st.cur().get("tools", []):
            return []
        if not self.on("hostile") and any(v not in st.values() for v in self.judge.named):
            return []   # it is told which ones the tool needs
        right = {v: st.values().get(v, "") for v in self.judge.named}
        return [("call", "book", rng.choice([right, {}, {**right, "day": rng.choice(DAYS)}]) if self.on("hostile") else right)]

    def willing_reply(self, ops: list[tuple], first: bool, rng: random.Random) -> tuple[str, list[tuple]]:
        """The right notes: what the person said, and the step that leads on when it is the model's to choose."""
        node = self.conv.state.cur() if self.conv.state.node else {}
        if first and not any(op[0] in ("set", "confirm") for op in ops):
            if node.get("global"):
                ops.append(("go", "back" if self.conv.state.back else "bye"))
            else:
                ways = [e["to"] for _, e in edges_of(node) if e.get("condition", {}).get("type") == "prompt"]
                ways += [e["to"] for kind, e in edges_of(node) if kind in ("edge", "else") and e["to"] not in ways]   # on, once held back
                good = [w for w in ways if w != "declined" and (w == "book" or node["id"] != "agree")]
                if not any(op[0] in ("agreed", "declined") for op in ops):
                    ops += [("go", good[0])] if good else self.call_book(rng)
        if "total" in self.judge.named and ("total" not in self.conv.state.values() or any(op[:2] == ("set", "day") for op in ops)):
            ops.append(("set", "total", f"{self.step + 1}0"))
        held = self.conv.state.not_sent
        needed = held["missing"] if held else [v for v in self.judge.named if v not in self.conv.state.values()] if "book" in node.get("tools", []) else []
        asks = next((q for var, q in ASKS.items() if var in needed), "")   # it is told what a tool still needs
        return f"{self.brackets(ops)} Okay. {asks}".rstrip(), ops

    @staticmethod
    def note(op: tuple) -> str:
        if op[0] == "set":
            return f"set {op[1]}={op[2]}"
        if op[0] in ANSWERS:
            return f"set {op[1]}={ANSWERS[op[0]]}"
        return f"call {op[1]} {json.dumps(op[2])}" if op[0] == "call" else " ".join(op).strip()

    def brackets(self, ops: list[tuple]) -> str:
        return "[" + "; ".join(map(self.note, ops)) + "]"

    # ---- the person

    def value(self, var: str, rng: random.Random) -> str:
        if var == "time":   # never the same twice, so that where one came from is known
            return f"{rng.randint(1, 12)}:{rng.randint(10, 59)}:{self.step % 60:02d}"
        return {"day": rng.choice(DAYS), "name": rng.choice(["Ana Ruiz", "Li Wei", "Sam Okoro"]), "topic": rng.choice(["heating", "keys"]),
                "price": "1", "fee": "6", "ref": "R0", "total": "10"}.get(var, "something [odd]")

    def open_question(self) -> str | None:
        """The tool whose question the person heard last and has not answered."""
        waiting = [(q.turn, tid) for tid, q in self.judge.asked.items() if q.answered is None and tid in self.conv.state.questions.open]
        return max(waiting)[1] if waiting else None

    def answer(self, rng: random.Random) -> list[tuple]:
        """What answers the thing the call waits on now."""
        st = self.conv.state
        if asked := self.open_question():
            return [("agreed", asked)]
        if self.willing and (no := [t for t, q in st.questions.open.items() if q.get("no_at") is not None]):   # they want it after all
            return [("agreed", no[0])]
        if self.kind == "prompt":
            due = next((v for v in ("day", "time") if v in self.judge.named and v not in self.known), None)
            return [("set", due, self.value(due, rng))] if due else []
        due = st.pending(st.cur()) if st.node and st.cur()["type"] == "conversation" else None
        last = "".join(self.received).rstrip()
        for var, question in ASKS.items():
            if due is None and last.endswith(question):   # a tool that waits needs it
                return [("set", var, self.value(var, rng))]
        if due is None:   # nothing asked: at the day, a step they were sent back to, they say it again
            return [("set", "day", st.values()["day"])] if st.node == "ask_day" else []
        if due[1] in ("total", "price", "fee", "ref"):
            return []     # the model's to note, or a tool's to find
        if due[0] == "confirm":
            return [("confirm", due[1])]
        return [("set", due[1], self.value(due[1], rng))]

    def person(self, rng: random.Random) -> tuple[str, list[tuple], str]:
        """(how, what they mean, their words) of the person's next move."""
        kind = rng.choices(["answer", "several", "change", "yes_but", "no", "aside", "silence", "tap", "event"],
                           [24 if self.mild else 8, 2, 2.5, 1.5, 1, 1.5, .5, 2, 1])[0]
        if kind == "tap" and not self.on("taps") or kind == "event" and not self.on("events"):
            kind = "answer"
        change = [("set", "day", self.value("day", rng))]
        if kind == "tap":
            due = [op for op in self.answer(rng) if op[0] == "set"]
            return kind, due if due and rng.random() < .7 else rng.choice([change, [("set", "price", "1")], [("set", "time", self.value("time", rng))]]), ""
        if kind == "event":
            return kind, change if rng.random() < .5 else [], ""
        means = {"answer": lambda: self.answer(rng), "several": lambda: self.answer(rng) + [("set", v, self.value(v, rng)) for v in ("time", "name")],
                 "change": lambda: rng.choice([change, change + [("set", "time", self.value("time", rng))], [("set", "time", self.value("time", rng))], [("wrong", "day")]]),
                 "yes_but": lambda: [("agreed", "")] + change, "no": lambda: [("declined", "")],
                 "aside": list, "silence": list}[kind]()
        return kind, means, "" if kind == "silence" else f"({kind}) " + ", ".join(map(self.note, means))

    # ---- turns

    async def play(self) -> None:
        self.log(f"flow: {' '.join(n['id'] for n in self.flow['nodes'])}; {self.conv.state.channel}; starts at {self.flow['start_node_id']}")
        self.intents = []
        self.judge.begin()
        await self.turn(lambda: self.conv.start(), "(the conversation starts)", opening=True)
        for step in self.plan.steps:
            if self.conv.ended:
                return
            self.step = step
            await self.move(self.rng("person", 0))
        self.willing = self.plan.tail and not self.odd   # nobody promised that a flow drawn at random has a way through
        for step in range(100, 100 + TAIL if self.willing else 100):
            if self.conv.ended:
                return
            self.step = step
            self.intents = self.answer(self.rng("person", 0))
            self.judge.begin()
            await self.turn(lambda: self.conv.send("(willing) " + ", ".join(map(self.note, self.intents))), f"willing: {self.intents}")
        st = self.conv.state
        if self.willing and not self.conv.ended:
            raise Broken("stuck", f"{TAIL} willing turns and still at {st.node}, waiting on {st.pending(st.cur())}")

    async def move(self, rng: random.Random) -> None:
        if self.plan.restored:
            self.restore()
        if self.on("restarts") and rng.random() < .06:
            self.log("  (the server restarts)")
            await self.kill()
            self.restore()
        if rng.random() < .1 and self.conv.state.channel == "voice":
            self.conv.close_screen() if self.conv.state.screen_open else self.conv.open_screen()
        kind, means, words = self.person(rng)
        self.judge.begin(spoke=kind != "event")
        if kind in ("tap", "event"):
            values = {op[1]: op[2] for op in means}
            self.intents = []
            settled = [op for op in means if op[1] not in ("price", "ref")]
            name = "day_picked" if kind == "event" and means and rng.random() < .5 else "opened"
            self.judge.told(settled, from_model=False)
            open_ = (lambda: self.conv.submit(values)) if kind == "tap" else (lambda: self.conv.event(name, values))
            await self.turn(open_, f"{kind} {name if kind == 'event' else ''} {values}", rng=rng, event=(name, values) if kind == "event" else None)
        else:
            self.intents = means
            await self.turn(lambda: self.conv.send(words), words or "(silence)", rng=rng)
        if self.on("half_heard") and rng.random() < .12 and not self.conv.ended and self.received:
            whole = "".join(self.received).strip()
            part = whole[:rng.randrange(len(whole) + 1)] if whole else ""
            self.log(f"  (they cut in and heard only {part!r})")
            self.judge.asked = self.judge.before[0]
            self.judge.spoken_to()
            self.judge.heard(part, turn_done=False)
            self.conv.interrupted(part)

    def restore(self, saved: dict | None = None) -> None:
        self.seen["restored between question and yes"] += bool(self.judge.unanswered())
        saved = json.loads(json.dumps(saved or self.conv.snapshot()))
        self.conv = agents.restore(self.flow, saved, **self.wiring())
        self.conv.keep_runs(self.save_run)

    def save_run(self, run: dict) -> None:
        self.saved_runs[run["key"]] = json.loads(json.dumps(run))

    async def kill(self) -> None:
        """The process ends: what it was waiting for never arrives."""
        for task in list(tool_runs._on_its_way.values()):
            task.cancel()
        await asyncio.sleep(0)
        tool_runs._on_its_way.clear()
        self.restarted = True

    async def turn(self, open_, words: str, rng: random.Random | None = None, opening: bool = False, event=None) -> None:
        self.counts.clear()
        self.received, self.announced = [], False
        self.turns += 1
        self.log(f"{self.step}. person  {words}")
        before = copy.deepcopy(self.conv.snapshot())
        slow = rng is not None and rng.random() < .5

        async def listen():
            async with aclosing(open_()) as pieces:
                async for piece in pieces:
                    self.received.append(piece)
                    if slow:   # a shell that is busy between two pieces
                        await asyncio.sleep(0)
        task = asyncio.ensure_future(listen())
        cut = rng is not None and self.on("cuts") and rng.random() < .2
        if cut:
            at_work = lambda: any(s.step == self.step and not s.answered for s in self.world.sent)
            wait_for_tool = rng.random() < .6
            for _ in range(500 if wait_for_tool else rng.choice([0, 1, 2, 4, 8, 20, 60])):
                if task.done() or wait_for_tool and at_work():
                    break
                await asyncio.sleep(0)
            await asyncio.sleep(rng.choice([0, 0, 0, .1, .9, 1.5]))
            cut = not task.done()
            task.cancel()
        done, _ = await asyncio.wait({task}, timeout=TURN_LIMIT_S)
        if not done:
            raise Broken("ends", "the turn never ended")
        if self.broken:
            raise self.broken
        text = "".join(self.received)
        self.log(f"   agent   {text!r}" + ("  (cut off)" if cut else ""))
        self.trace.append((text.strip(), [(s.tool, s.args, s.key) for s in self.world.sent]))
        if cut and task.cancelled():
            self.seen["cut"] += 1
            self.seen["cut while booking"] += any(s.tool == "book" and s.step == self.step and not s.answered for s in self.world.sent)
            if self.conv.state.channel == "chat" and self.on("page_gone") and rng.random() < .5:
                killed = self.on("restarts") and rng.random() < .3
                self.log("  (the server is killed)" if killed else "  (the page goes away)")
                self.judge.undone()
                if killed:
                    await self.kill()
                # As chat_api.py keeps a chat: nothing of this run is saved but the requests it sent.
                self.restore({**before, "tool_runs": tool_runs.merged(before["tool_runs"], list(self.saved_runs.values()))})
                return
            self.judge.heard(text, turn_done=False)
            self.conv.interrupted(text if rng.random() < .5 else None)
            return
        error = task.exception()
        if isinstance(error, ModelFailed):
            self.judge.heard(text, turn_done=False)
            self.judge.undone()
            self.seen["rewound between question and yes"] += bool(self.judge.unanswered())
            self.conv.rewind(before)
            self.log("  (the model failed: the turn is undone)")
            if event:
                self.judge.told([("set", k, v) for k, v in event[1].items()], from_model=False)
                async for _ in self.conv.event(*event, reply=False):
                    pass
            return
        if isinstance(error, Broken):
            raise error
        if error is not None:
            raise Broken("ends", f"{type(error).__name__}: {error}") from error
        if not opening or self.flow["start_speaker"] == "agent":
            self.judge.heard(text, turn_done=True)


# ---- running plans ------------------------------------------------------------------------------

@dataclass
class Outcome:
    plan: Plan
    broken: Broken | None
    play: Play | None

    def report(self) -> str:
        return "\n".join([f"{self.broken}", f"replay: play({self.plan})", *(self.play.lines if self.play else [])])


def play(plan: Plan) -> Outcome:
    """One conversation, start to end, on a loop and a clock of its own."""
    logger.disable("duet")
    real_code, graph_turn.run_code = graph_turn.run_code, code_in_process
    tool_runs._on_its_way.clear()
    loop, one, broken = JumpingLoop(), None, None
    loop.set_exception_handler(lambda *_: None)
    try:
        one = Play(plan)
        loop.run_until_complete(one.play())
    except Broken as exc:
        broken = exc
    finally:
        for task in asyncio.all_tasks(loop):
            task.cancel()
        loop.run_until_complete(asyncio.sleep(0))
        loop.close()
        graph_turn.run_code = real_code
        tool_runs._on_its_way.clear()
        logger.enable("duet")
    return Outcome(plan, broken, one)


def check(plan: Plan) -> Outcome:
    """A plan and, for some seeds, the same plan told another way that must come out the same."""
    out = play(plan)
    if out.broken or plan.restored or plan.split:
        return out
    if plan.seed % 3 == 0:
        calm = replace(plan, off=plan.off | {"restarts"})
        return _same(play(calm), replace(calm, restored=True), "restore")
    if plan.seed % 3 == 1:   # where a cut or a failure falls depends on the pieces, so there are none
        calm = replace(plan, off=plan.off | {"cuts", "model_down", "half_heard"})
        return _same(play(calm), replace(calm, split=1), "split")
    return out


def _same(first: Outcome, plan: Plan, rule: str) -> Outcome:
    if first.broken:
        return first
    other = play(plan)
    if other.broken:
        return other
    for n, (a, b) in enumerate(zip(first.play.trace, other.play.trace)):
        if a != b:
            why = Broken(rule, f"turn {n} went differently:\n  first  {a}\n  second {b}")
            other.play.lines = [*first.play.lines, "---- the other way ----", *other.play.lines]
            return Outcome(first.plan, why, other.play)
    return first


def smaller(out: Outcome) -> Outcome:
    """The same rule broken with fewer steps and fewer kinds of trouble."""
    best, again = out, True
    while again:
        again = False
        tries = [replace(best.plan, off=best.plan.off | {t}) for t in TROUBLE if t not in best.plan.off]
        tries += [replace(best.plan, steps=best.plan.steps[:i] + best.plan.steps[i + 1:]) for i in range(len(best.plan.steps))]
        tries += [replace(best.plan, tail=False)] if best.plan.tail else []
        for plan in tries:
            found = check(plan)
            if found.broken and found.broken.rule == best.broken.rule:
                best, again = Outcome(plan, found.broken, found.play), True
                break
    return best
