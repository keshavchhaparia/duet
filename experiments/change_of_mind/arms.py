"""The designs under test, behind one small interface: ``start``, ``send`` (text pieces), ``ended``.

D  ``DuetArm``     Duet's engine as it is: notes and words in one model reply, code applies the notes.
F  ``DuetArm(depends=True)``  the same graph with ``depends_on`` (the one engine change this experiment makes).
R  ``SplitArm``    the same engine, graph and tools, with the notes and the words as two model requests.
P  ``PromptArm``   one prompt with the same rules and tools; the model tracks everything itself."""

from __future__ import annotations

import json
import re
from typing import AsyncIterator, Callable

from duet.flows.conversation import FlowConversation
from duet.flows.flow_config import load_flow
from duet.flows.graph_turn import Turn

from .flows import FACTS, GREETING, RULES, flow
from .model import LocalModel
from .worlds import TOOL_TEXT, WORLDS, World

RECORDED = "Your notes for the caller's last turn are already recorded"   # the engine's second reply in a turn (graph.reply_rules)
MAX_TOOL_CALLS = 6   # per customer turn, prompt-only arm


def engine_stream(model: LocalModel):
    """The engine's ``Stream`` over the local model."""
    def stream(system: str, messages: list[dict], _model: str) -> AsyncIterator[str]:
        async def gen():
            kind = "second_reply" if RECORDED in system else "reply"
            async for m in model.chat([{"role": "system", "content": system}, *_plain(messages)], kind):
                if m.get("content"):
                    yield m["content"]
        return gen()
    return stream


def _plain(messages: list[dict]) -> list[dict]:
    return [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] in ("user", "assistant")]


class DuetArm:
    def __init__(self, workflow: str, world: World, stream, depends: bool = False):
        self.trace: list[dict] = []

        async def tool(t: dict, args: dict) -> dict:
            return world.call(t["id"], args)
        self.conv = FlowConversation(load_flow(flow(workflow, depends)), "chat", stream=stream, tool=tool, on_event=self.trace.append)

    async def start(self) -> AsyncIterator[str]:
        async for piece in self.conv.start():
            yield piece

    async def send(self, text: str) -> AsyncIterator[str]:
        async for piece in self.conv.send(text):
            yield piece

    @property
    def ended(self) -> bool:
        return self.conv.ended is not None

    def state(self) -> dict:
        st = self.conv.state
        return {"node": st.node, "values": {k: v.value for k, v in st.vars.items() if v.value}}


class SplitTurn(Turn):
    """One request for the notes, then one for the words, from the state those notes led to."""

    def _decide(self, ops, before):
        mode, calls = super()._decide(ops, before)
        return ("redo" if mode == "speak" and not calls else mode), calls


NOTES_ONLY = "\n\n# This request\nWrite ONLY the notes in square brackets for the customer's last turn. No words after the closing bracket."


def split_stream(model: LocalModel):
    second = engine_stream(model)

    def stream(system: str, messages: list[dict], name: str) -> AsyncIterator[str]:
        if RECORDED in system:
            return second(system, messages, name)

        async def notes():
            text = ""
            async for m in model.chat([{"role": "system", "content": system + NOTES_ONLY}, *_plain(messages)], "route", stop=["]"]):
                text += m.get("content") or ""
            start = text.find("[")
            yield (text[start:] + "]") if start >= 0 else "[]"
        return notes()
    return stream


class SplitArm(DuetArm):
    def __init__(self, workflow: str, world: World, stream, depends: bool = False):
        super().__init__(workflow, world, stream, depends)
        self.conv.turn = SplitTurn(self.conv.run, stream, self.conv.turn.tool)


HOW = {
    "native": """# How to work
- Use the tools whenever you need the system to check or do something. Call a tool only when you have the customer's own values for it; never make a value up. Otherwise just reply.
- Reply in one or two short plain sentences and ask one thing at a time. Never mention tools.""",
    "text": """# How to work
- To use a tool, reply with only the call, on one line, in this form: [call TOOL {{"argument": "value"}}]
  Then stop. The system answers in the next message, which starts with "Tool result:". Only then tell the customer, or call another tool.
  Never write a tool result yourself, and never say what the system says before it has answered.
- Call a tool only when you have the customer's own values for it; never make a value up. Otherwise just reply with words.
- Reply in one or two short plain sentences and ask one thing at a time. Never mention tools.

# Tools
{tools}

# How a call looks
{examples}
These show the calls only: never say anything from them to the customer.""",
}
TOOL_EXAMPLES = {   # three per workflow, like flows.NOTE_EXAMPLES, with values no case uses
    "appointment": """Once you know shop, day, time and new or returning -> [call check_availability {"location": "Koramangala", "day": "Thursday", "time": "5:00 pm", "customer_type": "new"}]
"Make it Saturday instead." -> [call check_availability {"location": "Koramangala", "day": "Saturday", "time": "5:00 pm", "customer_type": "new"}]
"Yes, book it." -> [call book_appointment {"name": "Ravi", "location": "Koramangala", "day": "Saturday", "time": "5:00 pm", "customer_type": "new", "phone": "98000 00000"}]""",
    "support": """"It's NR-9090." -> [call lookup_device {"serial": "NR-9090"}]
"Nothing lights up." -> [call get_fix {"serial": "NR-9090", "symptom": "no_power"}]
"Can I speak to a human?" -> [call request_transfer {"serial": "NR-9090", "reason": "asked for a person"}]""",
    "rental": """"R-909, until June 28 please." -> [call quote_extension {"rental_id": "R-909", "date": "June 28"}]
"Make it June 27." -> [call quote_extension {"rental_id": "R-909", "date": "June 27"}]
"Yes, do that." after the price -> [call extend_rental {"rental_id": "R-909", "date": "June 27", "price": "600"}]""",
}
CALL = re.compile(r"\[?\s*calls?\s+([a-z_]+)\s*(\{.*?\})\s*\]?", re.S)


def _before_call(words: str) -> int:
    """How much of a reply can be shown: up to a bracket, or a last word that may be the start of a bare "call"."""
    found = re.search(r"\[|\bcalls?\s+[a-z_]+\s*\{|\bc(a(l(ls?(\s+[a-z_]*\s*)?)?)?)?$", words)
    return found.start() if found else len(words)


def tool_schemas(workflow: str) -> list[dict]:
    return [{"type": "function", "function": {"name": t, "description": TOOL_TEXT[t], "parameters": {
        "type": "object", "properties": {p: {"type": "string", "description": d} for p, d in params.items()},
        "required": [p for p, d in params.items() if "only" not in d and "if known" not in d]}}} for t, params in WORLDS[workflow].TOOLS.items()]


class PromptArm:
    """``style``: how tools are called. "native": the model's own tool-call format; "text": a line in the reply."""

    def __init__(self, workflow: str, world: World, model: LocalModel, style: str = "text",
                 on_event: Callable[[dict], None] | None = None):
        self.workflow, self.world, self.model, self.style, self.ended = workflow, world, model, style, False
        self.trace: list[dict] = []
        tools = "\n".join(f"- {t} {json.dumps(p)}: {TOOL_TEXT[t]}" for t, p in WORLDS[workflow].TOOLS.items())
        how = HOW[style].format(tools=tools, examples=TOOL_EXAMPLES[workflow]) if style == "text" else HOW[style]
        self.messages = [{"role": "system", "content": f"{RULES[workflow]}\n\n# What you know\n{FACTS[workflow]}\n\n{how}"}]

    async def start(self) -> AsyncIterator[str]:
        self.messages.append({"role": "assistant", "content": GREETING[self.workflow]})
        yield GREETING[self.workflow]

    async def send(self, text: str) -> AsyncIterator[str]:
        self.messages.append({"role": "user", "content": text})
        for _ in range(MAX_TOOL_CALLS + 1):
            words, calls, shown, text_calls = "", [], 0, self.style == "text"
            async for m in self.model.chat(self.messages, "reply", tools=None if text_calls else tool_schemas(self.workflow),
                                           stop=["]"] if text_calls else None):
                calls += m.get("tool_calls") or []
                words += m.get("content") or ""
                # The customer never sees a call: words stream up to where one may be starting.
                upto = _before_call(words) if text_calls else len(words)
                if upto > shown:
                    yield words[shown:upto]
                    shown = upto
            if self.style == "text":
                found = CALL.search(words)
                if found:
                    calls = [{"function": {"name": found[1], "arguments": _json(found[2])}}]
            if not calls:
                yield words[shown:]
                self.messages.append({"role": "assistant", "content": words})
                return
            words += "]" if text_calls and words.count("[") > words.count("]") else ""   # the stop mark is not sent back
            self.messages.append({"role": "assistant", "content": words, **({"tool_calls": calls} if self.style == "native" else {})})
            for c in calls:
                name, args = c["function"]["name"], c["function"]["arguments"] or {}
                result = self.world.call(name, args if isinstance(args, dict) else {})
                self.trace.append({"type": "tool", "tool": name, "args": args, "result": result})
                self.messages.append({"role": "tool", "content": json.dumps(result)} if self.style == "native"
                                     else {"role": "user", "content": f"Tool result: {json.dumps(result)}"})
        self.trace.append({"type": "tool_limit"})
        yield "Sorry, I'm having trouble with the system. Could you say that again?"

    def state(self) -> dict:
        return {}


def _json(text: str) -> dict:
    try:
        out = json.loads(text)
        return out if isinstance(out, dict) else {}
    except json.JSONDecodeError:
        return {}
