"""What the engine is doing during a call, sent to the browser that made it: the builder's Talk drawer shows it live.

Only a call that asks for it gets this (``/api/offer?watch=1``, which the builder does). A caller on the /call page or on
a website never does: it holds what the tools were sent and what they answered.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable

from duet.flows.graph import CallState
from duet.flows.voice.brain import FlowBrain

MAX_CHARS = 600         # of what a tool was sent or answered: it is read on a screen, not used
# What is kept of each event. One that is not here is not shown.
SHOWN = {"enter": ("path",), "notes": ("path",), "recorded": (), "tool": ("tool", "args", "result"),
         "not_sent": ("tool", "why"), "kb_lookup": ("query", "outcome"), "interrupted": (), "model_slow": (),
         "model_failed": (), "agent": (), "ended": ("id",)}


def watched(event: dict, state: CallState) -> dict | None:
    """The event as the builder is told it, with where the call stands. None when there is nothing to show."""
    kept = SHOWN.get(event["type"])
    if kept is None:
        return None
    asks = state.questions
    out = {"type": "engine", "event": event["type"], "node": event.get("node") or state.node, "values": state.values(),
           "waiting": asks.text(asks.now) if asks.now in asks.open else "", **{k: _short(event.get(k)) for k in kept}}
    if event["type"] == "agent":
        # Only of a reply the model wrote: a fixed line takes no time.
        out["first_text_ms"] = event["timing"].get("first_text_ms") if event["timing"].get("model_calls") else None
    return out


def _short(value):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return value if len(text) <= MAX_CHARS else text[:MAX_CHARS] + "..."


def watch(brain: FlowBrain, send: Callable[[dict], Awaitable[None]]) -> None:
    """From here on, ``send`` gets each event of this call too, after everything else that handles it."""
    deliver = brain.events.deliver

    async def both(event: dict) -> None:
        if deliver is not None:
            await deliver(event)
        if told := watched(event, brain.conv.state):
            await send(told)
    brain.events.deliver = both
