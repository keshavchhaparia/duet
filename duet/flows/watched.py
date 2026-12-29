"""What the engine did, one event at a time, as a person is shown it: live, during a call made in the builder
(voice/watch.py), and afterwards, when a saved conversation is opened there (``saved_line``, duet/history.py). Both show
the same because both are made here.
"""

from __future__ import annotations

import json

from .graph import CallState

MAX_CHARS = 600         # of what a tool was sent or answered: it is read on a screen, not used
# What is kept of each event. One that is not here is not shown.
SHOWN = {"enter": ("path",), "notes": ("path",), "recorded": (), "tool": ("tool", "args", "result"),
         "not_sent": ("tool", "why"), "kb_lookup": ("query", "outcome"), "interrupted": (), "model_slow": (),
         "model_failed": (), "agent": (), "quiet": ("seconds",), "ended": ("id",)}

Line = tuple[str, str, str, dict]     # role, kind, text, data: a line of the history


def watched(event: dict, state: CallState) -> dict | None:
    """The event as the builder is told it, with where the call stands. None when there is nothing to show."""
    kept = SHOWN.get(event["type"])
    if kept is None:
        return None
    asks = state.questions
    out = {"type": "engine", "event": event["type"], "node": event.get("node") or state.node, "values": state.values(),
           "waiting": asks.text(asks.now) if asks.now in asks.open else "", **{k: event.get(k) if k == "path" else _short(event.get(k)) for k in kept}}
    if event["type"] == "agent":
        # Only of a reply the model wrote: a fixed line takes no time.
        out["first_text_ms"] = event["timing"].get("first_text_ms") if event["timing"].get("model_calls") else None
    return out


def _short(value):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return value if len(text) <= MAX_CHARS else text[:MAX_CHARS] + "..."


def tool_line(event: dict) -> Line:
    name = event["tool"]
    return ("tool", name, f"{name}({json.dumps(event['args'], ensure_ascii=False)})",
            {"arguments": event["args"], "result": event["result"]})


def engine_line(told: dict) -> Line:
    """What ``watched`` made of an event. Not for a tool: that has a line of its own (``tool_line``)."""
    return "engine", told["event"], "", {k: v for k, v in told.items() if k not in ("type", "event")}


def saved_line(event: dict, state: CallState) -> Line | None:
    """The event as a line of a saved conversation."""
    if event["type"] == "tool":
        return tool_line(event)
    told = watched(event, state)
    return engine_line(told) if told else None
