"""What is on the person's screen, and what they may send back from it: one module for every surface.

The engine decides what shows (``CallState.components``: a step's components, its inputs one at a time) and
tells the shells with two events: "components" (new items to draw) and "components_done" (an item answered,
by a tap or in words, or closed because the conversation left its step or ended). A third, "rewound", says a turn
was undone because no model answered, and names the inputs the engine is waiting for again. Each shell (the chat API,
a voice call's page, the Talk drawer, the test harness) keeps a ``Screen`` fed with those events, so they
all agree on what is open, and checks every submission with ``check_values`` before the engine sees it.

An item is the dict ``CallRun.show_components`` emits: {id, type, node, seq, options, fields: [{id, label, type,
options}], title, text, url}. A ``Screen`` adds ``chosen`` (what answered it) or ``closed`` (it moved on).
"""

from __future__ import annotations

import datetime as dt
import math

from .text import norm

# Booleans as a form's chips send them, or a person might type them.
TRUE, FALSE = ("true", "yes"), ("false", "no")


class ComponentError(ValueError):
    """A submission that does not answer an open component, or a value it does not accept. The message is
    for the person: the page shows it and lets them try again."""


class AlreadyAnswered(ComponentError):
    """A tap on a component that was answered or closed (a double tap, a second tab, a step left behind)."""


def check_values(item: dict, values: dict, max_chars: int) -> dict:
    """``values`` as the component accepts them: a choice spelled as offered, a date as YYYY-MM-DD, a number
    as a number. Raises ComponentError, naming the field, for anything else."""
    fields = {f["id"]: f for f in item["fields"]}
    if not isinstance(values, dict) or not values:
        raise ComponentError("nothing was sent")
    extra = sorted(set(values) - set(fields))
    if extra:
        raise ComponentError(f"this does not ask for {', '.join(extra)}")
    missing = [f["label"] or f["id"] for fid, f in fields.items() if fid not in values]
    if missing:   # a form is sent whole: one missing field would leave its step half asked
        raise ComponentError(f"{', '.join(missing)} {'is' if len(missing) == 1 else 'are'} required")
    clean = {}
    for vid, raw in values.items():
        clean[vid] = _one(item, fields[vid], _scalar(raw), max_chars)
    return clean


def _scalar(value) -> str:
    """A choice picker sends a list (one item when mutually exclusive); everything else a scalar."""
    if isinstance(value, list):
        value = value[0] if value else ""
    return "" if value is None else str(value).strip()


def _one(item: dict, f: dict, value: str, max_chars: int) -> str:
    name = f["label"] or f["id"]
    if not value:
        raise ComponentError(f"{name} is required")
    if len(value) > max_chars:
        raise ComponentError(f"{name} is too long (at most {max_chars} characters)")
    offered = item["options"] if item["type"] == "buttons" else f["options"]
    if offered:
        match = next((o for o in offered if norm(o) == norm(value)), None)
        if match is None:
            raise ComponentError(f"pick one of the choices shown for {name}")
        return match
    if item["type"] == "date":
        try:
            return dt.date.fromisoformat(value[:10]).isoformat()
        except ValueError:
            raise ComponentError(f"{name} must be a date")
    if f["type"] == "number":
        try:
            number = float(value.replace(",", ""))
        except ValueError:
            raise ComponentError(f"{name} must be a number")
        if not math.isfinite(number):
            raise ComponentError(f"{name} must be a number")
        return value
    if f["type"] == "boolean":
        if value.lower() in TRUE:
            return "true"
        if value.lower() in FALSE:
            return "false"
        raise ComponentError(f"{name} must be yes or no")
    return value


class Screen:
    """The components a conversation has shown, in order, each open, answered (``chosen``) or ``closed``.
    ``items`` is a plain list, so a shell that saves conversations (chat_api) can keep it as it is."""

    def __init__(self, items: list[dict] | None = None, max_chars: int = 500):
        self.items = items if items is not None else []
        self.max_chars = max_chars

    def follow(self, event: dict) -> list[dict]:
        """Take one engine event; returns the items it changed (new ones, or ones now answered or closed)."""
        if event["type"] == "components":
            new = [dict(c) for c in event["items"]]
            self.items.extend(new)
            return new
        if event["type"] == "rewound":
            return self._rewind(event["open"])
        if event["type"] != "components_done":
            return []
        changed = []
        for done in event["items"]:
            item = self.find(done["node"], done["id"], done.get("seq", 0))
            if item is None or "chosen" in item or item.get("closed"):
                continue
            if done.get("closed"):
                item["closed"] = True
            else:
                item["chosen"] = done["values"]
            changed.append(item)
        return changed

    def _rewind(self, waiting: list[dict]) -> list[dict]:
        """A turn was undone. An input answered during it is open again. One first shown during it is drawn closed and
        forgotten: when the conversation gets there again it is shown as new."""
        changed, keys = [], {(w["node"], w["id"], w["seq"]) for w in waiting}
        for item in [c for c in self.items if c["fields"]]:
            waited_for = (item["node"], item["id"], item.get("seq", 0)) in keys
            is_open = "chosen" not in item and not item.get("closed")
            if waited_for == is_open:
                continue
            if waited_for:
                item.pop("chosen", None)
                item.pop("closed", None)
            else:
                item["closed"] = True
                self.items.remove(item)
            changed.append(item)
        return changed

    def find(self, node: str, cid: str, seq: int = 0) -> dict | None:
        """The item for that node's component, as shown on the ``seq``-th visit to its step."""
        return next((c for c in self.items if c["node"] == node and c["id"] == cid and c.get("seq", 0) == seq), None)

    def open(self) -> list[dict]:
        """What can still be used: shown, an input, neither answered nor closed."""
        return [c for c in self.items if c["fields"] and "chosen" not in c and not c.get("closed")]

    def answer(self, item: dict, values: dict) -> dict:
        """Check a submission for one item and mark it answered. Returns the values as accepted."""
        if not any(c is item for c in self.open()):
            raise AlreadyAnswered("that has already been answered, or the conversation has moved on")
        clean = check_values(item, values, self.max_chars)
        item["chosen"] = clean
        return clean

    def answer_fields(self, values: dict) -> tuple[dict, dict]:
        """A submission named by its fields (the test harness, the Talk drawer): the open item that asks for
        them, answered. Raises ComponentError when nothing open asks for all of them."""
        item = next((c for c in reversed(self.open()) if set(values) <= {f["id"] for f in c["fields"]}), None)
        if item is None:
            raise ComponentError(f"nothing on screen asks for {', '.join(sorted(values))}")
        return item, self.answer(item, values)
