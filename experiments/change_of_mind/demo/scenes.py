"""Turns one saved conversation into the steps the debugger shows. Reads the recorded trace and nothing else:
no step is written by hand, so a picture that looks wrong is a run that went wrong.

A value is *stale* when a detail it was given for (``depends_on``) has changed since it was given. That is worked
out here from the trace, not taken from the engine, so runs without ``depends_on`` are judged by the same rule."""

from __future__ import annotations

import re

from ..flows import flow
from ..worlds import ALL_COMMITS

LABELS = {
    "name": "Name", "customer_type": "Customer", "phone": "Phone", "tag": "Bike tag", "location": "Shop", "day": "Day", "time": "Time",
    "check_status": "Calendar said", "open_times": "Open times", "ok_book": "Go-ahead", "book_status": "Booking system said",
    "booking_id": "Reference", "rental_id": "Rental", "date": "New return date", "rental_status": "Rental search said", "item": "Item",
    "due": "Due back", "quote_status": "Price check said", "price": "Price", "latest_date": "Free until", "ok_extend": "Go-ahead",
    "extend_status": "Rental system said", "invoice_id": "Invoice"}
# The same values inside a sentence.
SPOKEN = {"check_status": "the calendar's answer", "open_times": "the open times", "ok_book": "the yes", "ok_extend": "the yes",
          "quote_status": "the price check", "rental_status": "the rental search", "book_status": "the booking system's answer",
          "extend_status": "the rental system's answer", "customer_type": "new or returning"}
STAGES = {
    "appointment": [("Details", {"greet", "visit", "ask_phone", "ask_tag", "when"}), ("Calendar", {"check", "not_open"}),
                    ("Go-ahead", {"go_ahead"}), ("Book", {"new_or_move", "book", "move", "find", "not_confirmed"}),
                    ("Done", {"booked", "goodbye"})],
    "rental": [("Details", {"greet", "ask_rental", "find_rental", "unknown_rental", "ask_date"}), ("Price", {"quote", "conflict", "bad_date"}),
               ("Go-ahead", {"go_ahead", "price_moved"}), ("Extend", {"new_or_change", "extend", "change", "find", "not_confirmed"}),
               ("Done", {"extended", "goodbye"})]}
SHOP = {"appointment": "The shop's own booking list", "rental": "The rental desk's own list"}
RECORD_LABELS = {**LABELS, "id": "Reference", "kind": "Kind"}
STATUS_WORDS = {"open": "open", "time_not_open": "not open", "ok": "ok", "found": "found", "conflict": "taken"}


def _tool_text(call: dict) -> str:
    """What was asked of the system and what it answered, in words."""
    a, r = call["args"], call["result"]
    when = f"{a.get('day')} at {a.get('time')}, {a.get('location')}"
    asked = {"check_availability": f"Asked the calendar about {when}.", "book_appointment": f"Sent the booking: {when}.",
             "reschedule_appointment": f"Moved booking {a.get('booking_id')} to {when}.", "find_booking": f"Looked for a booking under {a.get('name')}.",
             "get_rental": f"Looked up rental {a.get('rental_id')}.", "quote_extension": f"Asked the price until {a.get('date')}.",
             "extend_rental": f"Sent the extension: {a.get('date')} for {a.get('price')} rupees.",
             "change_extension": f"Changed invoice {a.get('invoice_id')} to {a.get('date')} for {a.get('price')} rupees.",
             "find_extension": f"Looked for an extension on {a.get('rental_id')}."}[call["tool"]]
    if "error" in r:
        return f"{asked} No answer came back."
    status = r.get("status")
    answer = {"open": "It is open.", "time_not_open": f"Not open. Open that day: {r.get('open_times')}.", "ok": "It went through.",
              "found": f"Found {r.get('booking_id') or r.get('invoice_id') or r.get('item', '')}.", "not_found": "Nothing there.",
              "conflict": f"Taken. Free until {r.get('latest_date')}."}.get(status, f"It answered: {r.get('reason') or status}.")
    if call["tool"] == "quote_extension" and status == "ok":
        answer = f"{r['price']} rupees."
    return f"{asked} {answer}"


def _join(words: list[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


class Held:
    """The values the agent holds, and what each one was given for."""

    def __init__(self, workflow: str):
        variables = flow(workflow, depends=True)["variables"]
        self.order = [v["id"] for v in variables]
        self.needs = {v["id"]: v["depends_on"] for v in variables if v["depends_on"]}
        self.yes = {v["id"] for v in variables if v.get("options") == ["yes"]}
        self.now: dict[str, str] = {}
        self.given_for: dict[str, dict] = {}

    def update(self, values: dict, written: set[str]) -> dict:
        """Take the values after an event; ``written`` are the ones that event wrote. Says what changed."""
        before, self.now = self.now, dict(values)
        for v in values:
            if v in self.needs and (v in written or v not in before):
                # A yes in the same breath as a change answered the question asked before the change.
                source = before if v in self.yes and v in written else values
                self.given_for[v] = {d: source.get(d) or values.get(d) for d in self.needs[v]}
        return {"added": [v for v in self.order if v in values and v not in before],
                "changed": [v for v in self.order if v in values and v in before and values[v] != before[v]],
                "dropped": [v for v in self.order if v in before and v not in values], "before": before}

    def stale(self, v: str) -> str:
        """The old detail this value was given for, or ''."""
        for d, was in self.given_for.get(v, {}).items():
            if v in self.now and was is not None and self.now.get(d) != was:
                return str(was)
        return ""

    def rows(self, change: dict) -> list[dict]:
        out = []
        for v in self.order:
            row = {"label": LABELS[v], "value": STATUS_WORDS.get(str(self.now.get(v)), str(self.now.get(v, "")))}
            if v in change["dropped"]:
                was = next((str(w) for d, w in self.given_for.get(v, {}).items() if w is not None and self.now.get(d) != w), "")
                old = str(change["before"][v])
                out.append({**row, "value": STATUS_WORDS.get(old, old), "state": "dropped", "note": f"given for {was}, dropped" if was else "dropped"})
            elif v in self.now and self.stale(v):
                out.append({**row, "state": "stale", "note": f"still the answer for {self.stale(v)}"})
            elif v in change["changed"]:
                old = str(change["before"][v])
                out.append({**row, "state": "changed", "note": f"was {STATUS_WORDS.get(old, old)}"})
            elif v in self.now:
                out.append({**row, "state": "new" if v in change["added"] else "held", "note": "new" if v in change["added"] else ""})
        return out


def _notes_text(change: dict, held: Held, moved_back: bool, stage: str) -> str:
    def names(found: list[str]) -> str:
        return _join([SPOKEN.get(v, LABELS[v].lower()) for v in found])
    old = [v for v in held.order if held.stale(v)]
    fresh = [v for v in change["added"] if v not in old]
    out = []
    if change["changed"]:
        out.append(". ".join(f"{LABELS[v]} changed from {change['before'][v]} to {held.now[v]}" for v in change["changed"]) + ".")
    if fresh:
        out.append(f"Saved {names(fresh)}.")
    if change["dropped"]:
        out.append(f"Dropped {names(change['dropped'])}, given for the old details.")
    if old and change["changed"]:
        out.append(f"Kept {names(old)}, given for the old details.")
    if moved_back:
        out.append(f"Went back to “{stage}”.")
    return " ".join(out) or "Nothing to save. The details stay as they were."


def scene(row: dict) -> list[dict]:
    """The steps of one conversation. Each: who acts, one sentence, the details held, the outside record, the counts."""
    workflow, held = row["workflow"], Held(row["workflow"])
    responses = {t["id"]: set(t["response_variables"]) for t in flow(workflow)["tools"]}
    names = [name for name, _ in STAGES[workflow]]
    stage, counts, ledger = 0, {"lookups": 0, "actions": 0}, []
    nothing = {"added": [], "changed": [], "dropped": [], "before": {}}
    steps = [{"turn": 0, "who": "agent", "say": row["opening"], "text": "", "code": "", "stage": 0, "back_from": None,
              "held": [], "record": [], **counts}]

    def add(who: str, text: str, change: dict | None = None, at: int | None = None, **more) -> None:
        nonlocal stage
        came_from, stage = stage, stage if at is None else at
        steps.append({"turn": turn["turn"], "who": who, "text": text, "say": "", "code": "", "stage": stage,
                      "back_from": came_from if stage < came_from else None, "held": held.rows(change or nothing),
                      "record": [_record(e) for e in ledger], **counts, **more})

    def stage_of(node: str) -> int | None:
        return next((i for i, (_, nodes) in enumerate(STAGES[workflow]) if node in nodes), None)

    for turn in row["turns"]:
        calls = iter([c for c in row["calls"] if c["turn"] == turn["turn"]])
        said = {"say": turn["said"]}   # shown with the first thing the turn did
        for e in turn.get("trace", []):
            if e["type"] == "notes":
                written = set(re.findall(r"set (\w+)\s*=", e["notes"]))
                change = held.update(e["values"], written)
                at = stage_of(e["after"])
                at = stage if at is None else at
                add("customer", _notes_text(change, held, at < stage, names[at]), change, at, code=e["notes"], **said)
                said = {}
            elif e["type"] == "tool":
                call = next(calls)
                change = held.update(e["values"], responses.get(e["tool"], set()))
                counts["actions" if e["tool"] in ALL_COMMITS else "lookups"] += 1
                if call["changed_ledger"]:
                    ledger = turn["ledger"]
                text = _tool_text(call)
                if call["changed_ledger"] and "error" in call["result"]:
                    text += " The shop did record it, but the agent cannot know that yet."
                add("system", text, change, stage_of(e["node"]))
        at = stage_of((turn.get("state") or {}).get("node", ""))
        if said:
            add("customer", "The agent saved nothing from this.", **said)
        if turn["agent"]:
            add("agent", "", at=at, say=re.sub(r"\s+", " ", turn["agent"]))
    return steps


def _record(entry: dict) -> dict:
    kind = entry["kind"].capitalize()
    skip = {"kind", "id", "phone"}
    return {"title": f"{kind} {entry['id']}", "rows": [[RECORD_LABELS.get(k, k.capitalize()), str(v).title() if k in ("name", "location") else str(v)]
                                                       for k, v in entry.items() if k not in skip and v]}
