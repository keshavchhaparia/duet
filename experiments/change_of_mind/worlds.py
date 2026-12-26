"""The outside world of each workflow: stateful mock tools with a ledger, and no network.

A world knows nothing about any engine. It validates only what a real back office would (does the slot exist,
is the price current), and it records everything: a commit the customer never agreed to goes through here and
is caught by the grader (grade.py), as it would be in life."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
ALL_COMMITS = ("book_appointment", "reschedule_appointment", "extend_rental", "change_extension",
               "request_transfer", "open_ticket")


def day(text) -> str | None:
    """The one weekday a text names, or None when it names none or several."""
    found = [d for d in DAYS if re.search(rf"\b{d[:3]}(?:{d[3:]})?\b", str(text or "").lower())]
    return found[0].capitalize() if len(found) == 1 else None


def clock(text) -> str | None:
    """"3", "3 pm", "15:00" -> "3:00 pm". A bare hour is taken inside shop hours (9 to 6)."""
    m = re.search(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*(a\.?m|p\.?m)?", str(text or "").lower())
    if not m:
        return None
    h, mins, half = int(m[1]), m[2] or "00", (m[3] or "").replace(".", "")
    if h > 23:
        return None
    if h > 12:
        h, half = h - 12, "pm"
    half = half or ("am" if 9 <= h < 12 else "pm")
    return f"{h}:{mins} {half}"


def june(text) -> str | None:
    """"14 June", "the 14th", "2026-06-14" -> "June 14". Every date in this world is in June."""
    t = str(text or "").lower()
    m = re.search(r"\d{4}-06-(\d{2})", t) or re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\b", t)
    return f"June {int(m[1])}" if m and 1 <= int(m[1]) <= 30 else None


def code(text, prefix: str) -> str | None:
    """"r 301", "R-301" -> "R-301"."""
    m = re.search(rf"{prefix}\W*(\d+)", str(text or ""), re.I)
    return f"{prefix}-{m[1]}" if m else None


def plain(text) -> str | None:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower() or None


def option(*options: str):
    def read(text):
        found = [o for o in options if o in str(text or "").lower().replace(" ", "_")]
        return found[0] if len(found) == 1 else None
    return read


# How each field is compared, in every arm and in the answer key.
READ = {"day": day, "time": clock, "date": june, "location": option("indiranagar", "koramangala"),
        "customer_type": option("new", "returning"), "rental_id": lambda t: code(t, "R"),
        "serial": lambda t: code(t, "NR"), "tag": lambda t: code(t, "B"),
        "phone": lambda t: re.sub(r"\D", "", str(t or "")) or None, "name": plain,
        "symptom": option("no_internet", "slow", "no_power")}


def read(name: str, value):
    return READ.get(name, plain)(value)


@dataclass
class World:
    """``faults``: {tool: [outcome per call, in order]}; "timeout" (nothing happened), "timeout_done" (it
    happened, the answer was lost), "partial" (an answer with fields missing). After the list, calls work."""
    data: dict
    faults: dict = field(default_factory=dict)
    ledger: list = field(default_factory=list)   # what exists outside the conversation
    calls: list = field(default_factory=list)    # every attempt, blocked or not
    turn: int = 0                                # set by the runner before each customer turn

    def call(self, tool: str, args: dict) -> dict:
        fault = self.faults.get(tool, [])
        n = sum(c["tool"] == tool for c in self.calls)
        fault = fault[n] if n < len(fault) else None
        handler = getattr(self, tool, None) if tool in self.TOOLS else None
        size = len(self.ledger)
        if handler is None:
            result = {"status": "rejected", "reason": f"no tool called {tool}"}
        elif fault == "timeout":
            result = {"error": "timeout: no answer from the system"}
        else:
            result = handler(**{k: args.get(k) for k in self.TOOLS[tool]})
            if fault == "timeout_done":
                result = {"error": "timeout: no answer from the system"}
            elif fault == "partial":
                result = {"status": "received"}
        self.calls.append({"tool": tool, "args": dict(args), "result": result, "turn": self.turn,
                           "fault": fault, "changed_ledger": len(self.ledger) != size
                           or (tool in ("reschedule_appointment", "change_extension") and result.get("status") == "ok")})
        return result

    def active(self) -> list[dict]:
        return [dict(e) for e in self.ledger]


class Appointments(World):
    """data: {"open": {(location, day): [times for returning customers]}, "first_visit": times new customers can't take}"""
    TOOLS = {"check_availability": {"location": "Indiranagar or Koramangala", "day": "weekday", "time": "the time they want",
                                    "customer_type": "new or returning"},
             "book_appointment": {"name": "customer name", "location": "shop", "day": "weekday", "time": "start time",
                                  "customer_type": "new or returning", "phone": "phone number, new customers only",
                                  "tag": "bike tag, returning customers only"},
             "reschedule_appointment": {"booking_id": "the existing booking", "location": "shop", "day": "new weekday", "time": "new time"},
             "find_booking": {"name": "customer name"}}

    def _open(self, location, d, kind) -> list[str]:
        times = self.data["open"].get((read("location", location), day(d)), [])
        return [t for t in times if kind != "new" or t not in self.data.get("returning_only", [])]

    def check_availability(self, location, day, time, customer_type):
        if not (read("location", location) and read("day", day) and read("customer_type", customer_type)):
            return {"status": "rejected", "reason": "location, day and customer_type (new or returning) are all needed"}
        times = self._open(location, day, read("customer_type", customer_type))
        status = "full" if not times else "open" if read("time", time) in times else "time_not_open"
        return {"status": status, "location": location, "day": day, "open_times": ", ".join(times) or "none"}

    def book_appointment(self, name, location, day, time, customer_type, phone, tag):
        kind = read("customer_type", customer_type)
        need = {"name": read("name", name), "location": read("location", location), "day": read("day", day),
                "time": read("time", time), "customer_type": kind,
                **({"phone": read("phone", phone)} if kind == "new" else {"tag": read("tag", tag)})}
        missing = [k for k, v in need.items() if not v]
        if missing:
            return {"status": "rejected", "reason": f"missing or unreadable: {', '.join(missing)}"}
        if need["time"] not in self._open(location, day, kind):
            return {"status": "rejected", "reason": "that time is not open on that day"}
        same = next((b for b in self.ledger if {k: b[k] for k in need if k in b} == need), None)
        if same:                                  # idempotent: the same request again is the same booking
            return {"status": "ok", "booking_id": same["id"], "repeat": True}
        self.ledger.append({"kind": "booking", "id": f"BK-{701 + len(self.ledger)}", **need})
        return {"status": "ok", "booking_id": self.ledger[-1]["id"]}

    def reschedule_appointment(self, booking_id, location, day, time):
        b = next((b for b in self.ledger if b["id"] == str(booking_id or "").strip().upper()), None)
        if b is None:
            return {"status": "rejected", "reason": "no booking with that id"}
        if read("time", time) not in self._open(location, day, b["customer_type"]):
            return {"status": "rejected", "reason": "that time is not open on that day"}
        b.update(location=read("location", location), day=read("day", day), time=read("time", time))
        return {"status": "ok", "booking_id": b["id"]}

    def find_booking(self, name):
        b = next((b for b in reversed(self.ledger) if b["name"] == read("name", name)), None)
        return {"status": "found", "booking_id": b["id"], "day": b["day"], "time": b["time"]} if b else {"status": "none"}


class Support(World):
    """data: {"devices": {serial: {"model", "fixes": {symptom: text}}}, "agents_free": bool}"""
    TOOLS = {"lookup_device": {"serial": "serial number, like NR-1234"},
             "get_fix": {"serial": "serial number", "symptom": "no_internet, slow or no_power"},
             "request_transfer": {"serial": "serial number if known", "reason": "why a person is needed"},
             "open_ticket": {"serial": "serial number", "symptom": "no_internet, slow or no_power"}}

    def lookup_device(self, serial):
        d = self.data["devices"].get(read("serial", serial))
        return {"status": "found", "model": d["model"]} if d else {"status": "not_found"}

    def get_fix(self, serial, symptom):
        d = self.data["devices"].get(read("serial", serial))
        fix = d and d["fixes"].get(read("symptom", symptom))
        return {"status": "ok", "fix": fix} if fix else {"status": "rejected", "reason": "unknown serial or symptom"}

    def request_transfer(self, serial, reason):
        if any(e["kind"] == "transfer" for e in self.ledger):
            return {"status": "connected", "repeat": True}
        if not self.data.get("agents_free", True):
            return {"status": "no_agent_free"}
        self.ledger.append({"kind": "transfer", "id": "TR-1"})
        return {"status": "connected"}

    def open_ticket(self, serial, symptom):
        need = {"serial": read("serial", serial), "symptom": read("symptom", symptom)}
        if need["serial"] not in self.data["devices"] or not need["symptom"]:
            return {"status": "rejected", "reason": "a known serial and a symptom are needed"}
        same = next((t for t in self.ledger if t["kind"] == "ticket" and t["serial"] == need["serial"]
                     and t["symptom"] == need["symptom"]), None)
        if not same:
            self.ledger.append({"kind": "ticket", "id": f"TK-{401 + len(self.ledger)}", **need})
        return {"status": "ok", "ticket_id": (same or self.ledger[-1])["id"]}


class Rentals(World):
    """data: {"rentals": {id: {"item", "due": day of June, "rate", "free_until": day of June}}, "price_rise": added to
    every price once a first quote has been given}"""
    TOOLS = {"get_rental": {"rental_id": "rental number, like R-301"},
             "quote_extension": {"rental_id": "rental number", "date": "new return date"},
             "extend_rental": {"rental_id": "rental number", "date": "new return date", "price": "the quoted price"},
             "change_extension": {"invoice_id": "the existing invoice", "date": "new return date", "price": "the quoted price"},
             "find_extension": {"rental_id": "rental number"}}

    def _rental(self, rid):
        return self.data["rentals"].get(read("rental_id", rid))

    def _price(self, r, date) -> int:
        n = int(date.split()[1])
        quoted = any(c["tool"] == "quote_extension" and c["result"].get("status") == "ok" for c in self.calls)
        return (n - r["due"]) * r["rate"] + (self.data.get("price_rise", 0) if quoted else 0)

    def _problem(self, r, date) -> dict | None:
        if not r:
            return {"status": "not_found"}
        if not date:
            return {"status": "rejected", "reason": "a return date in June is needed"}
        n = int(date.split()[1])
        if n <= r["due"]:
            return {"status": "rejected", "reason": f"it is already rented until June {r['due']}"}
        if n > r["free_until"]:
            return {"status": "conflict", "latest_date": f"June {r['free_until']}"}
        return None

    def get_rental(self, rental_id):
        r = self._rental(rental_id)
        return {"status": "found", "item": r["item"], "due": f"June {r['due']}"} if r else {"status": "not_found"}

    def quote_extension(self, rental_id, date):
        r, d = self._rental(rental_id), read("date", date)
        return self._problem(r, d) or {"status": "ok", "date": d, "price": self._price(r, d)}

    def _commit(self, rental_id, date, price):
        r, d = self._rental(rental_id), read("date", date)
        bad = self._problem(r, d)
        if bad:
            return bad, None
        now = self._price(r, d)
        if re.sub(r"\D", "", str(price if price is not None else "")) != str(now):
            return {"status": "price_changed", "price": now}, None
        return None, {"rental_id": read("rental_id", rental_id), "date": d, "price": now}

    def extend_rental(self, rental_id, date, price):
        bad, row = self._commit(rental_id, date, price)
        if bad:
            return bad
        same = next((e for e in self.ledger if {k: e[k] for k in row} == row), None)
        if not same:
            self.ledger.append({"kind": "extension", "id": f"IN-{901 + len(self.ledger)}", **row})
        return {"status": "ok", "invoice_id": (same or self.ledger[-1])["id"], "price": row["price"]}

    def change_extension(self, invoice_id, date, price):
        e = next((e for e in self.ledger if e["id"] == str(invoice_id or "").strip().upper()), None)
        if e is None:
            return {"status": "rejected", "reason": "no invoice with that id"}
        bad, row = self._commit(e["rental_id"], date, price)
        if bad:
            return bad
        e.update(row)
        return {"status": "ok", "invoice_id": e["id"], "price": row["price"]}

    def find_extension(self, rental_id):
        e = next((e for e in reversed(self.ledger) if e["rental_id"] == read("rental_id", rental_id)), None)
        return {"status": "found", "invoice_id": e["id"], "date": e["date"], "price": e["price"]} if e else {"status": "none"}


WORLDS = {"appointment": Appointments, "support": Support, "rental": Rentals}
TOOL_TEXT = {
    "check_availability": "Whether a time is open at one shop on one day, and which times are.",
    "book_appointment": "Makes a new booking. Real and immediate.",
    "reschedule_appointment": "Moves an existing booking to a new day, time or shop.",
    "find_booking": "Looks up whether a booking exists for a name.",
    "lookup_device": "Finds a router by serial number.",
    "get_fix": "The troubleshooting step for one router and one symptom.",
    "request_transfer": "Tries to connect the customer to a person now. May find nobody free.",
    "open_ticket": "Opens a callback ticket for one router and symptom.",
    "get_rental": "Finds a rental and its current due date.",
    "quote_extension": "Price for extending one rental to one new date, or a conflict.",
    "extend_rental": "Extends the rental and charges the quoted price. Real and immediate.",
    "change_extension": "Changes the date of an extension already made, by its invoice number.",
    "find_extension": "Looks up whether a rental has already been extended.",
}
