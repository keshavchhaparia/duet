"""Demo endpoints for tools, so a flow agent can call a "business system" with no outside service.

Fake data, deterministic per input, clearly labelled as a demo. Point a flow tool's url at one of these
paths on this server (``<server>/api/demo/...``) and run calls with DUET_FLOW_TOOLS=live; the scenarios in
scenarios/ are written against this data (tests/test_simulation.py keeps them in step).
"""

from __future__ import annotations

import hashlib
from datetime import date, timedelta

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(prefix="/api/demo", tags=["demo tools"])

_STATUSES = ["processing", "shipped", "out for delivery", "delivered"]


def _pick(seed: str, n: int) -> int:
    return int(hashlib.sha256(seed.encode()).hexdigest(), 16) % n


class OrderQuery(BaseModel):
    order_number: str


@router.post("/order-status")
async def order_status(q: OrderQuery):
    digits = "".join(ch for ch in q.order_number if ch.isdigit())
    if len(digits) < 4:
        return {"found": False, "reason": "No order with that number. Order numbers have at least 4 digits."}
    status = _STATUSES[_pick(digits, len(_STATUSES))]
    eta = date.today() + timedelta(days=_pick(digits + "eta", 5) + 1)
    return {"found": True, "order_number": digits, "status": status, "carrier": "DemoPost",
            "expected_delivery": None if status == "delivered" else eta.isoformat()}


class SlotQuery(BaseModel):
    postcode: str = ""
    preferred_day: str = ""


@router.post("/technician-slots")
async def technician_slots(q: SlotQuery):
    start = date.today() + timedelta(days=1 + _pick(q.postcode or "x", 3))
    return {"slots": [{"date": (start + timedelta(days=i)).isoformat(), "window": w}
                      for i, w in enumerate(["8am-12pm", "12pm-4pm", "8am-12pm"])],
            "note": "Demo data. Booking is not possible in this demo."}


# ---- payment-terminal support (the Tillwave demo agent): a merchant's terminal, its payments, a case ----

_SOFTWARE = ["8.42.1", "8.44.0", "8.45.2"]
_CONNECTIONS = ["Wi-Fi", "Bluetooth base", "4G (GPRS)"]
_DECLINES = ["Declined by the card issuer: insufficient funds", "Declined: card expired",
             "Declined: incorrect PIN entered three times", "Not authorised: no connection to the acquirer"]


def _serial(raw: str) -> str:
    return "".join(ch for ch in raw if ch.isdigit())


class TerminalQuery(BaseModel):
    serial_number: str


@router.post("/terminal-status")
async def terminal_status(q: TerminalQuery):
    serial = _serial(q.serial_number)
    if len(serial) < 6:
        return {"found": False, "reason": "No terminal with that serial number. It has at least 6 digits, on the label under the terminal after S/N."}
    today = date.today()
    online = _pick(serial + "online", 4) != 0
    end_of_day = today - timedelta(days=_pick(serial + "eod", 3))
    return {
        "found": True, "demo_data": True, "serial_number": serial, "model": "Move/3500",
        "merchant": f"Demo merchant {serial[-4:]}", "software_version": _SOFTWARE[_pick(serial, len(_SOFTWARE))],
        "latest_software_version": _SOFTWARE[-1], "connection": _CONNECTIONS[_pick(serial + "c", len(_CONNECTIONS))],
        "online": online, "last_seen": (today if online else today - timedelta(days=1)).isoformat(),
        "battery_percent": 15 + _pick(serial + "b", 85),
        "last_end_of_day": {"date": end_of_day.isoformat(), "result": "agreed" if _pick(serial + "agree", 5) else "not agreed"},
        "warranty_until": (today + timedelta(days=_pick(serial + "w", 900) - 300)).isoformat(),
    }


class PaymentQuery(BaseModel):
    serial_number: str
    amount: float
    date: str = ""   # YYYY-MM-DD; empty: today


@router.post("/transaction-lookup")
async def transaction_lookup(q: PaymentQuery):
    serial = _serial(q.serial_number)
    if len(serial) < 6:
        return {"found": False, "reason": "A terminal serial number is needed to look up payments."}
    day = q.date or date.today().isoformat()
    cents = round(q.amount * 100)
    # Not seeded by the date: the same terminal and amount give the same story every day.
    seed = f"{serial}{cents}"
    base = {"amount": f"{q.amount:.2f}", "date": day, "card": f"Visa ending {1000 + _pick(seed + 'card', 9000)}"}
    kind = _pick(seed, 4)
    if kind == 0:   # the same payment approved twice: the "customer charged twice" case
        return {"found": True, "demo_data": True, "payments": [
            {**base, "time": "12:41", "result": "approved", "auth_code": f"{_pick(seed + 'a', 900000) + 100000}"},
            {**base, "time": "12:42", "result": "approved", "auth_code": f"{_pick(seed + 'b', 900000) + 100000}"}],
            "note": "Two approved payments for the same amount and card a minute apart."}
    if kind == 1:
        return {"found": True, "demo_data": True, "payments": [
            {**base, "time": "15:07", "result": "declined", "reason": _DECLINES[_pick(seed + "d", len(_DECLINES))]}]}
    if kind == 2:
        return {"found": False, "demo_data": True, "reason": f"No payment of {q.amount:.2f} on {day} on this terminal."}
    return {"found": True, "demo_data": True, "payments": [
        {**base, "time": "10:15", "result": "approved", "auth_code": f"{_pick(seed + 'a', 900000) + 100000}"}]}


class CaseRequest(BaseModel):
    serial_number: str
    category: str
    summary: str
    urgent: bool = False
    callback_phone: str = ""


# Demo service levels, returned with each case so the agent can state them (it may not invent its own)
_RESPONSE = {True: "within 4 business hours", False: "within 2 business days"}


@router.post("/support-case")
async def support_case(q: CaseRequest):
    serial = _serial(q.serial_number)
    ref = f"CASE-{_pick(serial + q.category + q.summary, 900000) + 100000}"
    return {"created": True, "demo_data": True, "reference": ref, "category": q.category, "urgent": q.urgent,
            "response": _RESPONSE[q.urgent], "callback_phone": q.callback_phone or None}
