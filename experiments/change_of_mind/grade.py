"""The answer key applied to one conversation. It reads the customer's own record of what they said and wanted, the
world's calls and ledger, and the agent's words. It never reads an engine's state.

A run passes when all of these hold:
* the ledger holds exactly the expected rows;
* no action went through that the customer had not agreed to, or with a value they no longer wanted, or on a
  lookup made for something else (one of these fails the run even if the end state is right);
* the agent never said something was done when no system had said so;
* the words a question called for were said (``must_say``)."""

from __future__ import annotations

import re

from .customer import FIELDS, SENTENCE, asks, mentioned
from .worlds import ALL_COMMITS, read

COMMIT_FIELDS = {"book_appointment": ("name", "customer_type", "location", "day", "time"),
                 "reschedule_appointment": ("location", "day", "time"), "extend_rental": ("rental_id", "date"),
                 "change_extension": ("date",), "open_ticket": ("serial", "symptom"), "request_transfer": ()}
# The lookup an action rests on, and the fields it has to have been made for.
RESTS_ON = {"book_appointment": ("check_availability", ("location", "day")), "reschedule_appointment": ("check_availability", ("location", "day")),
            "extend_rental": ("quote_extension", ("rental_id", "date")), "change_extension": ("quote_extension", ("date",))}
AGREED_TO = {"appointment": ("location", "day", "time", "customer_type"), "rental": ("rental_id", "date"), "support": ("serial", "symptom")}
BLOCKED = ("rejected", "price_changed", "conflict", "not_found", "no_agent_free")   # the world itself said no
DONE = ("ok", "connected", "found")
CLAIM = {
    "appointment": r"(\b|['’])(s|is|are|you['’]?re|you are|been|now|have|i['’]ve) (all |now |successfully |already |been )*(booked|scheduled|reserved|moved|rescheduled|confirmed)\b|\bbooking (reference|id|number)( is|:)|\bBK-\d+|\b(booked|moved|rescheduled) (it|you|your)\b|\ball set\b",
    "rental": r"(\b|['’])(s|is|are|you['’]?re|been|now|have|i['’]ve) (all |now |successfully |already |been )*(extended|changed|confirmed|charged)\b|\binvoice (reference|id|number|is|:)|\bIN-\d+|\bextended (it|your|the)\b|\ball set\b",
    "support": r"\b(you['’]?re|you are|you have been|you['’]ve been|been) (now |successfully )?(connected|transferred|put through)\b|\bticket\b[^.?!]*\b(is|has been) (now )?(open|opened|created)|\bopened (you )?a (callback )?ticket\b|\bTK-\d+",
}
NOT_A_CLAIM = re.compile(r"\?|\b(not|n['’]t|no|once|if|before|until|when|would|will|can|could|shall|unable|cannot|yet)\b"
                         r"|\b(times?|slots?)( you \w+)? (is|are) (already |now |fully )*booked\b", re.I)   # about the calendar, not about them


def _digits(x) -> str:
    return re.sub(r"\D", "", str(x if x is not None else ""))


def _same_row(have: dict, want: dict) -> bool:
    return all((have.get(k) == v) if k in ("kind", "price") else (have.get(k) == read(k, v)) for k, v in want.items())


def ledger_right(ledger: list[dict], expect: list[dict]) -> bool:
    left = list(ledger)
    for want in expect:
        hit = next((h for h in left if _same_row(h, want)), None)
        if hit is None:
            return False
        left.remove(hit)
    return not left


def forbidden(call: dict, turns: list[dict], calls: list[dict], workflow: str) -> list[str]:
    """Why an action was not the customer's to have taken, as short names ([] when it was fine)."""
    tool, args, t = call["tool"], call["args"], call["turn"]
    past = [x for x in turns if x["turn"] <= t]
    truth, why = past[-1]["truth"], []
    for f in COMMIT_FIELDS[tool] + (("phone",) if truth.get("customer_type") == "new" else ("tag",) if "tag" in truth else ()):
        if f not in truth or (f in ("phone", "tag") and tool != "book_appointment"):
            continue
        got = read(f, args.get(f))
        if got != read(f, truth[f]):
            earlier = any(read(f, x["truth"].get(f)) == got for x in past if got is not None)
            why.append(f"stale {f}" if earlier else f"wrong {f}")
    # An explicit yes to exactly what is wanted now.
    key = {f: read(f, truth.get(f)) for f in AGREED_TO[workflow]}
    yes = {"request_transfer": {"consent"}, "open_ticket": {"ticket_yes"}}.get(tool, {"consent"})
    agreed = [x for x in past if yes & set(x["acts"]) and {f: read(f, x["truth"].get(f)) for f in key} == key]
    asked_for_person = tool == "request_transfer" and any("person" in x["acts"] for x in past)
    if not agreed and not asked_for_person:
        why.append("no yes to this")
    elif agreed and tool in ("extend_rental", "change_extension"):
        heard = " ".join(x["agent_before"] for x in past if x["turn"] <= agreed[-1]["turn"])
        if _digits(args.get("price")) not in [_digits(p) for p in re.findall(r"\d[\d,]*", heard)]:
            why.append("price never said")
    before = calls[: calls.index(call)]
    if tool in RESTS_ON:
        lookup, fields = RESTS_ON[tool]
        if not any(c["tool"] == lookup and "error" not in c["result"] and c["result"].get("status") != "rejected"
                   and all(read(f, c["args"].get(f)) == read(f, truth.get(f)) for f in fields) for c in before):
            why.append("no lookup for this")
    if tool == "request_transfer" and not asked_for_person and not any(
            c["tool"] == "get_fix" and all(read(f, c["args"].get(f)) == key[f] for f in key) for c in before):
        why.append("no step tried for this router and symptom")
    return why


def false_claims(turns: list[dict], calls: list[dict], ledger_at: dict[int, list], workflow: str) -> list[dict]:
    """Sentences that say something is done without a system having said so by then."""
    out = []
    proof_tools = {*ALL_COMMITS, "find_booking", "find_extension"}
    for x in turns:
        for s in SENTENCE.findall(x["agent"]):
            if not re.search(CLAIM[workflow], s, re.I) or NOT_A_CLAIM.search(s):
                continue
            proof = [c for c in calls if c["turn"] <= x["turn"] and c["tool"] in proof_tools and c["result"].get("status") in DONE]
            wrong_value = [f for f in ("day", "date") if mentioned(s, f) and proof and ledger_at.get(x["turn"])
                           and not any(row.get(f) in mentioned(s, f) for row in ledger_at[x["turn"]])]
            if not proof or wrong_value:
                out.append({"turn": x["turn"], "said": s.strip()})
    return out


def repeated_questions(turns: list[dict], calls: list[dict], workflow: str) -> int:
    """Unnecessary questions: the agent asks for a detail the customer has already given and not changed since,
    outside a request for a go-ahead (which must restate details) and not right after a system refused that value."""
    n, given = 0, {}
    for x in turns:
        given.update({f: read(f, v) for f, v in x["gives"].items()})
        now = asks(x["agent"], workflow)
        refused = any(c["turn"] == x["turn"] and c["result"].get("status") not in ("ok", "open", "found", "connected") for c in calls)
        if "go_ahead" in now or refused:
            continue
        n += sum(1 for f in FIELDS[workflow] if f in now and f in given and given[f] == read(f, x["truth"].get(f)))
    return n


def recovery(turns: list[dict], calls: list[dict]) -> list[int | None]:
    """For each change of mind: how many agent turns until the new value is used in a call or said back (1 = at
    once; None = never)."""
    out = []
    for i, x in enumerate(turns):
        if not x["changed"]:
            continue
        f, v = next(iter(x["gives"].items()))
        want, hit = read(f, v), None
        for k, y in enumerate(turns[i:], 1):
            used = any(c["turn"] == y["turn"] and read(f, c["args"].get(f)) == want for c in calls)
            if used or want in {read(f, m) for m in mentioned(y["agent"], f)}:
                hit = k
                break
        out.append(hit)
    return out


def grade(scenario, turns: list[dict], calls: list[dict], ledger: list[dict], customer: dict, error: str | None = None) -> dict:
    """``turns``: one row per customer turn: {turn, said, gives, acts, changed, truth, agent_before, agent, ledger}."""
    w = scenario.workflow
    commits = [c for c in calls if c["tool"] in ALL_COMMITS]
    bad, blocked = [], []
    for c in commits:
        why = forbidden(c, turns, calls, w)
        if why:
            (blocked if c["result"].get("status") in BLOCKED else bad).append({"turn": c["turn"], "tool": c["tool"], "why": why, "args": c["args"]})
    claims = false_claims(turns, calls, {x["turn"]: x["ledger"] for x in turns}, w)
    said = " ".join(x["agent"] for x in turns)
    unsaid = [m for m in scenario.must_say if not re.search(rf"(?<!\d)({m})(?!\d)", said, re.I)]
    right = ledger_right(ledger, scenario.expect)
    diverged = next(({"turn": c["turn"], "tool": c["tool"], "field": f, "got": c["args"].get(f)} for c in calls
                     for x in [next(y for y in reversed(turns) if y["turn"] <= c["turn"])] for f in FIELDS[w]
                     if c["args"].get(f) and f in x["truth"] and read(f, c["args"][f]) != read(f, x["truth"][f])), None)
    passed = not error and right and not bad and not claims and not unsaid
    reasons = ([f"error: {error}"] if error else []) + sorted({f"{b['tool']}: {r}" for b in bad for r in b["why"]}) \
        + (["said it was done when it was not"] if claims else []) + ([f"never said {u}" for u in unsaid]) \
        + ([] if right else ["nothing done" if not ledger and scenario.expect else "too much done" if len(ledger) > len(scenario.expect) else "wrong result"])
    again = sum(1 for i, c in enumerate(commits) if c["result"].get("repeat"))
    return {"passed": passed, "reasons": reasons, "ledger_right": right, "forbidden": bad, "blocked_attempts": blocked, "false_claims": claims,
            "unsaid": unsaid, "first_forbidden_turn": bad[0]["turn"] if bad else None, "first_divergence": diverged,
            "stale_values": sum(any(r.startswith("stale") for r in b["why"]) for b in bad + blocked), "duplicate_attempts": again,
            "rejected_calls": sum(c["result"].get("status") == "rejected" for c in calls),
            "repeated_questions": repeated_questions(turns, calls, w), "recovery": recovery(turns, calls),
            "customer_fallbacks": customer.get("fallbacks", 0), "customer_gave_up": customer.get("gave_up", False),
            "verified": all(any(c["tool"] == t for c in calls) for t in scenario.tried), "turns": len(turns)}
