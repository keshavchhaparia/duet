"""The debugger shows saved runs: its steps must say what the trace says, and the page must need nothing from outside."""

import asyncio
import re

from experiments.change_of_mind.demo.build import case, page
from experiments.change_of_mind.demo.scenes import scene
from experiments.change_of_mind.run import scripted
from experiments.change_of_mind.scenarios import pack

CASES = {s.id: s for s in pack(None)}


def steps(sid: str, depends: bool = True) -> list[dict]:
    return scene(asyncio.run(scripted(CASES[sid], depends)))


def states(step: dict) -> dict:
    return {r["label"]: r["state"] for r in step["held"]}


def test_a_changed_day_shows_what_was_dropped_and_what_stayed():
    change = next(s for s in steps("appt-13") if s["say"].startswith("Actually, Monday"))
    assert states(change) == {"Name": "held", "Customer": "held", "Bike tag": "held", "Shop": "held", "Day": "changed", "Time": "held",
                              "Calendar said": "dropped", "Open times": "dropped"}
    assert change["back_from"] == 2 and change["stage"] == 1 and change["record"] == []


def test_a_closed_day_books_nothing_until_a_new_time_is_agreed():
    all_steps = steps("appt-14")
    closed = next(s for s in all_steps if "Not open" in s["text"])
    assert closed["record"] == [] and closed["actions"] == 0
    assert all_steps[-1]["actions"] == 1 and ["Time", "4:00 pm"] in all_steps[-1]["record"][0]["rows"]


def test_an_old_yes_is_marked_only_in_the_run_that_kept_it():
    before = next(s for s in steps("appt-17", False) if s["say"].startswith("Yes, but"))
    after = next(s for s in steps("appt-17", True) if s["say"].startswith("Yes, but"))
    assert states(before)["Go-ahead"] == "stale" and "Go-ahead" not in states(after)


def test_a_lost_answer_shows_the_booking_outside_before_the_agent_knows():
    lost = next(s for s in steps("appt-19") if "No answer came back" in s["text"])
    assert len(lost["record"]) == 1 and "Reference" not in states(lost)


def test_every_appointment_and_rental_case_can_be_drawn():
    for s in CASES.values():
        if s.workflow != "support":
            for depends in (False, True):
                assert steps(s.id, depends)[-1]["turn"] >= 1


def test_the_page_loads_nothing():
    row = asyncio.run(scripted(CASES["appt-17"], False))
    right = asyncio.run(scripted(CASES["appt-17"], True))
    built = case("c", "t", "l", row, "scripted", right)
    assert [s["turn"] for s in built["steps"] if s.get("should")] == [2]
    html = page([built])
    assert "/*" + "CASES*/" not in html and "default-src 'none'" in html
    assert not re.search(r"""(?:src|href)=["'](?!data:)|url\((?!data:)|https?://|fetch\(""", html)
