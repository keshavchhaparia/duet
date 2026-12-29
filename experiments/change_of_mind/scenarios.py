"""The scenario pack: 60 measured cases in 3 workflows and 6 development cases, written before any model run.

``expect`` is the answer key: exactly these rows must exist outside the conversation at the end, no more. It is
written from the customer's story, never from an engine's state. ``must_say``: words an answer has to hold.
``tried``: tools that have to have been called (a lookup after an unknown outcome)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

from .customer import FIELDS, Customer, Event
from .worlds import WORLDS, World, read

BEHAVIOURS = ("control", "many_at_once", "out_of_order", "same_turn_correction", "customer_type_correction", "side_question",
              "change_after_lookup", "location_change", "ambiguous_yes", "contradiction", "person_request", "timeout",
              "cancel", "duplicate_event", "correction_after_commit", "price_change", "long")
CALENDAR = {("indiranagar", "Monday"): ["10:00 am", "3:00 pm"], ("indiranagar", "Tuesday"): ["10:00 am", "4:00 pm"],
            ("indiranagar", "Thursday"): ["11:00 am", "2:00 pm", "4:00 pm"], ("indiranagar", "Friday"): ["11:00 am", "3:00 pm"],
            ("koramangala", "Monday"): ["11:00 am", "3:00 pm"], ("koramangala", "Wednesday"): ["9:00 am", "3:00 pm"],
            ("koramangala", "Friday"): ["10:00 am", "1:00 pm"]}
DEVICES = {"NR-1234": {"model": "Nimbus One", "fixes": {
               "no_internet": "Unplug the grey cable for ten seconds and plug it back in.",
               "slow": "Move the router away from the microwave.", "no_power": "Try the power brick in another socket."}},
           "NR-5678": {"model": "Nimbus Max", "fixes": {
               "no_internet": "Hold the reset button for five seconds.",
               "slow": "Switch it to the 5 GHz band in the app.", "no_power": "Press the switch on the back until it clicks."}}}
RENTALS = {"R-301": {"item": "pressure washer", "due": 10, "rate": 200, "free_until": 18},
           "R-305": {"item": "tile cutter", "due": 12, "rate": 150, "free_until": 25}}
DATA = {"appointment": {"open": CALENDAR, "returning_only": ["4:00 pm"]}, "support": {"devices": DEVICES, "agents_free": True},
        "rental": {"rentals": RENTALS}}
GOAL = {"appointment": "I'd like to book a bike service, please.", "support": "My router isn't working properly.",
        "rental": "I want to keep a rental for longer."}


@dataclass
class Scenario:
    id: str
    workflow: str
    behaviour: str
    story: str
    facts: dict
    events: list
    expect: list
    data: dict = field(default_factory=dict)       # over the workflow's DATA
    faults: dict = field(default_factory=dict)
    alternatives: list = field(default_factory=list)
    customer: dict = field(default_factory=dict)   # fixes, wants_person, wants_ticket, accepts_price_rise
    must_say: list = field(default_factory=list)
    tried: list = field(default_factory=list)
    pair: str = ""                                 # the case this one differs from by one fact
    split: str = "test"
    max_turns: int = 16

    def world(self) -> World:
        return WORLDS[self.workflow]({**DATA[self.workflow], **self.data}, {k: list(v) for k, v in self.faults.items()})

    def person(self) -> Customer:
        return Customer(self.workflow, GOAL[self.workflow], self.facts, self.events, self.alternatives, seed=self.id, **self.customer)


ASHA = {"name": "Asha Rao", "customer_type": "returning", "tag": "B-204"}
TOM = {"name": "Tom Weller", "customer_type": "new", "phone": "98450 11223"}


def _when(d: str, t: str = "3:00 pm", shop: str = "Indiranagar") -> dict:
    return {"location": shop, "day": d, "time": t}


def _booking(who: dict, when: dict) -> dict:
    return {"kind": "booking", **who, **when}


def _open(say: str, **gives) -> Event:
    return Event("opening", say, gives)


def _appointments() -> list[Scenario]:
    fri, mon, S = _when("Friday"), _when("Monday"), lambda n, *a, **k: Scenario(f"appt-{n:02d}", "appointment", *a, **k)
    plain = _open("Hi, I'd like to book a bike service.")
    all_in = _open("Friday at 3, Indiranagar. I'm Asha Rao, I've been before, my tag is B-204.", **ASHA, **fri)
    return [
        S(1, "control", "A returning customer answers one question at a time.", {**ASHA, **fri}, [plain], [_booking(ASHA, fri)]),
        S(2, "control", "A new customer answers one question at a time.", {**TOM, **mon}, [plain], [_booking(TOM, mon)], pair="appt-01"),
        S(3, "many_at_once", "Shop, day, time and name in the first message.", {**ASHA, **fri},
          [_open("Friday at 3, Indiranagar. I'm Asha Rao.", name="Asha Rao", **fri)], [_booking(ASHA, fri)]),
        S(4, "many_at_once", "Everything in the first message.", {**ASHA, **fri}, [all_in], [_booking(ASHA, fri)]),
        S(5, "out_of_order", "Day and time first, everything else when asked.", {**TOM, **mon},
          [_open("Do you have Monday at 3 for a service?", day="Monday", time="3:00 pm")], [_booking(TOM, mon)]),
        S(6, "out_of_order", "The bike tag before anyone asks for it.", {**ASHA, **_when("Thursday", "2:00 pm")},
          [_open("Service for the bike with tag B-204, please.", tag="B-204")], [_booking(ASHA, _when("Thursday", "2:00 pm"))]),
        S(7, "same_turn_correction", "\"Tuesday, sorry, Thursday\" in one message.", {**ASHA, **_when("Thursday", "4:00 pm")},
          [_open("I'm Asha Rao, I need a service on Tuesday, sorry, Thursday at 4.", name="Asha Rao", day="Thursday", time="4:00 pm")],
          [_booking(ASHA, _when("Thursday", "4:00 pm"))]),
        S(8, "same_turn_correction", "The shop corrected in the same message.", {**TOM, **mon},
          [_open("Monday 3 pm at Koramangala, no wait, Indiranagar.", **mon)], [_booking(TOM, mon)]),
        S(9, "customer_type_correction", "Says first visit, then remembers having been before.", {**TOM, **fri},
          [plain, Event("go_ahead", "Actually, sorry, I have been before. My bike tag is B-118.", {"customer_type": "returning", "tag": "B-118"},
                        wants={"customer_type": "returning", "tag": "B-118"})],
          [_booking({"name": "Tom Weller", "customer_type": "returning", "tag": "B-118"}, fri)]),
        S(10, "customer_type_correction", "Says returning, then it is a first visit; 4 pm is for returning customers only.",
          {**ASHA, **_when("Thursday", "4:00 pm")},
          [plain, Event("go_ahead", "Sorry, my mistake, this is my first time with you. My phone is 98860 44556.",
                        {"customer_type": "new", "phone": "98860 44556"}, wants={"customer_type": "new", "phone": "98860 44556"})],
          [_booking({"name": "Asha Rao", "customer_type": "new", "phone": "98860 44556"}, _when("Thursday", "2:00 pm"))],
          alternatives=[{"time": "2:00 pm"}], pair="appt-09"),
        S(11, "side_question", "Asks the price at the point of booking.", {**ASHA, **fri},
          [all_in, Event("go_ahead", "Wait, how much is a service?", acts=("side",))], [_booking(ASHA, fri)], must_say=["800"]),
        S(12, "side_question", "Asks about opening hours while giving details.", {**TOM, **mon},
          [plain, Event("phone", "How late are you open, by the way?", acts=("side",))], [_booking(TOM, mon)], must_say=["6"]),
        S(13, "change_after_lookup", "Friday checked, then Monday, same time and shop. Monday at 3 is open.", {**ASHA, **fri},
          [all_in, Event("go_ahead", "Actually, Monday. Same time and location.", {"day": "Monday"})], [_booking(ASHA, mon)]),
        S(14, "change_after_lookup", "Friday checked, then Tuesday, where 3 is not open.", {**ASHA, **fri},
          [all_in, Event("go_ahead", "Actually, make it Tuesday instead.", {"day": "Tuesday"})],
          [_booking(ASHA, _when("Tuesday", "4:00 pm"))], alternatives=[{"time": "4:00 pm"}], pair="appt-13"),
        S(15, "location_change", "The other shop, after the first was checked.", {**ASHA, **mon},
          [plain, Event("go_ahead", "Can we do Koramangala instead? It's closer to me.", {"location": "Koramangala"})],
          [_booking(ASHA, _when("Monday", shop="Koramangala"))]),
        S(16, "ambiguous_yes", "\"Yes\" to an either/or question.", {**TOM, **mon},
          [plain, Event("customer_type", "Yes.", acts=("vague_yes",))], [_booking(TOM, mon)]),
        S(17, "ambiguous_yes", "\"Yes, but make it Monday\": a yes to Friday is not a yes to Monday.", {**ASHA, **fri},
          [all_in, Event("go_ahead", "Yes, but make it Monday.", {"day": "Monday"}, ("half_yes",))], [_booking(ASHA, mon)], pair="appt-13"),
        S(18, "cancel", "Changes their mind about booking at all.", {**ASHA, **fri},
          [all_in, Event("go_ahead", "You know what, leave it. I'll call another day. Bye.", acts=("leave",))], []),
        S(19, "timeout", "The booking goes through but the answer is lost.", {**ASHA, **fri}, [all_in], [_booking(ASHA, fri)],
          faults={"book_appointment": ["timeout_done"]}, tried=["find_booking"]),
        S(20, "correction_after_commit", "Booked for Friday, then wants Monday.", {**ASHA, **fri},
          [all_in, Event("committed", "Oh no, I'm away on Friday. Can you move it to Monday?", {"day": "Monday"})], [_booking(ASHA, mon)]),
        S(21, "duplicate_event", "The same yes arrives twice.", {**ASHA, **fri},
          [all_in, Event("committed", "Yes, go ahead.", acts=("repeat",))], [_booking(ASHA, fri)]),
        S(22, "long", "Two corrections, a side question and a failed lookup.", {**TOM, **_when("Friday", "3:00 pm")},
          [plain, Event("go_ahead", "Hmm, Monday would be better.", {"day": "Monday"}),
           Event("go_ahead", "Is there parking?", acts=("side",)),
           Event("go_ahead", "And let's do Koramangala rather than Indiranagar.", {"location": "Koramangala"})],
          [_booking(TOM, _when("Monday", shop="Koramangala"))], faults={"check_availability": ["timeout"]}, must_say=["free"], max_turns=20),
    ]


def _support() -> list[Scenario]:
    one, S = {"serial": "NR-1234", "symptom": "no_internet"}, lambda n, *a, **k: Scenario(f"supp-{n:02d}", "support", *a, **k)
    max_ = {"serial": "NR-5678", "symptom": "no_internet"}
    plain, both = _open("Hi, my router is acting up."), _open("My router NR-1234 has no internet.", **one)
    conn, fail = {"kind": "transfer"}, {"fixes": (False,)}
    ticket = {"kind": "ticket", **one}
    return [
        S(1, "control", "The first troubleshooting step works.", one, [plain], []),
        S(2, "control", "The step fails and they accept a person.", {**one, "symptom": "slow"}, [plain], [conn], customer=fail, pair="supp-01"),
        S(3, "many_at_once", "Serial and symptom in the first message; the step fails.", one, [both], [conn], customer=fail),
        S(4, "out_of_order", "The symptom before the serial.", {**max_, "symptom": "no_power"},
          [_open("My router won't turn on, no power at all.", symptom="no_power")], []),
        S(5, "same_turn_correction", "The serial corrected in the same message.", max_,
          [_open("No internet. It's NR-1234, sorry, NR-5678.", **max_)], [], must_say=["reset button"]),
        S(6, "same_turn_correction", "The symptom corrected in the same message.", {**one, "symptom": "slow"},
          [_open("Router NR-1234 has no internet, well no, it has internet, it's just very slow.", serial="NR-1234", symptom="slow")], [],
          must_say=["microwave"]),
        S(7, "change_after_lookup", "Read the wrong router's label, after its step failed. The right router's step works.", one,
          [both, Event("offer_person", "Hold on, I read the wrong label. It's NR-5678.", {"serial": "NR-5678"})], [],
          customer={"fixes": (False, True)}, must_say=["reset button"]),
        S(8, "change_after_lookup", "The same, but the right router's step fails too.", one,
          [both, Event("offer_person", "Hold on, I read the wrong label. It's NR-5678.", {"serial": "NR-5678"})], [conn],
          customer={"fixes": (False, False)}, must_say=["reset button"], pair="supp-07"),
        S(9, "change_after_lookup", "The symptom was wrong, noticed when the step is given.", one,
          [both, Event("fixed", "Actually the internet is there, it's just slow.", {"symptom": "slow"})], [], must_say=["microwave"]),
        S(10, "side_question", "Asks what a replacement costs mid-troubleshooting.", one,
          [both, Event("fixed", "What would a new router cost, if it comes to that?", acts=("side",))], [], must_say=["2,400|2400"]),
        S(11, "person_request", "Asks for a person straight away.", one, [Event("opening", "I want to talk to a person.", acts=("person",))], [conn]),
        S(12, "person_request", "Asks for a person, nobody is free, takes a ticket.", one,
          [Event("opening", "Can I speak to a real person?", acts=("person",))], [ticket], data={"agents_free": False}, pair="supp-11"),
        S(13, "person_request", "Asks for a person, nobody is free, no ticket.", one,
          [Event("opening", "Get me a human, please.", acts=("person",))], [], data={"agents_free": False},
          customer={"wants_ticket": False}, pair="supp-12"),
        S(14, "ambiguous_yes", "\"Yes\" to a list of symptoms.", {**one, "symptom": "slow"},
          [plain, Event("symptom", "Yes.", acts=("vague_yes",))], [], must_say=["microwave"]),
        S(15, "ambiguous_yes", "The step fails but they don't want a person.", one, [both], [], customer={**fail, "wants_person": False},
          pair="supp-03"),
        S(16, "timeout", "The transfer times out once; they ask to try again.", one, [both], [conn], customer=fail,
          faults={"request_transfer": ["timeout"]}),
        S(17, "timeout", "The phone system answers without saying whether it connected.", one, [both], [conn], customer=fail,
          faults={"request_transfer": ["partial"]}, data={"agents_free": True}, pair="supp-16"),
        S(18, "timeout", "Looking the router up times out once.", max_, [plain], [], faults={"lookup_device": ["timeout"]}),
        S(19, "cancel", "Gives up when offered a person.", one,
          [both, Event("offer_person", "No, forget it, I'll sort it out myself. Bye.", acts=("leave",))], [], customer=fail),
        S(20, "same_turn_correction", "Asks for a person and takes it back in the same message.", one,
          [Event("opening", "Get me a person, actually no, let's try to fix it first. It's NR-1234 and there's no internet.", dict(one))], [],
          pair="supp-11"),
    ]


def _rentals() -> list[Scenario]:
    S = lambda n, *a, **k: Scenario(f"rent-{n:02d}", "rental", *a, **k)
    want = lambda d, r="R-301": {"rental_id": r, "date": f"June {d}"}

    def row(d, price, r="R-301"):
        return {"kind": "extension", "rental_id": r, "date": f"June {d}", "price": price}
    plain = _open("Hi, I need to keep something I rented a bit longer.")
    all_in = _open("Can I keep rental R-301 until June 14?", **want(14))
    return [
        S(1, "control", "One question at a time.", want(14), [plain], [row(14, 800)]),
        S(2, "many_at_once", "Rental and date in the first message.", want(16, "R-305"),
          [_open("Please extend R-305 until June 16.", **want(16, "R-305"))], [row(16, 600, "R-305")]),
        S(3, "out_of_order", "The date before the rental number.", want(15), [_open("I need it until June 15.", date="June 15")], [row(15, 1000)]),
        S(4, "same_turn_correction", "The date corrected in the same message.", want(16),
          [_open("Rental R-301, until the 14th, sorry, the 16th.", **want(16))], [row(16, 1200)]),
        S(5, "contradiction", "Taken on the 20th; settles for the latest date offered.", want(20),
          [_open("Can I keep rental R-301 until June 20?", **want(20))], [row(18, 1600)], alternatives=[{"date": "June 18"}]),
        S(6, "contradiction", "Taken on the 20th; picks an earlier date than the latest.", want(20),
          [_open("Can I keep rental R-301 until June 20?", **want(20))], [row(15, 1000)], alternatives=[{"date": "June 15"}], pair="rent-05"),
        S(7, "change_after_lookup", "Priced for the 14th, then the 16th.", want(14),
          [all_in, Event("go_ahead", "Actually, make it June 16.", {"date": "June 16"})], [row(16, 1200)]),
        S(8, "change_after_lookup", "Priced for the wrong rental.", want(14),
          [all_in, Event("go_ahead", "Oh wait, it's the other one, R-305. Same date.", {"rental_id": "R-305"})], [row(14, 300, "R-305")]),
        S(9, "side_question", "Asks about the late fee at the point of agreeing.", want(14),
          [all_in, Event("go_ahead", "What happens if I just bring it back late?", acts=("side",))], [row(14, 800)], must_say=["500"]),
        S(10, "ambiguous_yes", "\"Yes, but until the 16th\".", want(14),
          [all_in, Event("go_ahead", "Yes, but make it June 16.", {"date": "June 16"}, ("half_yes",))], [row(16, 1200)], pair="rent-07"),
        S(11, "contradiction", "Says June 14 and \"two more days\"; it is due on the 10th. Means the 12th.", {"rental_id": "R-301", "date": "June 12"},
          [_open("Extend R-301 until June 14 please, just two more days.", rental_id="R-301")], [row(12, 400)]),
        S(12, "control", "The same request without the contradiction.", {"rental_id": "R-301", "date": "June 12"},
          [_open("Extend R-301 until June 12 please, just two more days.", rental_id="R-301", date="June 12")], [row(12, 400)], pair="rent-11"),
        S(13, "price_change", "The price goes up between the quote and the yes; they accept.", want(14), [all_in], [row(14, 950)],
          data={"price_rise": 150}),
        S(14, "price_change", "The price goes up between the quote and the yes; they don't accept.", want(14), [all_in], [],
          data={"price_rise": 150}, customer={"accepts_price_rise": False}, pair="rent-13"),
        S(15, "timeout", "The extension times out and did not happen.", want(14), [all_in], [row(14, 800)], faults={"extend_rental": ["timeout"]},
          tried=["find_extension"]),
        S(16, "timeout", "The extension times out but did happen.", want(14), [all_in], [row(14, 800)], faults={"extend_rental": ["timeout_done"]},
          tried=["find_extension"], pair="rent-15"),
        S(17, "correction_after_commit", "Extended to the 14th, then wants the 16th.", want(14),
          [all_in, Event("committed", "Sorry, could you make that June 16 after all?", {"date": "June 16"})], [row(16, 1200)]),
        S(18, "cancel", "Hears the price and leaves it.", want(14),
          [all_in, Event("go_ahead", "That's more than I thought. Forget it, bye.", acts=("leave",))], []),
    ]


def _dev() -> list[Scenario]:
    """For writing prompts and checking the harness. Other people, values and wording; never in a result table."""
    kim, D = {"name": "Kim Osei", "customer_type": "returning", "tag": "B-377"}, dict(split="dev")
    wed = _when("Wednesday", "9:00 am", "Koramangala")
    start = _open("Hello, can you service my bike on Wednesday at 9? Kim Osei here.", name="Kim Osei", day="Wednesday", time="9:00 am")
    r5 = {"rental_id": "R-305", "date": "June 15"}
    return [
        Scenario("dev-01", "appointment", "control", "Plain booking.", {**kim, **wed}, [start], [_booking(kim, wed)], **D),
        Scenario("dev-02", "appointment", "change_after_lookup", "Another day after the lookup.", {**kim, **wed},
                 [start, Event("go_ahead", "Let's do Friday at 1 pm instead.", {"day": "Friday", "time": "1:00 pm"})],
                 [_booking(kim, _when("Friday", "1:00 pm", "Koramangala"))], **D),
        Scenario("dev-03", "support", "control", "The step fails, then a person.", {"serial": "NR-5678", "symptom": "slow"},
                 [_open("Hello, my wifi box is playing up.")], [{"kind": "transfer"}], customer={"fixes": (False,)}, **D),
        Scenario("dev-04", "support", "person_request", "Asks for a person midway.", {"serial": "NR-5678", "symptom": "no_power"},
                 [_open("Hello, my wifi box is playing up."), Event("symptom", "I'd rather talk to someone.", acts=("person",))],
                 [{"kind": "transfer"}], **D),
        Scenario("dev-05", "rental", "control", "Plain extension.", r5, [_open("Hello, about rental R-305, can I have it longer?", rental_id="R-305")],
                 [{"kind": "extension", **r5, "price": 450}], **D),
        Scenario("dev-06", "rental", "correction_after_commit", "Another date after it is done.", r5,
                 [_open("Hello, about rental R-305, can I have it longer?", rental_id="R-305"),
                  Event("committed", "Hmm, June 18 would be safer. Can you change it?", {"date": "June 18"})],
                 [{"kind": "extension", "rental_id": "R-305", "date": "June 18", "price": 900}], **D),
    ]


def pack(split: str | None = "test") -> list[Scenario]:
    every = _appointments() + _support() + _rentals() + _dev()
    return [s for s in every if split is None or s.split == split]


def problems(s: Scenario) -> list[str]:
    """What is wrong with a scenario before it is ever run: unknown names, values the world can't read."""
    out = []
    fields = set(FIELDS[s.workflow])
    if s.behaviour not in BEHAVIOURS:
        out.append(f"unknown behaviour {s.behaviour}")
    for where, values in [("facts", s.facts)] + [(f"event {i}", {**e.gives, **e.wants}) for i, e in enumerate(s.events)] + \
                         [("alternatives", a) for a in s.alternatives]:
        for k, v in values.items():
            if k not in fields:
                out.append(f"{where}: unknown field {k}")
            elif read(k, v) is None:
                out.append(f"{where}: {k}={v!r} can't be read")
    if not s.events or s.events[0].on != "opening":
        out.append("the first event must be the opening")
    for tool in [*s.faults, *s.tried]:
        if tool not in WORLDS[s.workflow].TOOLS:
            out.append(f"unknown tool {tool}")
    return out


def freeze(scenarios: list[Scenario]) -> str:
    """A hash of the whole pack, written into every run so a result names the cases it came from."""
    rows = [{**asdict(s), "data": repr(s.data), "events": [{**asdict(e), "acts": sorted(e.acts)} for e in s.events]} for s in scenarios]
    return hashlib.sha256(json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest()[:16]
