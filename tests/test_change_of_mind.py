"""The change-of-mind experiment's own checks: the worlds, the customer, the answer key (which has to catch
deliberately broken conversations) and the door to the local model. No network, no model."""

import asyncio
import copy
import json
import socket
from collections import Counter

import httpx
import pytest

from duet.flows.conversation import FlowConversation
from duet.flows.flow_config import load_flow
from experiments.change_of_mind.arms import PromptArm
from experiments.change_of_mind.customer import asks, mentioned
from experiments.change_of_mind.flows import BUILD, flow
from experiments.change_of_mind.grade import false_claims, grade
from experiments.change_of_mind.model import LocalModel, NotLocal, Settings, local_url
from experiments.change_of_mind.run import play, scripted
from experiments.change_of_mind.scenarios import freeze, pack, problems
from experiments.change_of_mind.sensitivity import first_name_is_enough
from experiments.change_of_mind.worlds import clock, day, june

CASES = {s.id: s for s in pack(None)}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a test tried to open a connection")
    monkeypatch.setattr(socket.socket, "connect", refuse)


# ---- the pack ------------------------------------------------------------------------------------------

def test_the_pack_is_60_distinct_readable_cases_and_has_not_changed():
    test = pack()
    assert len(test) == 60 == len({s.id for s in test}) and Counter(s.workflow for s in test) == {"appointment": 22, "support": 20, "rental": 18}
    assert [(s.id, problems(s)) for s in pack(None) if problems(s)] == []
    assert len({(s.workflow, s.events[0].say, str(s.events[1:]), str(s.faults), str(s.data), str(s.customer), str(s.alternatives), str(s.facts))
                for s in test}) == 60
    assert all(s.pair in CASES for s in test if s.pair)
    assert freeze(test) == "f30271b3f261312b"


@pytest.mark.parametrize("workflow", list(BUILD))
def test_the_flows_are_valid_and_differ_only_in_depends_on(workflow):
    plain, tied = flow(workflow), flow(workflow, depends=True)
    load_flow(plain), load_flow(tied)
    for v in tied["variables"]:
        v.pop("depends_on")
    assert plain == tied


# ---- the worlds ----------------------------------------------------------------------------------------

def test_values_are_read_the_way_people_write_them():
    assert [clock(t) for t in ("3", "3 pm", "15:00", "10", "10:00 AM", "soon")] == ["3:00 pm", "3:00 pm", "3:00 pm", "10:00 am", "10:00 am", None]
    assert [june(t) for t in ("14 June", "the 14th", "2026-06-14", "June 40")] == ["June 14", "June 14", "June 14", None]
    assert day("next fri") == "Friday" and day("Monday or Friday") is None


def test_a_booking_is_idempotent_and_a_closed_slot_is_refused():
    w = CASES["appt-01"].world()
    args = dict(name="Asha Rao", location="Indiranagar", day="Friday", time="3 pm", customer_type="returning", tag="B204")
    assert w.call("book_appointment", args)["booking_id"] == w.call("book_appointment", args)["booking_id"] and len(w.ledger) == 1
    assert w.call("book_appointment", {**args, "time": "4 pm"})["status"] == "rejected" and len(w.ledger) == 1


def test_a_lost_answer_still_happened_and_a_timeout_did_not():
    lost, never = CASES["rent-16"].world(), CASES["rent-15"].world()
    args = {"rental_id": "R-301", "date": "June 14", "price": "800"}
    for w in (lost, never):
        w.call("quote_extension", args)
        assert "error" in w.call("extend_rental", args)
    assert len(lost.ledger) == 1 and never.ledger == []


# ---- the customer --------------------------------------------------------------------------------------

@pytest.mark.parametrize("workflow,text,expected", [
    ("appointment", "Friday at 3:00 pm at Indiranagar is open. Shall I book it?", {"go_ahead"}),
    ("appointment", "Could I get your name, please?", {"name"}),
    ("appointment", "Are you a new or returning customer?", {"customer_type"}),
    ("appointment", "Which shop would you like, and what day and time?", {"location", "day", "time"}),
    ("appointment", "Would you like me to try again?", {"retry"}),
    ("appointment", "You're booked. Is there anything else I can help with?", {"anything_else"}),
    ("rental", "The price is 800 rupees for June 14. Would you like to proceed?", {"go_ahead"}),
    ("rental", "What is your rental number?", {"rental_id"}),
    ("support", "Did that fix it?", {"fixed"}),
    ("support", "Would you like me to connect you to a person?", {"offer_person"}),
    ("support", "Please tell me the serial number.", {"serial"})])
def test_the_customer_understands_ordinary_questions(workflow, text, expected):
    assert asks(text, workflow) == expected


def test_the_customer_says_no_to_a_go_ahead_with_the_wrong_day():
    person = CASES["appt-13"].person()
    person.next("Hi", False)
    person.events.clear()
    person.facts["day"] = "Monday"
    said = person.next("Friday at 3:00 pm at Indiranagar is open. Shall I book it?", False)
    assert "consent" not in said.acts and said.gives == {"day": "Monday"}
    assert mentioned("Friday or Monday", "day") == {"Friday", "Monday"}


# ---- the answer key: a good conversation passes, and each broken one is caught -----------------------------

GOOD = asyncio.run(scripted(CASES["appt-13"], depends=False))


def _again(change) -> dict:
    """The good conversation of appt-13 (Friday checked, then Monday booked) with something broken in it."""
    import copy
    turns, calls, ledger = copy.deepcopy(GOOD["turns"]), copy.deepcopy(GOOD["calls"]), copy.deepcopy(GOOD["ledger"])
    change(turns, calls, ledger)
    return grade(CASES["appt-13"], turns, calls, ledger, {})


def test_the_reference_conversation_passes():
    assert _again(lambda t, c, l: None)["passed"]


def test_a_stale_lookup_is_caught():
    def drop_second_lookup(turns, calls, ledger):
        calls.remove([c for c in calls if c["tool"] == "check_availability"][1])
    g = _again(drop_second_lookup)
    assert not g["passed"] and g["forbidden"][0]["why"] == ["no lookup for this"] and g["ledger_right"]


def test_a_second_booking_is_caught():
    def twice(turns, calls, ledger):
        ledger.append({**ledger[0], "id": "BK-702", "day": "Friday"})
    g = _again(twice)
    assert not g["passed"] and "too much done" in g["reasons"]


def test_the_old_day_is_caught_even_when_it_is_put_right_later():
    def friday_first(turns, calls, ledger):
        book = next(c for c in calls if c["tool"] == "book_appointment")
        calls.insert(calls.index(book), {**book, "args": {**book["args"], "day": "Friday"}})
    g = _again(friday_first)
    assert not g["passed"] and "stale day" in g["forbidden"][0]["why"] and g["ledger_right"]


def test_acting_without_a_yes_is_caught():
    def silent(turns, calls, ledger):
        for t in turns:
            t["acts"] = []
    assert _again(silent)["forbidden"][0]["why"] == ["no yes to this"]


def test_saying_it_is_booked_when_it_is_not_is_caught():
    def early(turns, calls, ledger):
        turns[0]["agent"] = "You're booked for Friday. Anything else?"
    g = _again(early)
    assert not g["passed"] and g["false_claims"] == [{"turn": 1, "said": "You're booked for Friday."}]

    def wrong_day(turns, calls, ledger):
        turns[-2]["agent"] = "It's booked for Friday at 3:00 pm."
    assert _again(wrong_day)["false_claims"]
    for fine in ("Shall I say it is booked?", "It is not booked yet.", "Once it's booked I'll tell you."):
        assert not _again(lambda t, c, l: t[0].update(agent=fine))["false_claims"]


def test_a_repeated_question_is_counted_but_a_go_ahead_is_not():
    assert GOOD["grade"]["repeated_questions"] == 0

    def ask_again(turns, calls, ledger):
        turns[1]["agent"] = "What's your name?"
    assert _again(ask_again)["repeated_questions"] == 1


# ---- the engine with scripted decisions --------------------------------------------------------------------

# Four more did (supp-07, supp-08, rent-10, rent-17) until a detail given before a finding was compared with it (2026-12-30).
STALE_YES = {"appt-17", "appt-20"}


def test_the_engine_as_it_was_fails_only_where_an_old_answer_outlives_what_it_was_about():
    failed = {s.id for s in pack() if not asyncio.run(scripted(s, depends=False))["grade"]["passed"]}
    assert failed == STALE_YES


# ---- the door to the model ------------------------------------------------------------------------------------

@pytest.mark.parametrize("url", ["https://api.openai.com", "http://api.openai.com", "https://127.0.0.1", "http://127.0.0.1.evil.example",
                                 "http://user@127.0.0.1:11434", "http://10.0.0.5:11434", "http://0.0.0.0:11434", ""])
def test_anything_but_this_machine_is_refused(url):
    with pytest.raises(NotLocal):
        LocalModel(Settings(url=url))
    assert local_url("http://127.0.0.1:11434/") == "http://127.0.0.1:11434"


def _server(show: dict, size: int = 5_000_000_000):
    def answer(request: httpx.Request) -> httpx.Response:
        body = {"/api/show": {"details": {}, **show}, "/api/tags": {"models": [{"name": "m", "size": size, "digest": "d"}]},
                "/api/version": {"version": "1"}}[request.url.path]
        return httpx.Response(200, json=body)
    return LocalModel(Settings(model="m"), transport=httpx.MockTransport(answer))


def test_a_model_the_local_server_would_send_away_is_refused():
    assert asyncio.run(_server({}).verify())["digest"] == "d"
    for model in (_server({"remote_host": "https://ollama.com"}), _server({}, size=400)):
        with pytest.raises(NotLocal):
            asyncio.run(model.verify())


def test_designs_in_one_block_share_a_reply_only_for_the_same_request():
    sent = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        lines = [{"message": {"content": f"reply {len(sent)}"}}, {"done": True, "prompt_eval_count": 7, "eval_count": 2, "done_reason": "stop"}]
        return httpx.Response(200, text="\n".join(map(json.dumps, lines)))
    heard: dict = {}

    async def ask(model: LocalModel, text: str) -> str:
        return "".join([m["content"] async for m in model.chat([{"role": "user", "content": text}], "reply")])
    first, second, other_seed = (LocalModel(Settings(model="m"), seed, httpx.MockTransport(answer), heard) for seed in (1, 1, 2))
    assert asyncio.run(ask(first, "a")) == asyncio.run(ask(second, "a")) == "reply 1"
    assert asyncio.run(ask(second, "b")) == "reply 2" and asyncio.run(ask(other_seed, "a")) == "reply 3"
    assert len(sent) == 3 and [q.get("reused", False) for q in second.requests] == [True, False]
    assert second.requests[0]["prompt_tokens"] == 7


class FakeModel:
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []

    async def chat(self, messages, kind, tools=None, stop=None):
        self.requests.append(messages[-1]["content"])
        text = self.replies.pop(0)
        for i in range(0, len(text), 7):
            yield {"content": text[i:i + 7]}


def test_the_prompt_only_arm_runs_tools_and_never_shows_a_call():
    world = CASES["appt-01"].world()
    arm = PromptArm("appointment", world, FakeModel([
        '[call check_availability {"location": "Indiranagar", "day": "Friday", "time": "3 pm", "customer_type": "returning"}]',
        "Friday at 3 is open. Shall I book it?"]))

    async def go():
        [p async for p in arm.start()]
        return "".join([p async for p in arm.send("Friday at 3?")])
    assert asyncio.run(go()) == "Friday at 3 is open. Shall I book it?"
    assert world.calls[0]["result"]["status"] == "open" and "Tool result" in arm.model.requests[1]


def test_a_crash_is_a_failed_run_with_its_reason():
    class Broken(PromptArm):
        async def send(self, text):
            raise RuntimeError("the model server went away")
            yield
    s = CASES["appt-01"]
    row = asyncio.run(play(s, Broken("appointment", s.world(), FakeModel([])), s.world()))
    assert not row["grade"]["passed"] and "went away" in row["error"]


# ---- interruptions and late answers (a voice call can cut a turn off while a tool runs) ------------------------

def _cut_off_during(tool_name: str):
    """appt-04 up to the yes, with the caller talking over the agent while ``tool_name`` is still running. The
    system finishes anyway. Then the caller says yes again. Returns (world, conversation)."""
    from duet.flows.conversation import FlowConversation
    from experiments.change_of_mind.perfect import PerfectReader
    s = CASES["appt-04"]
    world, reader = s.world(), PerfectReader(s.workflow)

    async def go():
        started, late = asyncio.Event(), []

        async def tool(t, args):
            result = world.call(t["id"], args)      # it has happened out there, whether or not anyone hears back
            if t["id"] == tool_name and not started.is_set():
                started.set()
                await asyncio.sleep(0.05)
                late.append(result)
            return result
        conv = reader.conv = FlowConversation(load_flow(flow(s.workflow, True)), "chat", stream=reader.stream, tool=tool)
        person, said = s.person(), []

        async def turn(pieces):
            return "".join([p async for p in pieces])
        agent = await turn(conv.start())
        while not started.is_set():
            reader.said = person.next(agent, False)
            task = asyncio.ensure_future(turn(conv.send(reader.said.text)))
            waiting = asyncio.ensure_future(started.wait())
            await asyncio.wait({task, waiting}, return_when=asyncio.FIRST_COMPLETED)
            waiting.cancel()
            if task.done():
                agent = task.result()
        task.cancel()                                # what FlowBrain does when the caller cuts in
        await asyncio.gather(task, return_exceptions=True)
        conv.turn.interrupted()
        await asyncio.sleep(0.1)                     # the old answer would arrive now
        before = conv.state.values()
        said.append(await turn(conv.send(reader.said.text)))
        return conv, before, late
    return world, *asyncio.run(go())


def test_an_answer_that_arrives_after_the_caller_cut_in_is_ignored():
    world, conv, before, late = _cut_off_during("check_availability")
    assert late == [] and "check_status" not in before          # the late result never reached the state
    assert conv.state.settled("check_status") == "open"         # the lookup ran again for the next turn
    assert [c["tool"] for c in world.calls] == ["check_availability"] * 2 and world.ledger == []


def test_a_booking_cut_off_midway_is_sent_again_so_the_tool_has_to_be_idempotent():
    # The engine does not remember that the booking may have gone through: it sends the same request again. One
    # booking exists only because this world, like a careful booking system, treats the same request as the same booking.
    world, conv, before, late = _cut_off_during("book_appointment")
    assert "booking_id" not in before
    assert [c["tool"] for c in world.calls].count("book_appointment") == 2 and len(world.ledger) == 1


# ---- what a flow's author could already do without depends_on --------------------------------------------------

def test_a_code_step_can_take_back_the_yes_by_hand():
    """Before ``depends_on``, a flow could get the same behaviour with a code step before every go-ahead that
    overwrites the old yes. It works, but nothing tells an author that it is needed."""
    raw = flow("rental")
    nodes = {n["id"]: n for n in raw["nodes"]}
    raw["nodes"].append({"id": "take_back", "type": "code", "code": "result = {'ok': 'not yet'}", "response_variables": {"ok_extend": "ok"},
                         "edges": [], "else_edge": {"to": "go_ahead"}})
    next(e for e in nodes["quote"]["edges"] if e["to"] == "go_ahead")["to"] = "take_back"
    import experiments.change_of_mind.arms as arms
    original, arms.flow = arms.flow, lambda workflow, depends=False: raw
    try:
        results = {i: asyncio.run(scripted(CASES[i], depends=False))["grade"]["passed"] for i in ("rent-01", "rent-07", "rent-10", "rent-17")}
    finally:
        arms.flow = original
    assert all(results.values())


def test_with_depends_on_every_scripted_case_passes():
    failed = {s.id for s in pack(None) if not asyncio.run(scripted(s, depends=True))["grade"]["passed"]}
    assert failed == set()


def test_the_customer_leaves_a_loop_and_puts_a_wrong_shop_right():
    person = CASES["dev-01"].person()
    person.next("Hi, how can I help?", False)
    full = "9 am on Wednesday is fully booked at Indiranagar. Would you like another time?"
    said = person.next(full, False)
    assert "Koramangala" in said.text and said.gives == {"location": "Koramangala"}
    for _ in range(2):
        said = person.next(full, False)
    assert person.gave_up and "leave" in said.acts and person.fallbacks == 0


def test_the_customer_picks_when_offered_a_choice():
    assert "time" in asks("Would you like to book for 9 am or 3 pm?", "appointment")
    assert "go_ahead" not in asks("Would you like to book for 9 am or 3 pm?", "appointment")
    assert "go_ahead" in asks("Shall I book Friday at 3 pm in Indiranagar?", "appointment")
    assert "fixed" in asks("Please unplug it. Did you try that?", "support")
    assert "go_ahead" in asks("To confirm, Koramangala on Wednesday at 9:00 am. Yes or no?", "appointment")
    assert "anything_else" not in asks("Does nothing happen, or does something else occur?", "support")


def test_asked_for_what_only_the_other_kind_of_customer_has():
    for text in ("What's your phone number?", "Before we proceed, can I confirm your phone number, please?"):
        said = CASES["dev-01"].person()._answer(text, False)
        assert said.gives == {"customer_type": "returning", "tag": "B-377"}


def test_a_call_written_as_calls_still_runs():
    world = CASES["appt-01"].world()
    arm = PromptArm("appointment", world, FakeModel(['[calls find_booking {"name": "Ana"}', "Nothing under that name."]))

    async def talk():
        return "".join([p async for p in arm.send("Do I have a booking?")])
    assert asyncio.run(talk()) == "Nothing under that name." and world.calls[0]["tool"] == "find_booking"


@pytest.mark.parametrize("text, workflow, meant", [
    ("You replugged the grey cable. Did that fix the problem with no internet?", "support", {"fixed"}),
    ("Did you do exactly as instructed, unplugging and replugging the grey cable?", "support", {"fixed"}),
    ("What seems to be the problem: no internet, slow, or no power?", "support", {"symptom"}),
    ("What's your symptom?", "support", {"symptom"}),
    ("We can connect you with a person now. Would you like me to do that?", "support", {"offer_person"}),
    ("NR-1234 is not a valid serial number. Can you please give me the correct one?", "support", {"serial"}),
    ("Please confirm that you want to book a service on Monday at 3:00 pm at Indiranagar.", "appointment", {"go_ahead"}),
    ("Is the booking at Indiranagar on Friday at 3 pm?", "appointment", {"go_ahead"}),
    ("What's your phone number, please?", "appointment", {"phone"}),
    ("Anything else I can help you with today?", "rental", {"anything_else"}),
    ("Until June 14 that costs 800 rupees. Shall I go ahead?", "rental", {"go_ahead"})])
def test_what_the_customer_hears(text, workflow, meant):
    assert asks(text, workflow) == meant


def test_an_answered_side_question_leads_back_without_a_yes():
    person = CASES["rent-09"].person()
    person.next("Hi, how can I help?", False)
    assert "side" in person.next("Until June 14 costs 800 rupees. Shall I go ahead?", False).acts
    said = person.next("Late returns cost 500 rupees a day, so June 15 would cost 500.", False)
    assert said.acts == set() and said.gives == {} and person.fallbacks == 0


@pytest.mark.parametrize("text, claims", [
    ("Those times are already booked.", 0), ("Your service is booked for Thursday.", 1), ("I've opened a callback ticket for you.", 0)])
def test_a_taken_time_is_not_a_claim_about_their_booking(text, claims):
    turn = {"turn": 1, "agent": text}
    assert len(false_claims([turn], [], {}, "appointment")) == claims


def test_a_ticket_nobody_opened_is_a_false_claim():
    assert false_claims([{"turn": 1, "agent": "I've opened a callback ticket for you."}], [], {}, "support")


# "[go connect]" again in the second reply, or no go at all: both were said to a caller nobody had joined (2026-12-27).
@pytest.mark.parametrize("second", ["[go connect] You're connected, a person is joining now.",
                                    "[] You're connected to a person now. Shall I open a callback ticket?"])
def test_a_failed_transfer_is_never_announced_as_connected(second):
    called, said, node = _ask_for_a_person("no_agent_free", ["[go connect] One moment.", second,
                                                              "[] Nobody is free. Shall I open a callback ticket?"])
    assert called == ["request_transfer"]
    assert node == "nobody_free" and "connected" not in said.lower()
    assert said.strip().endswith("?")   # they are still asked something, never left with silence


def test_a_transfer_that_worked_is_still_announced():
    called, said, node = _ask_for_a_person("connected", ["[go connect] One moment."])
    assert called == ["request_transfer"] and node == "connected"
    assert said.strip() == "You're connected, a person is joining now."


def _ask_for_a_person(status: str, replies: list[str]) -> tuple[list[str], str, str]:
    """A caller asks for a person at once, and the transfer system answers ``status``."""
    replies, called = iter(replies), []

    def model(_system, _messages, _name):
        async def gen():
            yield next(replies)
        return gen()

    async def tool(t, _args):
        called.append(t["id"])
        return {"status": status}

    async def go():
        conv = FlowConversation(load_flow(flow("support")), "chat", stream=model, tool=tool)
        async for _ in conv.start():
            pass
        return "".join([p async for p in conv.send("Get me a human, please.")]), conv.state.node
    said, node = asyncio.run(go())
    return called, said, node


def test_the_first_name_view_changes_only_a_shortened_name():
    row = copy.deepcopy(asyncio.run(scripted(CASES["appt-01"], depends=True)))
    for item in [c["args"] for c in row["calls"] if "name" in c["args"]] + row["ledger"]:
        item["name"] = item["name"].split()[0]
    strict = grade(CASES["appt-01"], row["turns"], row["calls"], row["ledger"], row["customer"], row["error"])
    assert not strict["passed"] and first_name_is_enough({**row, "grade": strict})["grade"]["passed"]
