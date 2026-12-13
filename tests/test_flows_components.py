"""Components end to end in the engine and every shell's shared record (duet/flows/components.py): what a
submission may set, inputs one at a time, answered or closed when the conversation moves on, a step entered
again showing them afresh, the saved conversation keeping all of it, and the agent checks around them."""

import copy

import pytest

from duet.flows import a2ui
from duet.flows.assistant.lint import lint
from duet.flows.components import AlreadyAnswered, ComponentError, Screen, check_values
from duet.flows.conversation import FlowConversation
from duet.flows.flow_config import load_flow, resolve, validate, with_defaults
from duet.flows.graph import DONE, components_text

def NO_MODEL(system, messages, name):   # these tests move the conversation themselves
    raise AssertionError("no model call expected")


AGENT = "bright_smile_dental_mm"   # ask_visit: visit buttons, then day buttons; day_full: another day


def field(id_, type_="text", options=None):
    return {"id": id_, "label": id_.replace("_", " "), "type": type_, "options": options}


def item(type_, fields, options=None, **over):
    return {"id": "c", "type": type_, "node": "step", "seq": 0, "options": options, "fields": fields,
            "title": "", "text": "", "url": "", **over}


# ---- what a submission may set ------------------------------------------------------------------------

def test_values_are_returned_as_the_component_offers_them():
    buttons = item("buttons", [field("visit_type", "enum", ["cleaning", "checkup"])], ["Cleaning", "Check-up"])
    assert check_values(buttons, {"visit_type": "check up"}, 500) == {"visit_type": "Check-up"}
    date = item("date", [field("day")])
    assert check_values(date, {"day": "2026-12-14T00:00:00Z"}, 500) == {"day": "2026-12-14"}
    form = item("form", [field("age", "number"), field("insured", "boolean"), field("plan", "enum", ["basic", "plus"])])
    got = check_values(form, {"age": " 1,200 ", "insured": "Yes", "plan": ["PLUS"]}, 500)
    assert got == {"age": "1,200", "insured": "true", "plan": "plus"}


@pytest.mark.parametrize("values, why", [
    ({"visit_type": "root canal"}, "pick one of the choices"),
    ({"visit_type": ""}, "required"),
    ({"visit_type": "x" * 501}, "too long"),
    ({"booking_id": "1"}, "does not ask for booking_id"),
    ({}, "nothing was sent"),
])
def test_buttons_refuse_what_they_do_not_offer(values, why):
    buttons = item("buttons", [field("visit_type")], ["cleaning"])
    with pytest.raises(ComponentError, match=why):
        check_values(buttons, values, 500)


@pytest.mark.parametrize("values, why", [
    ({"day": "next week"}, "must be a date"),
])
def test_a_date_must_be_a_date(values, why):
    with pytest.raises(ComponentError, match=why):
        check_values(item("date", [field("day")]), values, 500)


@pytest.mark.parametrize("values, why", [
    ({"age": "old", "insured": "yes"}, "must be a number"),
    ({"age": "nan", "insured": "yes"}, "must be a number"),
    ({"age": "4", "insured": "maybe"}, "yes or no"),
    ({"age": "4"}, "insured is required"),          # a form is sent whole
])
def test_a_form_checks_each_field(values, why):
    form = item("form", [field("age", "number"), field("insured", "boolean")])
    with pytest.raises(ComponentError, match=why):
        check_values(form, values, 500)


def test_a_screen_takes_one_answer_per_item_and_none_after_it_closed():
    screen = Screen(max_chars=500)
    one = item("buttons", [field("visit_type")], ["cleaning"])
    screen.follow({"type": "components", "items": [one]})
    [shown] = screen.open()
    assert screen.answer(shown, {"visit_type": "Cleaning"}) == {"visit_type": "cleaning"}
    with pytest.raises(AlreadyAnswered):
        screen.answer(shown, {"visit_type": "cleaning"})
    other = item("buttons", [field("day")], ["Monday"], id="d")
    screen.follow({"type": "components", "items": [other]})
    changed = screen.follow({"type": "components_done", "items": [{"id": "d", "node": "step", "seq": 0, "closed": True}]})
    assert [c["id"] for c in changed] == ["d"] and screen.open() == []
    with pytest.raises(ComponentError, match="nothing on screen asks for day"):
        screen.answer_fields({"day": "Monday"})


# ---- the engine: one at a time, answered, closed, shown afresh ------------------------------------------

def chat(**flow_over) -> tuple[FlowConversation, list[dict]]:
    agent = load_flow(resolve(AGENT))
    agent.update(flow_over)
    events = []
    return FlowConversation(agent, "chat", stream=NO_MODEL, on_event=events.append), events


def settle(conv, **values):
    for k, v in values.items():
        conv.state.vars[k].value, conv.state.vars[k].status = v, DONE


def shown(events, kind="components"):
    return [(c["node"], c["id"], c.get("seq", 0), c.get("values") or c.get("closed"))
            for e in events if e["type"] == kind for c in e["items"]]


def test_a_step_shows_its_inputs_one_at_a_time_and_tells_the_model_what_comes_next():
    conv, events = chat()
    conv.state.settle("ask_visit", walk=False)
    conv.run.show_components()
    assert shown(events) == [("ask_visit", "visit", 0, None)]
    prompt = components_text(conv.state)
    assert "not on screen yet" in prompt and conv.state.flow["rules"]["components_chat"] in prompt
    settle(conv, visit_type="cleaning")   # answered in words
    conv.run.show_components()
    assert shown(events, "components_done") == [("ask_visit", "visit", 0, {"visit_type": "cleaning"})]
    assert shown(events)[-1] == ("ask_visit", "day", 0, None)
    assert "not on screen yet" not in components_text(conv.state)


def test_all_inputs_at_once_when_the_agent_says_so():
    conv, events = chat(component_inputs={"one_at_a_time": False, "max_chars": 500})
    conv.state.settle("ask_visit", walk=False)
    conv.run.show_components()
    assert [s[1] for s in shown(events)] == ["visit", "day"]


def test_leaving_a_step_closes_its_open_input_and_coming_back_shows_it_afresh():
    conv, events = chat()
    conv.state.settle("ask_visit", walk=False)
    conv.run.show_components()
    conv.state.enter("clinic_faq")
    conv.run.show_components()
    assert shown(events, "components_done") == [("ask_visit", "visit", 0, True)]
    conv.state.enter("ask_visit")
    conv.run.show_components()
    assert shown(events)[-1] == ("ask_visit", "visit", 1, None)
    # Each visit's surface is its own, so the closed one stays drawn as it ended.
    first, again = (a2ui.surface_id({"node": "ask_visit", "id": "visit", "seq": s}) for s in (0, 1))
    assert first != again


def test_an_aside_keeps_the_step_open_and_coming_back_shows_nothing_twice():
    conv, events = chat()
    conv.state.settle("ask_visit", walk=False)
    conv.run.show_components()
    conv.state.back.append("ask_visit")   # a question answered mid-step, as a global node does it
    conv.state.enter("clinic_faq")
    conv.run.show_components()
    assert shown(events, "components_done") == []
    conv.state.enter(conv.state.back.pop())
    conv.run.show_components()
    assert [s for s in shown(events) if s[0] == "ask_visit"] == [("ask_visit", "visit", 0, None)]


def test_an_aside_that_leaves_by_its_own_way_closes_the_step_it_interrupted():
    conv, events = chat()
    conv.state.settle("ask_visit", walk=False)
    conv.run.show_components()
    conv.state.back.append("ask_visit")
    conv.state.enter("clinic_faq")
    conv.run.show_components()
    conv.state.enter("new_patient")   # the aside moved on elsewhere; "back" still names ask_visit
    conv.run.show_components()
    assert ("ask_visit", "visit", 0, True) in shown(events, "components_done")


def test_the_end_of_the_conversation_closes_what_is_open():
    conv, events = chat()
    conv.state.settle("ask_visit", walk=False)
    conv.run.show_components()
    conv.run.settle_components(ended=True)
    assert shown(events, "components_done") == [("ask_visit", "visit", 0, True)]


def test_a_step_that_asks_to_change_a_settled_detail_shows_its_input_until_it_changes():
    """day_full: the day asked for is full, so its buttons ask for another one. The day is already settled
    when the step begins; the buttons are answered only once it changes."""
    conv, events = chat()
    settle(conv, visit_type="cleaning", preferred_day="Tuesday")
    conv.state.settle("day_full", walk=False)
    conv.run.show_components()
    assert shown(events) == [("day_full", "day", 0, None)]
    conv.run.show_components()
    assert shown(events, "components_done") == []        # still Tuesday: still open
    settle(conv, preferred_day="Thursday")
    conv.run.show_components()
    assert shown(events, "components_done") == [("day_full", "day", 0, {"preferred_day": "Thursday"})]


async def test_a_tapped_new_day_re_routes_and_a_second_full_day_shows_the_buttons_again():
    """Tapping another day in "that day is full" moves the call on as typing it does (the tap settles it
    before the turn, so the turn's own notes see no change); a second full day shows the buttons afresh."""
    agent = load_flow(resolve(AGENT))
    events, replies = [], iter(["[] Let me look at Thursday.", "Thursday is full too. Which other day works?"])

    def model(system, messages, name):
        async def gen():
            yield next(replies)
        return gen()

    async def always_full(tool, args):
        return {"day": args.get("day"), "note": "fully booked"}

    conv = FlowConversation(agent, "chat", stream=model, tool=always_full, on_event=events.append)
    settle(conv, caller_name="Maria Gonzalez", patient_found="yes", visit_type="filling", preferred_day="Friday")
    conv.state.settle("ask_visit", walk=False)   # the step that collects the day, as the call walked it
    conv.state.settle("day_full", walk=False)
    conv.run.show_components()
    said = "".join([p async for p in conv.submit({"preferred_day": "Thursday"})])
    assert said and conv.state.node == "day_full"
    tools = [e["args"]["day"] for e in events if e["type"] == "tool"]
    assert tools == ["Thursday"]                       # the tapped day was checked, as a typed one would be
    assert shown(events)[-1] == ("day_full", "day", 1, None)
    assert ("day_full", "day", 0, {"preferred_day": "Thursday"}) in shown(events, "components_done")


def test_a_saved_conversation_keeps_what_is_open():
    conv, events = chat()
    settle(conv, visit_type="cleaning", preferred_day="Tuesday")
    conv.state.settle("day_full", walk=False)
    conv.run.show_components()
    saved = copy.deepcopy(conv.snapshot())
    back = FlowConversation.restore(conv.agent, saved, stream=NO_MODEL, on_event=events.append)
    settle(back, preferred_day="Friday")
    back.run.show_components()
    assert shown(events, "components_done") == [("day_full", "day", 0, {"preferred_day": "Friday"})]
    old = {k: v for k, v in saved.items() if k not in ("open_inputs", "reshown", "entered_with")}
    FlowConversation.restore(conv.agent, old, stream=NO_MODEL)   # a conversation saved before these existed


# ---- the agent checks around components ---------------------------------------------------------------

def dental() -> dict:
    import json
    return json.loads(resolve(AGENT).read_text())


def node(agent, nid):
    return next(n for n in agent["nodes"] if n["id"] == nid)


@pytest.mark.parametrize("change, error", [
    (lambda a: node(a, "ask_visit")["components"][1].update(fills=["visit_type"]), "more than one component fills visit_type"),
    (lambda a: node(a, "ask_visit")["components"][0].update(fills=["visit_type", "preferred_day"]), "a buttons fills one variable"),
    (lambda a: node(a, "ask_visit")["components"][0].update(options=[]), "options must be a non-empty list"),
    (lambda a: a.update(component_inputs={"one_at_a_time": "yes", "max_chars": 500}), "one_at_a_time must be true or false"),
    (lambda a: a.update(component_inputs={"one_at_a_time": True, "max_chars": 0}), "max_chars must be a whole number"),
])
def test_the_validator_refuses_components_that_cannot_work(change, error):
    agent = dental()
    change(agent)
    assert any(error in e for e in validate(with_defaults(agent)))


def test_lint_flags_inputs_out_of_step_with_what_the_step_collects():
    agent = dental()
    node(agent, "ask_visit")["collects"] = ["preferred_day", "visit_type"]
    found = lint(agent)
    assert any("shows its inputs in a different order" in f for f in found)
    assert not any("different order" in f for f in lint(dental()))


# ---- the builder's preview, and Pilot's -----------------------------------------------------------------

def test_the_preview_draws_a_step_as_a_chat_would_and_says_what_reads_badly():
    agent = load_flow(resolve(AGENT))
    [times] = a2ui.preview(agent, "offer_time")
    assert times["item"]["options"] == a2ui.SAMPLE_CHOICES and "{{available_slots}}" in times["notes"][0]
    visit, day = a2ui.preview(agent, "ask_visit")
    assert visit["notes"] == [] and visit["activity"]["content"][a2ui.OPERATIONS_KEY]
    raw = dental()
    next(v for v in raw["variables"] if v["id"] == "visit_type")["options"] = ["cleaning. checkup"]
    one = a2ui.preview(with_defaults(raw), "ask_visit")[0]
    assert one["notes"] == ["It offers only one choice."]
    assert any("offers visit_type, which has one option" in f for f in lint(raw))
    assert a2ui.preview(agent, "no_such_step") == []
