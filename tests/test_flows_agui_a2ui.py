"""Flow components as A2UI 1.0 surfaces (duet/flows/a2ui.py), one test per component type, and user
actions back to the values FlowConversation.submit takes."""

import pytest

from duet.flows import a2ui
from duet.flows.components import Screen
from duet.flows.conversation import FlowConversation
from duet.flows.flow_config import load_flow, resolve

KNOWN = {"Text", "Button", "Row", "Column", "Card", "ChoicePicker", "DateTimeInput", "TextField"}


def item(type_, **over) -> dict:
    """A component the way CallRun.show_components emits it."""
    base = {"id": "c", "type": type_, "node": "step", "options": None, "fields": [], "title": "", "text": "", "url": ""}
    return {**base, **over}


def field(id_, type_="text", options=None) -> dict:
    return {"id": id_, "label": f"the {id_} (model-facing)", "type": type_, "options": options}


def components(it: dict, chosen: dict | None = None) -> dict[str, dict]:
    ops = a2ui.operations(it, chosen)
    return {c["id"]: c for c in ops[1]["updateComponents"]["components"]}


def data_model(it: dict, chosen: dict | None = None) -> dict:
    return a2ui.operations(it, chosen)[2]["updateDataModel"]


def check_tree(comps: dict[str, dict]) -> None:
    """Every surface: a root, only basic catalog components, every child reference resolves, every
    component reachable from the root exactly once."""
    assert "root" in comps
    assert {c["component"] for c in comps.values()} <= KNOWN
    seen = []

    def walk(cid):
        seen.append(cid)
        c = comps[cid]
        for child in c.get("children", []) + ([c["child"]] if "child" in c else []):
            walk(child)
    walk("root")
    assert sorted(seen) == sorted(comps)


def answer(action: dict, shown: list[dict]) -> tuple[dict, dict]:
    """An action checked against what the conversation showed (a2ui.answer over a components.Screen)."""
    return a2ui.answer(action, Screen(shown))


def action(it: dict, button_id: str, context: dict | None = None) -> dict:
    """The A2UI action the renderer sends for a button, its bindings resolved to ``context``."""
    button = components(it)[button_id]
    return {"name": button["action"]["event"]["name"], "surfaceId": a2ui.surface_id(it), "sourceComponentId": button_id,
            "timestamp": "2026-12-12T10:00:00Z", "context": context or button["action"]["event"]["context"]}


# ---- the envelope ---------------------------------------------------------------------------------

def test_a_surface_is_three_a2ui_1_0_messages_on_the_basic_catalog():
    it = item("card", title="Hours", text="9 to 5")
    ops = a2ui.operations(it)
    assert [op["version"] for op in ops] == ["1.0"] * 3
    assert ops[0] == {"version": "1.0", "createSurface": {"surfaceId": "step.c", "catalogId": a2ui.CATALOG_ID}}
    assert ops[1]["updateComponents"]["surfaceId"] == ops[2]["updateDataModel"]["surfaceId"] == "step.c"
    assert ops[2]["updateDataModel"]["path"] == a2ui.VALUES


def test_activity_follows_the_agui_a2ui_middleware_convention():
    it = item("card", title="Hours")
    act = a2ui.activity(it)
    assert act["activity_type"] == "a2ui-surface" and act["message_id"] == "a2ui-surface-step.c"
    # the middleware reads a2ui_operations; view is what our own pages draw
    assert list(act["content"]) == ["a2ui_operations", "view"] and act["content"]["view"]["kind"] == "card"
    assert a2ui.activity(it, {"x": "1"})["content"]["answered"] == {"x": "1"}


# ---- one test per component type --------------------------------------------------------------------

def test_buttons_one_button_per_option_each_submitting_its_option():
    it = item("buttons", options=["cleaning", "checkup"], fields=[field("visit_type", "enum", ["cleaning", "checkup"])],
              title="Type of visit")
    comps = components(it)
    check_tree(comps)
    assert comps["title"]["text"] == "**Type of visit**"
    assert comps["options"] == {"id": "options", "component": "Row", "children": ["option_0", "option_1"]}
    assert comps["option_0"]["action"] == {"event": {"name": "submit", "context": {"visit_type": "cleaning"}}}
    assert comps["option_0_label"]["text"] == "Cleaning"          # shown capitalised, sent as is
    assert {c["variant"] for c in comps.values() if c["component"] == "Button"} == {"default"}


def test_buttons_answered_marks_the_choice():
    it = item("buttons", options=["cleaning", "checkup"], fields=[field("visit_type", "enum", ["cleaning", "checkup"])])
    comps = components(it, {"visit_type": "Cleaning"})
    check_tree(comps)
    assert comps["option_0"]["variant"] == "primary" and comps["option_1"]["variant"] == "default"
    assert comps["chosen"]["text"] == "You chose: Cleaning" and comps["chosen"]["variant"] == "caption"


def test_date_is_a_date_input_bound_to_the_value_and_a_choose_button():
    it = item("date", fields=[field("visit_date")], title="Pick a day")
    comps = components(it)
    check_tree(comps)
    picker = comps["picker"]
    assert picker["component"] == "DateTimeInput" and picker["enableDate"] is True
    assert picker["value"] == {"@path": "/values/visit_date"} and picker["label"] == "Visit date"
    choose = comps["choose"]
    assert choose["variant"] == "primary"
    assert choose["action"]["event"]["context"] == {"visit_date": {"@path": "/values/visit_date"}}
    assert choose["@checks"][0]["condition"] == {"@call": "required", "args": {"value": {"@path": "/values/visit_date"}}}
    assert data_model(it)["value"] == {"visit_date": ""}
    assert data_model(it, {"visit_date": "2026-12-14"})["value"] == {"visit_date": "2026-12-14"}


def test_form_has_a_text_field_or_chips_per_field_and_one_submit():
    it = item("form", fields=[field("phone"), field("party_size", "number"), field("insurance", "enum", ["none", "basic"]),
                              field("returning", "boolean")], title="Your details")
    comps = components(it)
    check_tree(comps)
    assert comps["root"]["children"] == ["title", "field_phone", "field_party_size", "field_insurance", "field_returning", "send"]
    assert comps["field_phone"]["component"] == "TextField" and comps["field_phone"]["variant"] == "shortText"
    assert comps["field_phone"]["label"] == "Phone"                 # the variable's name, not its model-facing description
    assert comps["field_party_size"]["variant"] == "number"
    chips = comps["field_insurance"]
    assert chips["component"] == "ChoicePicker" and chips["variant"] == "mutuallyExclusive" and chips["displayStyle"] == "chips"
    assert chips["options"] == [{"label": "None", "value": "none"}, {"label": "Basic", "value": "basic"}]
    assert [o["value"] for o in comps["field_returning"]["options"]] == ["yes", "no"]
    send = comps["send"]
    assert send["action"]["event"]["context"] == {f: {"@path": f"/values/{f}"} for f in ("phone", "party_size", "insurance", "returning")}
    assert len(send["@checks"]) == 4                                # disabled until every field has a value
    assert data_model(it)["value"] == {"phone": "", "party_size": "", "insurance": [], "returning": []}


def test_card_is_a_card_with_a_bold_title_and_its_text():
    it = item("card", title="Your booking", text="Cleaning on Monday")
    comps = components(it)
    check_tree(comps)
    assert comps["root"] == {"id": "root", "component": "Card", "child": "content"}
    assert comps["content"]["children"] == ["title", "body"]
    assert comps["body"]["text"] == "Cleaning on Monday"


def test_link_opens_web_addresses_only():
    it = item("link", title="Clinic hours", url="https://example.com/visit")
    comps = components(it)
    check_tree(comps)
    assert comps["open"]["action"] == {"functionCall": {"@call": "openUrl", "args": {"url": "https://example.com/visit"}}}
    assert comps["address"]["text"] == "https://example.com/visit"
    unsafe = components(item("link", title="Click", url="javascript:alert(1)"))
    check_tree(unsafe)
    assert "open" not in unsafe and "address" not in unsafe


def test_text_from_the_agent_or_caller_cannot_become_markup():
    comps = components(item("card", title="[x](javascript:alert(1))", text="# not a heading **nor bold**"))
    assert comps["title"]["text"] == "**\\[x\\]\\(javascript:alert\\(1\\)\\)**"
    assert comps["body"]["text"] == "\\# not a heading \\*\\*nor bold\\*\\*"


# ---- user actions back to values ----------------------------------------------------------------------

def test_answer_from_a_tap_a_date_and_a_form():
    buttons = item("buttons", options=["cleaning"], fields=[field("visit_type", "enum", ["cleaning"])])
    assert answer(action(buttons, "option_0"), [buttons]) == (buttons, {"visit_type": "cleaning"})
    date = item("date", id="d", fields=[field("visit_date")])
    assert answer(action(date, "choose", {"visit_date": "2026-12-14"}), [date])[1] == {"visit_date": "2026-12-14"}
    form = item("form", id="f", fields=[field("phone"), field("insurance", "enum", ["none", "basic"])])
    got = answer(action(form, "send", {"phone": " 4155550142 ", "insurance": ["basic"]}), [form])[1]
    assert got == {"phone": "4155550142", "insurance": "basic"}   # trimmed; the chips' list made one value


@pytest.mark.parametrize("change, error", [
    ({"name": "other"}, a2ui.ActionError),
    ({"surfaceId": "step.unknown"}, a2ui.ActionError),
    ({"context": {"booking_id": "X"}}, a2ui.ActionError),
    ({"context": {}}, a2ui.ActionError),
    ({"context": {"visit_type": ""}}, a2ui.ActionError),
])
def test_answer_refuses_what_the_surface_does_not_ask(change, error):
    buttons = item("buttons", options=["cleaning"], fields=[field("visit_type", "enum", ["cleaning"])])
    with pytest.raises(error):
        answer({**action(buttons, "option_0"), **change}, [buttons])


def test_answer_refuses_an_answered_closed_or_display_only_component():
    buttons = item("buttons", options=["cleaning"], fields=[field("visit_type", "enum", ["cleaning"])])
    with pytest.raises(a2ui.AlreadyAnswered):
        answer(action(buttons, "option_0"), [{**buttons, "chosen": {"visit_type": "cleaning"}}])
    with pytest.raises(a2ui.AlreadyAnswered):
        answer(action(buttons, "option_0"), [{**buttons, "closed": True}])
    card = item("card", title="x")
    with pytest.raises(a2ui.ActionError):
        answer({"name": "submit", "surfaceId": "step.c", "context": {"x": "1"}}, [card])


async def test_round_trip_form_action_to_submit_to_values():
    """The dental agent's new-patient form, as the engine emits it: mapped, filled in, sent back, and
    settled by FlowConversation.submit."""
    agent = load_flow(resolve("bright_smile_dental_mm"))
    shown = []
    replies = iter(["[] Thanks, you're all set with those."])

    def model(system, messages, name):
        async def gen():
            yield next(replies)
        return gen()

    conv = FlowConversation(agent, "chat", stream=model, on_event=lambda e: shown.extend(e.get("items", [])))
    conv.state.settle("new_patient")
    conv.run.show_components()
    form = next(c for c in shown if c["type"] == "form")
    comps = components(form)
    assert {comps["field_phone"]["component"], comps["field_insurance"]["component"]} == {"TextField"}

    sent = action(form, "send", {"phone": "4155550142", "insurance": "Delta Dental"})
    _, values = answer(sent, shown)
    said = "".join([piece async for piece in conv.submit(values)])
    assert said
    assert conv.state.values()["phone"] == "4155550142"
    assert conv.state.values()["insurance"] == "Delta Dental"


# ---- how a form reads (2026-12-13: a one-choice form drew one chip, a Submit button and "Flaps\.") --------

def test_a_form_asking_one_choice_is_one_tap_buttons():
    form = item("form", title="What are you looking for?", fields=[field("looking_for", "enum", ["flaps", "pet door"])])
    comps = components(form)
    buttons = [c for c in comps.values() if c["component"] == "Button"]
    assert [b["action"]["event"]["context"] for b in buttons] == [{"looking_for": "flaps"}, {"looking_for": "pet door"}]
    assert "send" not in comps and not any(c["component"] == "ChoicePicker" for c in comps.values())
    check_tree(comps)


def test_a_yes_or_no_form_is_two_buttons():
    comps = components(item("form", title="Insured?", fields=[field("insured", "boolean")]))
    assert sorted(c["text"] for c in comps.values() if c["id"].endswith("_label")) == ["No", "Yes"]


def test_chip_labels_are_plain_text_and_a_lone_field_takes_the_title():
    two = item("form", title="Details", fields=[field("plan", "enum", ["basic.", "plus"]), field("phone")])
    comps = components(two)
    assert [o["label"] for o in comps["field_plan"]["options"]] == ["Basic.", "Plus"]   # not "Basic\\."
    one = components(item("form", title="Your phone number", fields=[field("phone")]))
    assert one["field_phone"]["label"] == "Your phone number" and "title" not in one
    check_tree(one)


def test_each_surface_says_how_it_is_drawn_so_pages_can_style_it():
    choice = {"id": "visit_type", "label": "Visit", "type": "enum", "options": ["Cleaning", "Check-up"]}
    text = {"id": "name", "label": "Name", "type": "text", "options": []}
    item = {"id": "c", "node": "n", "seq": 0, "options": None, "title": "", "text": "", "url": ""}
    one = a2ui.activity({**item, "type": "form", "fields": [choice], "title": "Why?"})["content"]["view"]
    assert one["kind"] == "buttons" and one["options"][1] == {"value": "Check-up", "label": "Check-up"}
    form = a2ui.activity({**item, "type": "form", "fields": [choice, text]})["content"]["view"]
    assert form["kind"] == "form" and [f["name"] for f in form["fields"]] == ["Visit type", "Name"]
    assert form["fields"][0]["options"][0]["value"] == "Cleaning" and form["fields"][1]["options"] == []
    assert a2ui.activity({**item, "type": "link", "fields": [], "url": "javascript:alert(1)"})["content"]["view"]["url"] == ""
    seen = a2ui.activity({**item, "type": "buttons", "fields": [choice], "options": ["a"], "closed": True})["content"]["view"]
    assert seen["closed"] and seen["surface"] == "n.c" and seen["chosen"] is None
