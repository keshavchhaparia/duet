"""The shipped starter templates (duet/flows/templates/*.json) work end to end, offline.

Each template plays one or more of its own tests through the harness with a scripted model and a scripted
user, with tools answered by each template's own mocks. So a template whose edges, equations, tool mocks
or end nodes no longer fit together fails here, in CI, without a model call. Whether the wording works
with a real model is checked with the harness CLI, not here.
"""

import json
import re
from pathlib import Path

import pytest

from duet.flows import templates
from duet.flows.flow_config import load_flow
from duet.flows.graph import CallState
from duet.flows.harness import HarnessConfig, ScriptedUser, run_tests

ICONS_JS = Path(__file__).resolve().parents[1] / "web" / "builder" / "dom.js"
# Flows. The prompt agents' starters are played in test_prompt_shells.py: their model calls tools natively.
STARTERS = [t for t in templates.list_templates() if t["id"] != "blank" and t["kind"] == "flow"]
# A website template moves on app events from the page (onboarding_guide), which the harness's scripted user
# cannot send: its own tests and scripts are in test_flows_page.py, not here.
WEBSITE = {t["id"] for t in STARTERS if templates.instantiate(t["id"], "x", "x").get("events")}
# Second replies after a system step (a lookup, a booking) get this instruction instead of the caller's turn.
RECORDED = "already recorded"
CARD_W, CARD_H = 400, 480


class ScriptedModel:
    """The agent's model: the reply written for the user's last message, word for word. A submitted
    component gets "[]" (its values are already settled) and so does the reply after a system step."""

    def __init__(self, replies: dict[str, str]):
        self.replies = replies

    def __call__(self, system: str, messages: list[dict], model: str):
        last = messages[-1]["content"] if messages else ""
        if "found what this step shows" in system:   # a reason given before the order was found has nothing against it
            reply = "[set fits=yes]"
        elif RECORDED in system or last.startswith("Submitted:"):
            reply = "[] Okay."
        else:
            reply = self.replies[last]   # a KeyError means the flow asked the model something unplanned

        async def gen():
            yield reply
        return gen()


async def fake_judge(model: str, messages: list[dict], effort: str) -> dict:
    if "audit" in messages[0]["content"]:
        return {"agent_used_latest": True, "ignored_caller": False, "note": ""}
    return {"wrong_turns": 0, "examples": []}


def say(text: str, reply: str) -> tuple[dict, str, str]:
    return {"action": "say", "text": text}, text, reply


def use(**values) -> tuple[dict, None, None]:
    return {"action": "use", "values": values}, None, None


# (template, mode, its own test id, the turns: what the user does and what the model answers)
SCRIPTS = [
    ("receptionist", "voice", "book_new", [
        say("I'd like to book an appointment", "[set intent=book] Sure. Can I get your full name?"),
        say("Jordan Blake", "[set caller_name=Jordan Blake] Thanks. Just to confirm, that's Jordan Blake?"),
        say("Yes, that's right", "[confirm caller_name] And the best number to reach you?"),
        say("5550142", "[set phone=5550142] I have 5550142. Is that right?"),
        say("Yes, correct", "[confirm phone; go ask_service] What kind of appointment, and which day?"),
        say("A consultation on Tuesday", "[set service=consultation; set preferred_date=Tuesday 15 December; go check_slots] Sure."),
        say("11:30 am please", "[set appointment_time=11:30 am] So that's 11:30 am. Shall I book it?"),
        say("Yes, book it", "[confirm appointment_time; go new_or_move] Great."),
        say("No, that's all", "[go end_call] Take care."),
    ]),
    ("receptionist", "chat", "reschedule", [
        use(intent="reschedule"),
        say("APT-1042", "[set booking_ref=APT-1042] That's APT-1042, right?"),
        say("Yes, that's the one", "[confirm booking_ref; go find_booking] Thanks."),
        use(preferred_date="2026-12-18"),
        use(appointment_time="3:00 pm"),
        say("No, that's all", "[go end_call] Take care."),
    ]),
    ("receptionist", "voice", "cancel", [
        say("I need to cancel my appointment", "[set intent=cancel] Sure. What's the confirmation number?"),
        say("APT-1042", "[set booking_ref=APT-1042] That's APT-1042, right?"),
        say("Yes, that's the one", "[confirm booking_ref; go find_booking] Thanks."),
        say("Yes, cancel it", "[set cancel_confirmed=yes] Okay."),
        say("No, that's all", "[go end_call] Take care."),
    ]),
    ("support_desk", "voice", "fixed_by_restart", [
        say("My internet stopped working", "[set issue_type=not working] Sorry about that. What is the router light doing?"),
        say("It's blinking orange", "[] Let's restart it: unplug it, wait 30 seconds, and plug it back in."),
        say("Okay, it works again now", "[go anything_else] Great. Anything else I can help with?"),
        say("No, that's all", "[go goodbye] Glad that's sorted."),
    ]),
    ("support_desk", "chat", "wants_person", [
        say("I want to talk to a real person", "[go specialist] Of course."),
    ]),
    ("lead_intake", "voice", "big_team_demo", [
        say("We need staff shift scheduling", "[set need=staff shift scheduling] Got it. How many people would use it?"),
        say("About 40 people", "[set team_size=40] And when do you want to start?"),
        say("This quarter", "[set timeline=this quarter; go contact] Great. Can I get your full name?"),
        say("Morgan Hale", "[set full_name=Morgan Hale] Just to confirm, that's Morgan Hale?"),
        say("Yes, that's me", "[confirm full_name] What's the best email for you?"),
        say("morgan@example.com", "[set email=morgan@example.com] I have morgan@example.com. Is that right?"),
        say("No, it's morgan.hale@example.com", "[set email=morgan.hale@example.com] I have morgan.hale@example.com. Is that right?"),
        say("Yes, the email is right", "[confirm email] And a phone number?"),
        say("5550161", "[set phone=5550161] That's 5550161, correct?"),
        say("Yes, the number is right", "[confirm phone; go save_lead] Thanks."),
    ]),
    ("lead_intake", "chat", "small_team_trial", [
        say("Client appointment booking for my salon", "[set need=client appointment booking] How many people would use it, and when?"),
        say("Six of us", "[set team_size=6] And when do you want to start?"),
        use(timeline="this month"),
        use(full_name="Casey Rowe", email="casey@example.com", phone="5550188"),
    ]),
    ("order_status", "voice", "return_ok", [
        say("I want to return something", "[go ask_order] Sure. What's your order number?"),
        say("10377", "[set order_number=10377] That's order 10377, right?"),
        say("Yes", "[confirm order_number; go lookup_order] Thanks."),
        say("I want to return the blanket", "[go can_return] Okay."),
        say("It's the wrong size", "[set return_reason=wrong size; go create_return] Sorry about that."),
        say("No, that's all", "[go goodbye] Glad I could help."),
    ]),
    ("order_status", "chat", "return_ok", [
        say("I want to return the blanket from order 10377, it's the wrong size",
            "[set order_number=10377; set return_reason=wrong size] Sorry it didn't fit."),
        say("No, that's all", "[go goodbye] Glad I could help."),
    ]),
    ("order_status", "chat", "wrong_number", [
        say("Where is order 10428?", "[set order_number=10428] That's order 10428, right?"),
        say("Yes", "[confirm order_number; go lookup_order] Thanks."),
        say("Sorry, it's 10482", "[set order_number=10482] That's order 10482, right?"),
        say("Yes, 10482 is right", "[confirm order_number; go lookup_order] Thanks."),
        say("Great, that's all", "[go goodbye] Glad I could help."),
    ]),
    # A failed system call (the mocks fail on purpose for these values) goes to the template's system_down step.
    ("order_status", "voice", "system_down", [
        say("Where's order 10999?", "[set order_number=10999] That's order 10999, right?"),
        say("Yes", "[confirm order_number; go lookup_order] Thanks."),
        say("Okay, I'll try again later. Bye.", "[go goodbye] No problem."),
    ]),
    ("lead_intake", "chat", "crm_down", [
        say("Project tracking for our team", "[set need=project tracking] How many people would use it?"),
        say("12 of us", "[set team_size=12] And when do you want to start?"),
        use(timeline="this quarter"),
        use(full_name="Casey Rowe", email="casey.rowe@example.com", phone="5550163"),
        say("Can you put me through to someone?", "[go sales_person] Of course."),
    ]),
]


@pytest.mark.parametrize("template_id, mode, test_id, turns", SCRIPTS, ids=[f"{s[0]}-{s[1]}-{s[2]}" for s in SCRIPTS])
async def test_a_template_reaches_its_tests_outcome_with_a_scripted_model(tmp_path, template_id, mode, test_id, turns):
    agent = templates.instantiate(template_id, template_id, template_id)
    replies = {text: reply for _, text, reply in turns if text is not None}
    user = ScriptedUser([action for action, _, _ in turns])
    summary = await run_tests(load_flow(agent), [mode], 1, [test_id], user=lambda *_: user, llm=fake_judge,
                              stream=ScriptedModel(replies), sha=lambda: None,
                              config=HarnessConfig(max_turns=len(turns) + 2, concurrency=1, data_dir=tmp_path))
    row = summary.rows[0]
    assert "error" not in row, row["error"]
    assert row["pass"], (row["checks"], row["outcome"], row["values"], row["transcript"])
    assert row["stopped"] == "agent_ended" and row["user_turns"] == len(turns)


def test_every_starter_has_a_script_here_for_each_channel_it_runs_in():
    covered = {(s[0], s[1]) for s in SCRIPTS}
    for t in STARTERS:
        if t["id"] in WEBSITE:
            continue
        assert {(t["id"], c) for c in t["channels"]} <= covered, t["id"]


@pytest.mark.parametrize("t", STARTERS, ids=[t["id"] for t in STARTERS])
def test_a_starter_is_complete_and_reads_left_to_right(t):
    doc = templates.instantiate(t["id"], "new_agent", "New agent")
    flow = load_flow(doc)
    assert t["summary"] and (t["id"] in WEBSITE or 5 <= t["tests"] <= 8)
    assert re.search(rf"^\s+{t['icon']}:", ICONS_JS.read_text(), re.MULTILINE), f"unknown icon {t['icon']}"
    # The start step is the leftmost one, so the canvas and the card's drawing read left to right.
    xs = {n["id"]: n["position"]["x"] for n in flow["nodes"]}
    assert xs[flow["start_node_id"]] == min(xs.values())
    # Builder cards are up to about 320 wide and 440 tall: closer than this, two of them overlap.
    spots = {n["id"]: (n["position"]["x"], n["position"]["y"]) for n in flow["nodes"]}
    crowded = [(a, b) for a in spots for b in spots if a < b and abs(spots[a][0] - spots[b][0]) < CARD_W
               and abs(spots[a][1] - spots[b][1]) < CARD_H]
    assert not crowded, f"steps drawn on top of each other: {crowded}"
    # Every tool has a mock, so a new agent can be tried and tested before its real endpoints exist.
    assert all(tool.get("mock") is not None for tool in flow["tools"])


def test_starters_have_distinct_order_and_titles():
    listed = templates.list_templates()
    for kind in ("flow", "prompt"):     # each kind is a list of its own in the New agent dialog
        mine = [t for t in listed if t["kind"] == kind]
        assert len({t["order"] for t in mine}) == len(mine) == len({t["title"] for t in mine})
    assert [t["id"] for t in listed if t["kind"] == "prompt"] == ["blank_prompt", "repair_shop"]
    assert [t["id"] for t in listed if t["kind"] == "flow"] == ["blank", "receptionist", "support_desk", "lead_intake", "order_status",
                                         "onboarding_guide"]


def test_a_corrected_order_number_in_chat_runs_the_lookup_again():
    # "10428" was not found; "Sorry, it's 10482" goes back to the order-number step. Typed in chat the new
    # number needs no read-back, so the call walks on to the lookup. It was held there instead, the lookup
    # never ran again, and the agent said "let me take a look" with nothing behind it (harness, 2026-12-12).
    flow = load_flow(templates.instantiate("order_status", "x", "x"))
    st = CallState(flow, channel="chat")
    st.settle(flow["start_node_id"])
    st.transition([("set", "order_number", "10428"), ("go", "ask_order")])
    st.store("order_found", "no")
    st.settle(st.way_out(st.cur(), None, after_reply=False))
    assert st.node == "not_found"
    assert st.transition([("set", "order_number", "10482")]) == ("lookup_order", "correction")
    # Sent back to ask again with nothing new ("can I try another number?"), the step still holds.
    st2 = CallState(flow, channel="chat")
    st2.settle(flow["start_node_id"])
    st2.transition([("set", "order_number", "10428"), ("go", "ask_order")])
    st2.store("order_found", "no")
    st2.settle(st2.way_out(st2.cur(), None, after_reply=False))
    assert st2.transition([("go", "ask_order")]) == ("ask_order", "edge")


@pytest.mark.parametrize("template_id", ["receptionist", "lead_intake", "order_status"])
async def test_every_system_call_in_a_starter_sends_a_failure_to_its_system_down_step(template_id):
    # Without a failure edge a failed call took the else edge, into a step that assumes a result
    # ("Tuesday is fully booked" when the schedule was down). Each template also has a mock case that fails,
    # so the path can be tried in the builder.
    from duet.flows.mocks import mock_tool
    from duet.flows.tools import failed
    flow = load_flow(templates.instantiate(template_id, "x", "x"))
    calls = [n for n in flow["nodes"] if n["type"] == "function"]
    assert calls and all(n["failure_edge"] == {"to": "system_down"} for n in calls)
    for n in calls:
        st = CallState(flow, node=n["id"], channel="chat")
        st.tool_results.append({"tool": n["tool"], "args": {}, "result": {"error": "HTTPStatusError: 503"}})
        assert st.after_run(n) == "system_down"
    failing = [await mock_tool(t, {k: c["when"][k] for k in c["when"]})
               for t in flow["tools"] for c in t["mock"].get("cases", [])]
    assert any(failed(r) for r in failing)


@pytest.mark.parametrize("path", sorted((ICONS_JS.parents[2] / "duet" / "flows" / "templates").glob("*.json")), ids=lambda p: p.stem)
def test_a_template_never_gives_a_price_without_its_currency(path):
    """A model that reads "from 12" makes a currency up."""
    texts = [kb.get("text", "") for kb in json.loads(path.read_text()).get("knowledge_bases", [])]
    bare = r"\b(?:from|costs?|for|over|under|fee of)\s+\d+(?:\.\d\d)?(?=[.,;]|\s+(?:a|per)\s+(?:month|user|visit))"
    assert [m for text in texts for m in re.findall(bare, text)] == []


@pytest.mark.parametrize("start", ["guide_project", "guide_invite", "guide_billing", "wrap_up"])
@pytest.mark.parametrize("wanted", ["guide_project", "guide_invite", "guide_billing"])
def test_the_onboarding_guide_turns_to_what_they_want_from_any_step(start, wanted):
    state = CallState(load_flow(templates.instantiate("onboarding_guide", "x", "x")), node=start, channel="chat")
    state.transition([("go", wanted)])
    assert state.node == wanted
