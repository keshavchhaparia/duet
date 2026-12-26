"""What the agent says just before a system step runs (2026-12-26). A personal email was spelled back as if
accepted, and only then did the check reject it; and a transfer line the model had already said was said twice.

The model's replies are scripted, as in test_flows_engine_gaps.py."""

import pytest

from duet.flows.graph import spoken, system_prompt
from tests.test_flows_engine_gaps import _flow, _run

CHECK = "result = {'kind': 'personal' if 'webmail' in (values.get('email') or '') else 'business'}"


def _checked(**over) -> dict:
    """The email step now leads to a code step that accepts or rejects the address."""
    flow = _flow(**over)
    ask, *rest = flow["nodes"]
    flow["variables"].append({"id": "kind", "description": "Set by code.", "type": "text", "confirm": False})
    flow["nodes"] = [
        {**ask, "else_edge": {"to": "check"}},
        {"id": "check", "type": "code", "name": "Check email", "code": CHECK, "response_variables": {"kind": "kind"},
         "edges": [{"to": "rejected", "condition": {"type": "equation", "match": "all",
                                                    "rules": [["kind", "==", "personal"]]}}],
         "else_edge": {"to": "ask_transfer"}},
        {"id": "rejected", "type": "conversation", "name": "Rejected",
         "instruction": {"type": "static_text", "text": "I need a company address."}},
        *rest,
    ]
    return flow


def _after(reply: str, events: list | None = None, **over) -> str:
    _, said = _run(_checked(**over), ["[] Hi. What's your email?", f"[set email=sam@webmail.example; go check] {reply}"],
                   ["It's sam at webmail dot example"], events)
    return said[0]


@pytest.mark.parametrize("read_back", [
    "Just to confirm, that's sam@webmail.example.",
    "That's s – a – m – at – w – e – b – m – a – i – l – dot – e – x – a – m – p – l – e.",
    "Got it, s-a-m, at, w-e-b-m-a-i-l, dot, e-x-a-m-p-l-e.",
])
def test_a_detail_is_not_said_back_before_the_step_that_checks_it(read_back):
    events: list = []
    said = _after(read_back, events, safety_nets={"hold_words_before_fixed_line": False})
    assert said.strip() == "I need a company address."
    assert "unchecked_detail_dropped" in str(events)


def test_a_plain_reaction_before_the_check_is_still_said():
    said = _after("Thanks for that.", safety_nets={"hold_words_before_fixed_line": False})
    assert said.startswith("Thanks for that.") and said.strip().endswith("I need a company address.")


def test_the_net_can_be_turned_off():
    said = _after("That's sam@webmail.example.",
                  safety_nets={"hold_words_before_fixed_line": False, "drop_unchecked_detail": False})
    assert "sam@webmail.example" in said


def test_the_model_is_told_not_to_repeat_a_detail_before_a_system_step():
    conv, _ = _run(_checked(), ["[] Hi. What's your email?"], [])
    assert "Never repeat, spell out or read back the detail" in system_prompt(conv.state)


def _with_lookup_before_transfer() -> dict:
    flow = _flow()
    flow["nodes"][1]["edges"][0]["to"] = "route"
    flow["variables"].append({"id": "team", "description": "Set by code.", "type": "text", "confirm": False})
    flow["nodes"].insert(2, {"id": "route", "type": "code", "name": "Route", "code": "result = {'team': 'a'}",
                             "response_variables": {"team": "team"}, "edges": [], "else_edge": {"to": "sales"}})
    flow["safety_nets"] = {"hold_words_before_fixed_line": False}
    return flow


@pytest.mark.parametrize("reply, heard", [("Connecting you now.", "Connecting you now."),
                                          ("Of course.", "Of course. Connecting you now.")])
def test_a_transfer_line_the_model_already_said_is_not_said_twice(reply, heard):
    conv, said = _run(_with_lookup_before_transfer(),
                      ["[] Hi. What's your email?", "[set email=sam@acme.example; go ask_transfer] Shall I put you through?",
                       f"[set ok_transfer=yes; go route] {reply}"], ["sam@acme.example", "Yes"])
    assert conv.state.ended == "sales" and said[-1].strip() == heard


def test_a_spelled_out_email_is_recognised_between_dashes_or_commas():
    assert spoken("jo@example.com", "j – o – at – e – x – a – m – p – l – e – dot – com")
    assert spoken("jo@example.com", "j, o, at, example, dot, com")
    assert not spoken("jo@example.com", "j – o – at – example – dot – org")
