"""A code step's value the flow marks confirm is read back to the caller before the call moves on; one it does not
mark is settled at once (2026-12-14: an email is checked for a company domain by code, and only
a business address is read back)."""

import asyncio

from duet.flows.conversation import FlowConversation
from duet.flows.flow_config import load_flow

CHECK = ("e = (values.get('email_heard') or '').strip().lower()\n"
         "result = {'email': e if not e.endswith('@mail.example') else ''}\n")


def _flow(confirm: bool) -> dict:
    return {
        "id": "readback_after_code", "name": "Read back after code", "global_prompt": "You take an email.",
        "start_node_id": "ask", "tools": [], "knowledge_bases": [], "knowledge_base_ids": [], "channels": ["voice"],
        "variables": [
            {"id": "email_heard", "description": "The caller's email.", "type": "text", "question": "Your email?",
             "confirm": False},
            {"id": "work_email", "description": "The checked email.", "type": "text", "question": "Your email again?",
             "confirm": confirm, "confirm_question": "That's {value}, right?"},
        ],
        "nodes": [
            {"id": "ask", "type": "conversation", "name": "Ask", "instruction": {"type": "prompt", "text": "Ask."},
             "collects": ["email_heard"], "edges": [{"to": "check", "condition": {
                 "type": "equation", "match": "all", "rules": [["email_heard", "exists"]]}}]},
            {"id": "check", "type": "code", "name": "Check", "code": CHECK, "response_variables": {"work_email": "email"},
             "else_edge": {"to": "readback"}},
            {"id": "readback", "type": "conversation", "name": "Read back",
             "instruction": {"type": "prompt", "text": "Read the email back."}, "collects": ["work_email"],
             "edges": [{"to": "done", "condition": {"type": "equation", "match": "all",
                                                    "rules": [["work_email", "exists"]]}}]},
            {"id": "done", "type": "end", "name": "Done", "say": "Thanks.", "say_type": "line"},
        ],
    }


def _run(confirm: bool, replies: list[str], caller: list[str]) -> FlowConversation:
    def model(system, messages, m):
        reply = replies.pop(0) if replies else "[] Okay."

        async def gen():
            yield reply
        return gen()

    async def said(pieces):
        return "".join([p async for p in pieces])

    conv = FlowConversation(load_flow(_flow(confirm)), "voice", stream=model)
    asyncio.run(said(conv.start()))
    for text in caller:
        asyncio.run(said(conv.send(text)))
    return conv


def test_a_code_value_marked_confirm_waits_for_the_read_back():
    conv = _run(True, ["[] Your email?", "[set email_heard=sam@acme.example; go check] One moment.",
                       "[] That's s a m at acme dot example, right?"], ["sam@acme.example"])
    st = conv.state
    assert st.node == "readback" and not st.ended
    assert st.vars["work_email"].value == "sam@acme.example" and st.settled("work_email") is None

    conv = _run(True, ["[] Your email?", "[set email_heard=sam@acme.example; go check] One moment.",
                       "[] That's s a m at acme dot example, right?", "[confirm work_email; go done] Thanks."],
                ["sam@acme.example", "Yes, that's right"])
    assert conv.state.ended == "done"


def test_a_code_value_not_marked_confirm_is_settled_at_once():
    conv = _run(False, ["[] Your email?", "[set email_heard=sam@acme.example; go check] One moment."], ["sam@acme.example"])
    assert conv.state.ended == "done"
