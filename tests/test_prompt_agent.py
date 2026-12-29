"""A prompt agent's replies (duet/flows/prompt_turn.py, prompt_conversation.py): what code guarantees while the model
decides. The model is a script; no network."""

import asyncio
import copy
import json

import pytest

from duet.flows import agents
from duet.flows.model import ModelFailed
from duet.flows.prompt_turn import Call
from duet.flows.tool_runs import merged

SHOP = {
    "kind": "prompt", "id": "fix_shop", "name": "Fix shop", "prompt": "You answer for a repair shop.",
    "channels": ["voice", "chat"],
    "tools": [
        {"id": "find_slots", "description": "Free repair slots on a day.", "url": "https://shop.example/slots",
         "parameters": {"day": "the day", "service": "what for (optional)"}, "response_variables": {"slots": "times"}},
        {"id": "book_repair", "description": "Books a repair.", "url": "https://shop.example/book",
         "parameters": {"service": "what to repair", "day": "the day"}, "ask_first": True,
         "question": "Shall I book {{service}} for {{day}}?", "response_variables": {"booking_ref": "ref"}},
    ],
    "endings": [{"id": "end_call", "type": "end", "when": "they are done", "say": "Thanks. Goodbye."},
                {"id": "to_person", "type": "transfer", "when": "they want a person", "say": "Putting you through now.",
                 "destination": "+15550100"}],
    "details": [{"id": "phone_model", "description": "their phone"},
                {"id": "urgent", "description": "whether it is urgent", "type": "boolean"},
                {"id": "damage", "description": "what broke", "type": "enum", "options": ["screen", "battery"]}],
}
BOOK = {"service": "a new screen", "day": "Monday"}
ASKED = "Shall I book a new screen for Monday?"


def call(name, args=None, id=None):
    return Call(id or f"c_{name}", name, args if isinstance(args, str) else json.dumps(args or {}))


class Model:
    """Plays a script: each request takes the next list of words and calls. Keeps every request."""

    def __init__(self, *script):
        self.script, self.requests = list(script), []

    def __call__(self, request):
        self.requests.append(copy.deepcopy(request))
        items = self.script.pop(0)

        async def gen():
            for item in items:
                if isinstance(item, Exception):
                    raise item
                yield item
        return gen()


class Tools:
    def __init__(self, **replies):
        self.replies = {"find_slots": {"times": "10:00, 14:00"}, "book_repair": {"ref": "R-7"}, **replies}
        self.calls = []

    async def __call__(self, tool, args):
        self.calls.append((tool["id"], args))
        reply = self.replies[tool["id"]]
        if isinstance(reply, Exception):
            raise reply
        return reply


def talk(*script, agent=SHOP, channel="chat", tools=None, **kw):
    model, tools, events = Model(*script), tools or Tools(), []
    conv = agents.conversation(agents.load_agent(agent), channel, stream=model, tool=tools, on_event=events.append, **kw)
    return conv, model, tools, events


async def say(conv, text, **kw):
    return "".join([p async for p in conv.send(text, **kw)])


async def start(conv):
    return "".join([p async for p in conv.start()])


def outputs(request):
    """What each call returned, without the note that may follow it."""
    return [json.JSONDecoder().raw_decode(i["output"])[0] for i in request.input if i.get("type") == "function_call_output"]


# ---- plain talk ------------------------------------------------------------------------------------

async def test_the_first_message_is_said_word_for_word_with_no_model():
    conv, model, _, _ = talk(agent={**SHOP, "first_message": "Hi {{phone_model}} owner."}, values={"phone_model": "Pixel"})
    assert await start(conv) == "Hi Pixel owner."
    assert model.requests == [] and conv.messages == [{"role": "assistant", "content": "Hi Pixel owner."}]


async def test_with_no_first_message_the_person_speaks_first():
    conv, _, _, events = talk(["Hello."])
    assert await start(conv) == "" and conv.messages == []
    assert await say(conv, "Hi") == "Hello."
    assert [e["type"] for e in events].count("enter") == 1


async def test_the_prompt_stays_the_same_and_past_turns_are_sent_as_they_were():
    conv, model, _, _ = talk(["Let me look. ", call("find_slots", {"day": "Monday"})], ["Ten or two."],
                             [call("record_details", {"phone_model": "Pixel"})], ["Noted."])
    await say(conv, "Monday?")
    await say(conv, "It is a Pixel")
    first, last = model.requests[0], model.requests[-1]
    assert all(r.system == first.system and r.tools == first.tools for r in model.requests)
    for a, b in zip(model.requests, model.requests[1:]):
        history = [i for i in a.input if i.get("role") != "developer"]     # what is true only now goes last, and only once
        assert b.input[:len(history)] == history
    assert [i.get("type") or i["role"] for i in last.input] == [
        "user", "assistant", "function_call", "function_call_output", "assistant", "user", "function_call",
        "function_call_output"]


async def test_a_reply_with_nothing_in_it_becomes_the_fallback_line():
    conv, _, _, _ = talk([])
    assert await say(conv, "Hi") == conv.agent["fallback_line"]


# ---- tools ------------------------------------------------------------------------------------------

async def test_the_model_answers_from_a_tools_result_and_its_values_are_kept():
    conv, model, tools, events = talk(["One moment. ", call("find_slots", {"day": "Monday"})], ["Ten or two."])
    assert await say(conv, "Monday?") == "One moment. Ten or two."
    assert tools.calls == [("find_slots", {"day": "Monday"})]
    assert outputs(model.requests[1]) == [{"times": "10:00, 14:00"}]
    assert conv.state.values()["slots"] == "10:00, 14:00"
    assert next(e for e in events if e["type"] == "tool")["result"] == {"times": "10:00, 14:00"}


@pytest.mark.parametrize("bad, why", [
    (call("drop_tables", {}), "no tool called drop_tables"),
    (call("find_slots", {}), "'day' is missing"),
    (call("find_slots", {"day": "  "}), "'day' is missing"),
    (call("find_slots", {"day": "Monday", "shop": "north"}), "takes no 'shop'"),
    (call("find_slots", {"day": ["Monday"]}), "one plain value"),
    (call("find_slots", "{day: Monday"), "not a JSON object"),
    (call("find_slots", "[1]"), "not a JSON object"),
])
async def test_a_call_that_is_not_as_declared_is_not_sent(bad, why):
    conv, model, tools, _ = talk([bad], ["Which day?"])
    assert await say(conv, "Any slots?") == "Which day?"
    assert tools.calls == [] and why in outputs(model.requests[1])[0]["error"]


async def test_a_card_number_reaches_no_tool_and_is_not_kept_with_the_call():
    conv, model, tools, _ = talk([call("book_repair", {"service": "4111 1111 1111 1111", "day": "Monday"})], ["I can't take that."])
    await say(conv, "Book it")
    assert tools.calls == [] and "payment card" in outputs(model.requests[1])[0]["error"]
    assert "4111" not in json.dumps(conv.snapshot())


async def test_calls_made_together_run_together_and_the_same_call_twice_runs_once():
    running = []

    async def tool(t, args):
        running.append(args["day"])
        await asyncio.sleep(0)
        assert len(running) == 2       # both are out before either answers
        return {"times": args["day"]}

    conv, model, _, _ = talk([call("find_slots", {"day": "Mon"}, "a"), call("find_slots", {"day": "Tue"}, "b"),
                              call("find_slots", {"day": "Mon"}, "c")], ["Both are free."], tools=tool)
    await say(conv, "Mon or Tue?")
    assert [o["times"] for o in outputs(model.requests[1])] == ["Mon", "Tue", "Mon"]


async def test_a_tool_that_breaks_is_a_result_not_a_crash():
    conv, model, _, _ = talk([call("find_slots", {"day": "Monday"})], ["The calendar is down."],
                             tools=Tools(find_slots=RuntimeError("boom")))
    assert await say(conv, "Monday?") == "The calendar is down."
    assert "boom" in outputs(model.requests[1])[0]["error"] and "slots" not in conv.state.values()


async def test_tool_rounds_end_and_the_model_must_then_answer():
    again = [call("find_slots", {"day": "Monday"})]
    conv, model, tools, events = talk(again, again, [*again, "I could not find one."], agent={**SHOP, "tool_rounds": 2})
    assert await say(conv, "Monday?") == "I could not find one."
    assert [r.may_call for r in model.requests] == [True, True, False] and len(tools.calls) == 2
    assert "tool_limit" in [e["type"] for e in events]


async def test_a_change_is_sent_once_with_a_key():
    agent = copy.deepcopy(SHOP)
    agent["tools"][1].update(ask_first=False, changes=True)
    seen = []

    async def tool(t, args):
        seen.append(t["headers"].get("Idempotency-Key"))
        return {"ref": "R-7"}

    conv, model, _, _ = talk([call("book_repair", BOOK)], ["Booked."], [call("book_repair", BOOK)], ["Still booked."],
                             agent=agent, tools=tool)
    await say(conv, "Book it")
    await say(conv, "Did you book it?")
    assert len(seen) == 1 and seen[0]
    assert outputs(model.requests[-1])[-1] == {"ref": "R-7"}


# ---- a question first --------------------------------------------------------------------------------

async def test_ask_first_asks_with_the_same_arguments_and_sends_only_after_a_reply():
    conv, _, tools, _ = talk(["Good choice. ", call("book_repair", BOOK)], [call("book_repair", BOOK)], ["Booked, R-7."])
    assert await say(conv, "Book it") == f"Good choice. {ASKED}"
    assert tools.calls == []
    assert await say(conv, "Yes") == "Booked, R-7."
    assert [args for _, args in tools.calls] == [BOOK]


async def test_ask_first_a_second_try_in_the_same_reply_is_not_sent():
    # The question ends the reply, so the model cannot answer it itself.
    conv, model, tools, _ = talk([call("book_repair", BOOK, "a"), call("book_repair", BOOK, "b")])
    assert await say(conv, "Book it") == ASKED
    assert tools.calls == [] and len(model.requests) == 1


async def test_ask_first_other_arguments_are_a_new_question():
    conv, _, tools, _ = talk([call("book_repair", BOOK)], [call("book_repair", {**BOOK, "day": "Friday"})],
                             [call("book_repair", {**BOOK, "day": "Friday"})], ["Booked."])
    await say(conv, "Book it")
    assert await say(conv, "Yes, but Friday") == "Shall I book a new screen for Friday?"
    assert tools.calls == []
    await say(conv, "Yes")
    assert [a["day"] for _, a in tools.calls] == ["Friday"]


async def test_ask_first_the_models_own_question_is_not_asked_twice():
    conv, _, _, _ = talk(["Sure. ", "Shall I go ahead and book it? ", call("book_repair", BOOK)], ["Any day you like?"])
    assert await say(conv, "Book it") == f"Sure. {ASKED}"
    assert await say(conv, "Hm") == "Any day you like?"       # a question of its own is still said


async def test_ask_first_what_the_website_reports_is_not_an_answer():
    conv, _, tools, _ = talk([call("book_repair", BOOK)], [call("book_repair", BOOK)])
    await say(conv, "Book it")
    assert "".join([p async for p in conv.event("navigated")]) == ASKED
    assert tools.calls == []


async def test_ask_first_a_question_cut_off_does_not_count():
    conv, _, tools, _ = talk([call("book_repair", BOOK)], [call("book_repair", BOOK)])
    pieces = conv.send("Book it")
    await anext(pieces)
    conv.interrupted()
    await pieces.aclose()
    assert await say(conv, "Wait") == ASKED and tools.calls == []


async def test_ask_first_survives_a_snapshot():
    conv, _, tools, _ = talk([call("book_repair", BOOK)])
    await say(conv, "Book it")
    saved = json.loads(json.dumps(conv.snapshot()))
    model = Model([call("book_repair", BOOK)], ["Booked."])
    again = agents.restore(conv.agent, saved, stream=model, tool=tools)
    assert await say(again, "Yes") == "Booked." and len(tools.calls) == 1


# ---- endings --------------------------------------------------------------------------------------------

async def test_an_ending_says_its_line_and_ends():
    conv, _, _, events = talk(["Glad to help. ", call("end_call")])
    assert await say(conv, "That's all") == "Glad to help. Thanks. Goodbye."
    assert conv.ended == {"id": "end_call", "action": {"type": "end"}, "values": {}} == conv.turn.ended
    assert conv.state.node == "end_call" and conv.snapshot()["ended"] == "end_call"
    assert [e["type"] for e in events][-3:] == ["enter", "ended", "agent"]


async def test_a_transfer_is_announced_once_by_its_own_line():
    conv, _, _, _ = talk(["Of course. Connecting you now. ", call("to_person")])
    assert await say(conv, "A person please") == "Of course. Putting you through now."
    assert conv.ended["action"] == {"type": "transfer", "to": "+15550100"}


@pytest.mark.parametrize("claim", ["Connecting you now.", "I'll put you through to them now."])
async def test_a_transfer_only_announced_is_never_said(claim):
    conv, model, _, _ = talk([f"Sure. {claim}"], ["What do you need?"])
    assert await say(conv, "Hm") == "Sure. What do you need?"
    assert conv.ended is None and claim in model.requests[1].input[-1]["content"]


async def test_told_that_nothing_was_called_the_model_can_still_do_it():
    conv, _, _, _ = talk(["Connecting you now."], [call("to_person")])
    assert await say(conv, "A person") == "Putting you through now." and conv.ended["id"] == "to_person"


async def test_announcing_it_twice_leaves_a_line_not_silence():
    conv, _, _, _ = talk(["Connecting you now."], ["Transferring you now."])
    assert await say(conv, "A person") == conv.agent["rules"]["handoff_held"]


async def test_an_ending_waits_until_other_results_were_read():
    conv, model, _, _ = talk([call("find_slots", {"day": "Monday"}), call("end_call")], ["Ten or two."])
    assert await say(conv, "Monday, then bye") == "Ten or two."
    assert conv.ended is None and "read the other results" in outputs(model.requests[1])[1]["error"]


async def test_a_detail_noted_down_does_not_hold_an_ending_back():
    conv, _, _, _ = talk([call("record_details", {"phone_model": "Pixel"}), call("end_call")])
    await say(conv, "It's a Pixel, bye")
    assert conv.ended["values"] == {"phone_model": "Pixel"}


# ---- details ------------------------------------------------------------------------------------------------

async def test_details_said_with_the_reply_cost_no_second_request():
    conv, model, _, _ = talk(["Got it. ", call("record_details", {"phone_model": "Pixel", "urgent": True, "damage": "Screen"})])
    assert await say(conv, "Urgent, my Pixel's screen") == "Got it."
    assert len(model.requests) == 1
    assert conv.state.values() == {"phone_model": "Pixel", "urgent": "true", "damage": "screen"}


async def test_a_detail_it_cannot_have_is_refused_with_the_rest_kept():
    conv, model, _, _ = talk([call("record_details", {"phone_model": "Pixel", "damage": "hinge"})], ["Screen or battery?"])
    await say(conv, "The hinge")
    assert conv.state.values() == {"phone_model": "Pixel"} and "damage" in outputs(model.requests[1])[0]["error"]


# ---- cut off ------------------------------------------------------------------------------------------------

async def cut_when(conv, text, ready):
    """Start a reply and cancel it, as Pipecat does, once ``ready`` is set."""
    task = asyncio.create_task(say(conv, text))
    await ready.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    conv.interrupted()


async def test_cut_off_mid_reply_keeps_what_was_said():
    conv, model, _, events = talk(["We open at nine. ", "And on Sundays at ten. "], ["Yes."])
    pieces = conv.send("Hours?")
    assert await anext(pieces) == "We open at nine."
    conv.interrupted()
    conv.interrupted()          # told twice, kept once
    await pieces.aclose()
    assert conv.messages[-1] == {"role": "assistant", "content": "We open at nine."} and len(conv.messages) == 2
    await say(conv, "Mondays too?")
    assert model.requests[1].input[1] == {"role": "assistant", "content": "We open at nine."}


async def test_cut_off_during_a_lookup_the_model_reads_that_it_never_finished():
    ready = asyncio.Event()

    async def tool(t, args):
        ready.set()
        await asyncio.sleep(60)

    conv, model, _, _ = talk([call("find_slots", {"day": "Monday"})], ["Sorry, go on."], tools=tool)
    await cut_when(conv, "Monday?", ready)
    assert [m["role"] for m in conv.messages] == ["user"]           # not a word was said, so no empty message
    assert await say(conv, "Actually") == "Sorry, go on."
    assert "the person spoke" in outputs(model.requests[1])[0]["error"]


async def test_cut_off_during_a_change_it_finishes_and_is_read_next_time():
    ready, finish, done = asyncio.Event(), asyncio.Event(), []
    agent = copy.deepcopy(SHOP)
    agent["tools"][1].update(ask_first=False, changes=True)

    async def tool(t, args):
        ready.set()
        await finish.wait()
        done.append(args)
        return {"ref": "R-7"}

    conv, model, _, _ = talk([call("book_repair", BOOK)], ["It is booked, R-7."], agent=agent, tools=tool)
    await cut_when(conv, "Book it", ready)
    json.dumps(conv.snapshot())
    finish.set()
    await asyncio.sleep(0.01)
    assert done == [BOOK]
    assert await say(conv, "Hello?") == "It is booked, R-7."
    assert outputs(model.requests[1])[0]["pending"] is True
    assert "R-7" in model.requests[1].input[-1]["content"] and conv.state.values()["booking_ref"] == "R-7"


async def test_cut_off_while_the_closing_line_is_said_the_conversation_goes_on():
    conv, _, _, _ = talk([call("end_call")], ["Sure, what is it?"])
    pieces = conv.send("Bye")
    assert await anext(pieces) == "Thanks. Goodbye."
    conv.interrupted()
    await pieces.aclose()
    assert conv.ended is None and conv.state.node == "main"
    assert await say(conv, "Oh, one more thing") == "Sure, what is it?"


async def test_a_model_that_fails_midway_leaves_a_conversation_that_can_go_on():
    conv, model, tools, _ = talk([call("find_slots", {"day": "Monday"})], [RuntimeError("down")], ["Ten or two."])
    with pytest.raises(RuntimeError):
        await say(conv, "Monday?")
    conv.interrupted()
    assert await say(conv, "Hello?") == "Ten or two."
    assert outputs(model.requests[2]) == [{"times": "10:00, 14:00"}] and len(tools.calls) == 1


# ---- saved state ----------------------------------------------------------------------------------------------

async def test_a_restored_conversation_sends_the_very_same_request():
    script = [["Hello. "], ["Ten. ", call("record_details", {"phone_model": "Pixel"})]]
    conv, model, _, _ = talk(*script, ["Yes."], values={"damage": "screen"})
    await say(conv, "Hi")
    await say(conv, "When?")
    saved = json.loads(json.dumps(conv.snapshot()))
    other = Model(["Yes."])
    again = agents.restore(conv.agent, saved, stream=other, tool=Tools())
    await say(conv, "Sure?")
    await say(again, "Sure?")
    assert other.requests == model.requests[-1:]
    assert again.snapshot() == conv.snapshot()


async def test_messages_a_page_may_be_sent_hold_no_tool_results():
    conv, _, _, _ = talk([call("find_slots", {"day": "Monday"})], ["Ten."])
    await say(conv, "Monday?")
    assert conv.snapshot()["messages"] == [{"role": "user", "content": "Monday?"}, {"role": "assistant", "content": "Ten."}]


# ---- photos, the page, documents ------------------------------------------------------------------------------

async def test_only_the_latest_photos_stay_attached():
    conv, model, _, _ = talk(["Cracked."], ["Both."], agent={**SHOP, "photos_kept": 1})
    await say(conv, "This?", images=["data:image/png;base64,AA"])
    await say(conv, "And this", images=["data:image/png;base64,BB"])
    text = json.dumps(model.requests[1].input)
    assert "base64,AA" not in text and "base64,BB" in text and "An earlier photo was here" in text


async def test_the_page_is_the_last_thing_the_model_reads_and_it_can_point_at_it():
    page = {"path": "/repairs", "title": "Repairs", "elements": [{"ref": "e5", "role": "button", "name": "Book", "where": "main"}]}
    conv, model, _, events = talk(["It is the Book button. ", call("point_at", {"ref": "e5"})], [call("point_at", {"ref": "e9"})], ["Sorry."])
    conv.see(page)
    await say(conv, "Where?")
    assert model.requests[0].input[-1]["role"] == "developer" and "Book" in model.requests[0].input[-1]["content"]
    assert "Repairs" not in model.requests[0].system
    assert next(e for e in events if e["type"] == "page_action")["ref"] == "e5"
    await say(conv, "And?")
    assert "not on the page" in outputs(model.requests[2])[-1]["error"]
    assert sum("On the person's screen" in str(i.get("content")) for i in model.requests[-1].input) == 1


class Search:
    async def search(self, kb_id, query, k):
        return [{"content": f"About {query}", "similarity": 0.9}]


async def test_documents_go_in_whole_or_are_searched_every_turn():
    from duet.flows.kb_search import Knowledge
    agent = {**SHOP, "knowledge_bases": [{"id": "hours", "title": "Hours", "text": "Open nine to five."},
                                         {"id": "manual", "title": "Manual", "quarry_kb_id": "kb1"}]}
    conv, model, _, events = talk(["Nine."], ["Hold it."], agent=agent, knowledge=Knowledge(Search(), None, 3, 1000))
    await say(conv, "opening")
    await say(conv, "resetting")
    assert "Open nine to five." in model.requests[0].system
    tail = model.requests[1].input[-1]["content"]
    assert "About resetting" in tail and "About opening" not in tail and "Open nine to five." not in tail
    assert [e["outcome"] for e in events if e["type"] == "kb_lookup"] == ["used", "used"]


async def test_the_openai_request_and_what_is_read_from_its_stream():
    from types import SimpleNamespace as NS
    from duet.flows.prompt_turn import Request, responses_stream
    sent = {}

    class Reply:
        async def __aiter__(self):
            yield NS(type="response.output_text.delta", delta="Hi")
            yield NS(type="response.output_item.done", item=NS(type="message"))
            yield NS(type="response.function_call_arguments.delta", delta="{")
            yield NS(type="response.output_item.done", item=NS(type="function_call", call_id="c1", name="x", arguments="{}"))

        async def close(self):
            sent["closed"] = True

    async def create(**kw):
        sent.update(kw)
        return Reply()

    client = NS(responses=NS(create=create))
    stream = responses_stream(agents.load_agent(SHOP), "conv-1", client=client)
    got = [i async for i in stream(Request("sys", [{"role": "user", "content": "Hi"}], [{"name": "x"}], "gpt-4.1", may_call=False))]
    assert got == ["Hi", Call("c1", "x", "{}")] and sent["closed"]
    assert sent["tool_choice"] == "none" and sent["instructions"] == "sys" and sent["prompt_cache_key"] == "conv-1"


# ---- a turn no model answered ----------------------------------------------------------------------------

DOWN = ModelFailed("no reply", spoken=False)


async def test_a_lost_turn_leaves_no_trace_when_nothing_was_done():
    conv, model, tools, _ = talk(["Hi."], [call("find_slots", {"day": "Monday"})], [DOWN], ["Monday has 10:00."])
    await say(conv, "Hello")
    before = copy.deepcopy(conv.snapshot())
    with pytest.raises(ModelFailed):
        await say(conv, "Monday?")
    conv.rewind(before)
    assert conv.snapshot() == before
    assert await say(conv, "Monday?") == "Monday has 10:00."
    assert [i for i in model.requests[-1].input if i.get("type")] == []     # a look-up is simply done again


async def test_a_booking_that_went_out_before_the_model_failed_stays_booked():
    conv, model, tools, _ = talk([call("book_repair", BOOK)], [call("book_repair", BOOK)], [DOWN],
                                 [call("book_repair", BOOK)], ["It is booked."])
    await say(conv, "Book it")
    before = copy.deepcopy(conv.snapshot())
    with pytest.raises(ModelFailed):
        await say(conv, "Yes")
    conv.rewind(before)
    conv = agents.restore(agents.load_agent(SHOP), json.loads(json.dumps(conv.snapshot())), stream=model, tool=tools)
    assert conv.messages == before["messages"]
    assert await say(conv, "Yes") == "It is booked."
    assert conv.state.values()["booking_ref"] == "R-7"
    assert [t for t, _ in tools.calls] == ["book_repair"], "sent once, though the model asked for it again"
    first = model.requests[3].input
    assert first[-1]["role"] == "developer" and "R-7" in first[-1]["content"], "told before it says a word"
    assert first[-2] == {"role": "user", "content": "Yes"} and "Shall I book" in str(first)


async def test_two_lost_turns_in_a_row_keep_what_both_did():
    agent = {**SHOP, "tools": [{**SHOP["tools"][1], "ask_first": False, "changes": True}]}
    other = {**BOOK, "day": "Friday"}
    conv, model, tools, _ = talk([call("book_repair", BOOK)], [DOWN], [call("book_repair", other)], [DOWN], ["Both done."],
                                 agent=agent)
    await start(conv)
    for text in ("Book Monday", "And Friday"):
        before = copy.deepcopy(conv.snapshot())
        with pytest.raises(ModelFailed):
            await say(conv, text)
        conv.rewind(before)
    await say(conv, "Hello?")
    told = [i["content"] for i in model.requests[-1].input if i["role"] == "developer"]
    assert len(told) == 2 and "Monday" in told[0] and "Friday" in told[1] and len(tools.calls) == 2


async def test_a_failed_model_request_is_heard_of(monkeypatch):
    from duet.flows import prompt_turn
    told = {}
    monkeypatch.setattr(prompt_turn, "reply_client", lambda: None)
    monkeypatch.setattr(prompt_turn, "guarded_reply", lambda open_, model, options, on_event: told.update(hear=on_event) or Model(["Hi."])(None))
    events = []
    conv = agents.conversation(agents.load_agent(SHOP), "chat", on_event=events.append)
    await say(conv, "Hello")
    told["hear"]({"type": "model_failed", "model": "m", "error": "TimeoutError", "next": None})
    assert events[-1] == {"type": "model_failed", "node": "main", "model": "m", "error": "TimeoutError", "next": None}


# ---- what they really heard, and long conversations --------------------------------------------------------

async def test_a_question_cut_short_does_not_count_as_asked():
    conv, model, tools, _ = talk(["Sure. ", call("book_repair", BOOK)], [call("book_repair", BOOK)], ["Booked."])
    await say(conv, "Book it")
    conv.interrupted(heard="Sure. Shall I book")
    assert conv.messages[-1]["content"] == "Sure. Shall I book"
    assert await say(conv, "Yes yes") == ASKED and tools.calls == []
    texts = [i["content"] for i in model.requests[1].input if i.get("role") == "assistant"]
    assert " ".join(texts) == "Sure. Shall I book"


async def test_what_was_heard_changes_nothing_when_it_was_all_heard():
    conv, _, tools, _ = talk([call("book_repair", BOOK)], [call("book_repair", BOOK)], ["Booked."])
    conv.interrupted()                      # nothing being said: nothing to do
    await say(conv, "Book it")
    conv.interrupted(heard=ASKED)
    assert await say(conv, "Yes") == "Booked." and len(tools.calls) == 1


async def test_a_reply_nobody_heard_keeps_its_calls():
    conv, model, _, _ = talk(["Let me look. ", call("find_slots", {"day": "Monday"})], ["Ten."], ["Yes?"])
    await say(conv, "Monday?")
    conv.interrupted(heard="")
    assert [m["role"] for m in conv.messages] == ["user"]
    await say(conv, "Hello?")
    assert len(outputs(model.requests[-1])) == 1


async def test_only_the_latest_messages_are_sent_with_each_call_beside_its_result():
    n = 30
    script = [[f"Reply {i}. ", call("record_details", {"phone_model": "Pixel"}, id=f"c{i}")] for i in range(n)]
    conv, model, _, _ = talk(*script, agent={**SHOP, "messages_kept": 24})
    starts = []
    for i in range(n):
        await say(conv, f"Turn {i}")
        items = model.requests[-1].input
        said = [x for x in items if x.get("role") in ("user", "assistant")]
        assert len(said) <= 24 and said[-1]["content"] == f"Turn {i}"
        assert [x["call_id"] for x in items if x.get("type") == "function_call"] == [
            x["call_id"] for x in items if x.get("type") == "function_call_output"]
        starts.append(said[0]["content"])
    assert said[0]["role"] == "user" and said[0]["content"].startswith("(Earlier turns are not shown.")
    assert "Written down so far\n- their phone: Pixel" in items[-1]["content"]
    assert len(set(starts)) == 7, "the beginning changes now and then, not every turn, so it can be cached"


# ---- asking about something already done --------------------------------------------------------------------

BRAKES = {"service": "the brakes", "day": "Monday"}


@pytest.mark.parametrize("both", [[BOOK, BRAKES], [BRAKES, BOOK]], ids=["old first", "new first"])
async def test_a_finished_booking_is_not_asked_about_again_beside_a_new_one(both):
    """Seen live: after the first booking, asking for a second asked about the first once more."""
    again = [call("book_repair", args, id=f"again{i}") for i, args in enumerate(both)]
    refs = iter(["R-7", "R-8"])

    class Refs(Tools):
        async def __call__(self, tool, args):
            self.calls.append((tool["id"], args))
            return {"ref": next(refs)}
    conv, model, tools, _ = talk([call("book_repair", BOOK)], [call("book_repair", BOOK)], ["Booked."],
                                 again, again, again, ["Both are booked."], tools=Refs())
    await say(conv, "A new screen, Monday")
    assert await say(conv, "Yes") == "Booked."
    assert await say(conv, "The brakes too, same day?") == "Shall I book the brakes for Monday?"
    assert await say(conv, "Yes") == "Both are booked."
    assert [args for _, args in tools.calls] == [BOOK, BRAKES]
    assert {"ref": "R-7"} in outputs(model.requests[-1])[-2:], "it reads the saved result of the first"
    assert conv.state.values()["booking_ref"] == "R-8", "the first one's answer does not replace the second's"


async def test_a_finished_booking_asked_for_alone_is_answered_from_its_result_also_after_a_restore():
    conv, _, tools, _ = talk([call("book_repair", BOOK)], [call("book_repair", BOOK)], ["Booked."])
    await say(conv, "Book it")
    await say(conv, "Yes")
    model = Model([call("book_repair", BOOK)], ["It is booked already."])
    back = agents.restore(conv.agent, json.loads(json.dumps(conv.snapshot())), stream=model, tool=tools)
    assert await say(back, "Did it go through?") == "It is booked already." and len(tools.calls) == 1


async def test_a_booking_that_failed_is_asked_about_again():
    conv, _, tools, _ = talk([call("book_repair", BOOK)], [call("book_repair", BOOK)], ["It did not work."],
                             [call("book_repair", BRAKES)], [call("book_repair", BOOK)],
                             tools=Tools(book_repair={"error": "calendar down"}))
    await say(conv, "Book it")
    await say(conv, "Yes")
    await say(conv, "The brakes then")
    assert await say(conv, "No, the screen again") == ASKED and len(tools.calls) == 1


@pytest.mark.parametrize("both", [[BOOK, BRAKES], [BRAKES, BOOK]], ids=["agreed first", "new first"])
async def test_a_yes_sends_what_was_agreed_and_says_so_before_the_next_question(both):
    conv, _, tools, _ = talk([call("book_repair", BOOK)],
                             [call("book_repair", args, id=f"b{i}") for i, args in enumerate(both)],
                             ["The screen is booked. ", call("book_repair", BRAKES)], [call("book_repair", BRAKES)],
                             [call("book_repair", BRAKES)], ["Both done."])
    await say(conv, "A new screen, Monday")
    assert await say(conv, "Yes, and the brakes") == "The screen is booked. Shall I book the brakes for Monday?"
    assert [args for _, args in tools.calls] == [BOOK]
    assert await say(conv, "Yes") == "Both done." and [args for _, args in tools.calls] == [BOOK, BRAKES]


# ---- one question, and no ending that hides one -------------------------------------------------------------

async def test_the_model_is_told_where_it_reads_the_tool_that_the_question_is_asked_for_it():
    conv, model, _, _ = talk(["Hello."])
    await say(conv, "Hi")
    about = {t["name"]: t["description"] for t in model.requests[0].tools}
    assert "never ask" in about["book_repair"] and "as soon as" in about["book_repair"]
    assert about["find_slots"] == "Free repair slots on a day."


@pytest.mark.parametrize("ending, line", [("end_call", "Thanks. Goodbye."), ("to_person", "Putting you through now.")])
async def test_an_ending_beside_an_answered_question_is_held_once(ending, line):
    """Seen live: "Shall I book...?", "yes, thanks, bye", and a cheerful goodbye with nothing booked."""
    conv, model, tools, _ = talk([call("book_repair", BOOK)], [call(ending)], [call("book_repair", BOOK)], [call(ending, id="again")])
    await say(conv, "Book it")
    assert await say(conv, "Yes, thanks, bye") == line and [args for _, args in tools.calls] == [BOOK]
    assert ASKED in outputs(model.requests[2])[-1]["error"]


async def test_an_ending_they_meant_goes_ahead_also_after_a_restore():
    conv, _, tools, _ = talk([call("book_repair", BOOK)], ["We open at nine."])
    await say(conv, "Book it")
    await say(conv, "When do you open?")
    back = agents.restore(conv.agent, json.loads(json.dumps(conv.snapshot())),
                          stream=Model([call("end_call")], ["Nothing is booked. ", call("end_call", id="again")]))
    assert await say(back, "No, leave it, bye") == "Nothing is booked. Thanks. Goodbye." and tools.calls == []


async def test_a_booking_sent_in_a_lost_turn_is_not_called_undone():
    conv, _, _, _ = talk([call("book_repair", BOOK)], [call("book_repair", BOOK)], [DOWN], [call("end_call")])
    await say(conv, "Book it")
    before = copy.deepcopy(conv.snapshot())
    with pytest.raises(ModelFailed):
        await say(conv, "Yes")
    conv.rewind(before)
    assert await say(conv, "Bye") == "Thanks. Goodbye."


@pytest.mark.parametrize("reply", [{"ref": "R-7"}, {"error": "calendar down"}, {"error": "no answer", "unknown": True}])
async def test_nothing_is_said_about_a_request_that_went_out(reply):
    """It may have gone through, so "has not been done" could be false: the model has read what happened."""
    conv, _, _, _ = talk([call("book_repair", BOOK)], [call("book_repair", BOOK)], ["That is what I know."], [call("end_call")],
                         tools=Tools(book_repair=reply))
    await say(conv, "Book it")
    await say(conv, "Yes")
    assert await say(conv, "Bye") == "Thanks. Goodbye."


async def test_an_old_snapshot_without_questions_still_loads():
    conv, _, _, _ = talk(["Hello."])
    await say(conv, "Hi")
    saved = conv.snapshot()
    saved.pop("questions")
    back = agents.restore(conv.agent, saved, stream=Model([call("end_call")]))
    assert await say(back, "Bye") == "Thanks. Goodbye."


async def test_a_change_that_went_through_is_marked_done_so_the_next_request_holds_only_what_is_new():
    """Seen live, 2 of 3: after the puncture, "the brakes too" became one booking for both."""
    conv, model, _, _ = talk([call("find_slots", {"day": "Monday"})], [call("book_repair", BOOK)], [call("book_repair", BOOK)],
                             ["Booked."], [call("book_repair", BOOK)], ["Already done."])
    await say(conv, "Book it")
    await say(conv, "Yes")
    await say(conv, "Did it work?")
    read = [i["output"] for i in model.requests[-1].input if i.get("type") == "function_call_output"]
    assert ["only what is new" in r for r in read] == [False, False, True, True]     # look-up, question, booking, repeat


async def test_a_second_booking_is_checked_against_the_first_before_the_person_is_asked():
    """Seen live, 2 of 3: with the puncture booked, "the brakes too" was asked about and booked as both."""
    both = {"service": "a new screen and the brakes", "day": "Monday"}
    conv, model, tools, _ = talk([call("book_repair", BOOK)], [call("book_repair", BOOK)], ["Booked."],
                                 [call("book_repair", both)], [call("book_repair", BRAKES)], [call("book_repair", BRAKES)], ["Done."])
    await say(conv, "A new screen, Monday")
    await say(conv, "Yes")
    assert await say(conv, "The brakes too") == "Shall I book the brakes for Monday?"
    assert "a new screen" in outputs(model.requests[-1])[-1]["check"], "it reads what stands already"
    assert await say(conv, "Yes") == "Done." and [args for _, args in tools.calls] == [BOOK, BRAKES]


async def test_a_second_booking_the_model_stands_by_is_asked_about():
    """Checked once in a reply: whether two requests overlap is the model's judgement, not code's."""
    conv, _, tools, _ = talk([call("book_repair", BOOK)], [call("book_repair", BOOK)], ["Booked."],
                             [call("book_repair", BRAKES)], [call("book_repair", BRAKES)], [call("book_repair", BRAKES)], ["Done."])
    await say(conv, "A new screen, Monday")
    await say(conv, "Yes")
    assert await say(conv, "The brakes too") == "Shall I book the brakes for Monday?"
    assert await say(conv, "Yes") == "Done." and [args for _, args in tools.calls] == [BOOK, BRAKES]


async def test_as_a_turn_begins_and_after_a_lookup_the_model_is_reminded_not_to_ask_before_the_question_code_asks():
    """Seen live, 3 of 3: "Would you like the 9:30 slot?", yes, "Shall I book ... at 9:30?". And 4 of 10 at the start:
    "Just to confirm, you want to cancel?", yes, "Shall I cancel ...?", and the person had already left."""
    conv, model, _, _ = talk([call("find_slots", {"day": "Monday"})], [call("book_repair", BOOK)], ["Fine."])
    assert await say(conv, "A new screen, Monday, first slot") == ASKED
    reminder = model.requests[1].input[-1]
    assert reminder["role"] == "developer" and "book_repair" in reminder["content"]
    assert model.requests[0].input[-1] == reminder
    assert str(model.requests[1].input).count(reminder["content"]) == 1, "and never kept in the history"
    await say(conv, "Hm")
    assert reminder["content"] not in str(model.requests[2].input), "nor said while a question is open"


async def test_after_a_booking_nothing_urges_the_model_to_book():
    conv, model, _, _ = talk([call("book_repair", BOOK)], [call("book_repair", BOOK)], ["Booked."])
    await say(conv, "Book it")
    await say(conv, "Yes")
    assert [i["role"] for i in model.requests[-1].input if i.get("role") == "developer"] == []


async def test_a_change_that_failed_is_not_marked_done():
    conv, model, _, _ = talk([call("book_repair", BOOK)], [call("book_repair", BOOK)], ["It failed."],
                             tools=Tools(book_repair={"error": "calendar down"}))
    await say(conv, "Book it")
    await say(conv, "Yes")
    assert "only what is new" not in str(model.requests[-1].input)


async def test_a_request_with_other_details_waits_until_the_first_has_its_answer():
    """Nothing is asked or sent, and the person is not kept waiting in silence."""
    out, gate = asyncio.Event(), asyncio.Event()

    async def desk(tool, args):
        sent.append(args)
        out.set()
        await gate.wait()
        return {"ref": "R-7"}
    sent = []
    agent = {**SHOP, "tools": [{**SHOP["tools"][1], "ask_first": False, "changes": True}]}
    conv, model, _, _ = talk([call("book_repair", BOOK)], [call("book_repair", BRAKES)], ["I am still waiting for the first."],
                             agent=agent, tools=desk)
    booking = asyncio.ensure_future(say(conv, "Book it"))
    await out.wait()
    booking.cancel()
    await asyncio.gather(booking, return_exceptions=True)
    conv.interrupted()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("duet.flows.tool_runs.SETTLE_MS", 10)
        assert await say(conv, "And the brakes") == "I am still waiting for the first."
    assert sent == [BOOK] and "no answer yet" in outputs(model.requests[-1])[-1]["error"]
    gate.set()


async def test_a_booking_cut_off_by_a_killed_server_is_not_called_undone():
    """The saved chat still has the question open, and the log of what was sent says that it went out."""
    conv, _, _, _ = talk([call("book_repair", BOOK)], [call("book_repair", BOOK)], ["Booked."])
    log = []
    conv.keep_runs(log.append)
    await say(conv, "Book it")
    saved = copy.deepcopy(conv.snapshot())
    await say(conv, "Yes")
    assert [r["answered"] for r in log] == [False, True]
    saved["tool_runs"] = merged(saved["tool_runs"], log[:1])        # killed before the answer
    model = Model([call("end_call")])
    back = agents.restore(conv.agent, saved, stream=model)
    assert await say(back, "Bye") == "Thanks. Goodbye."
    assert "unknown" in str(model.requests[0].input)


# ---- what they answered, when it is not a yes ---------------------------------------------------------------

def answer(what, id="ans"):
    return call("their_answer", {"answer": what}, id=id)


async def test_a_question_in_between_is_answered_and_then_code_asks_again_so_one_yes_books():
    """Seen live: "anything vegan?" was answered with the model's own "shall I book it?", the yes to that did not count,
    and they were asked once more and left with nothing booked."""
    conv, model, tools, _ = talk([call("book_repair", BOOK)], ["We open at nine. Would you like me to book it?", answer("something_else")],
                                 [call("book_repair", BOOK)], ["Booked."])
    await say(conv, "Book it")
    assert await say(conv, "When do you open?") == f"We open at nine. {ASKED}"
    assert await say(conv, "Great, yes") == "Booked." and tools.calls == [("book_repair", BOOK)]


async def test_an_answer_noted_with_no_words_is_followed_by_the_words_and_then_the_question():
    conv, model, _, _ = talk([call("book_repair", BOOK)], [answer("something_else")], ["We open at nine."])
    await say(conv, "Book it")
    assert await say(conv, "When do you open?") == f"We open at nine. {ASKED}" and len(model.requests) == 3


async def test_the_question_waits_until_what_they_asked_was_looked_up():
    conv, _, _, _ = talk([call("book_repair", BOOK)], [answer("something_else"), call("find_slots", {"day": "Friday"})], ["Friday has ten."])
    await say(conv, "Book it")
    assert await say(conv, "What about Friday?") == f"Friday has ten. {ASKED}"


async def test_a_yes_with_a_question_beside_it_is_still_a_yes():
    conv, _, tools, _ = talk([call("book_repair", BOOK)], [answer("something_else"), call("book_repair", BOOK)], ["Booked. We open at nine."])
    await say(conv, "Book it")
    assert await say(conv, "Yes, and when do you open?") == "Booked. We open at nine." and len(tools.calls) == 1


async def test_new_details_beside_an_answer_are_the_ones_asked_about():
    conv, _, tools, _ = talk([call("book_repair", BOOK)], [answer("something_else"), call("book_repair", {**BOOK, "day": "Friday"})])
    await say(conv, "Book it")
    assert await say(conv, "Friday then") == "Shall I book a new screen for Friday?" and tools.calls == []


async def test_after_a_no_the_goodbye_ends_at_once_and_nothing_is_asked_again():
    conv, model, tools, _ = talk([call("book_repair", BOOK)], ["No problem.", answer("no")], [call("end_call")])
    await say(conv, "Book it")
    assert await say(conv, "No, leave it") == "No problem."
    assert await say(conv, "Bye") == "Thanks. Goodbye." and conv.ended and tools.calls == [] and len(model.requests) == 3


async def test_a_no_and_a_goodbye_in_one_breath():
    conv, _, _, _ = talk([call("book_repair", BOOK)], [call("end_call"), answer("no")])
    await say(conv, "Book it")
    assert await say(conv, "No, bye") == "Thanks. Goodbye." and conv.ended


async def test_they_can_ask_for_it_again_after_a_no():
    conv, _, tools, _ = talk([call("book_repair", BOOK)], ["Fine.", answer("no")], [call("book_repair", BOOK)],
                             [call("book_repair", BOOK)], ["Booked."])
    await say(conv, "Book it")
    await say(conv, "No")
    assert await say(conv, "Actually, do it") == ASKED and tools.calls == []
    assert await say(conv, "Yes") == "Booked."


async def test_the_model_is_told_how_to_note_the_answer_only_when_it_has_just_been_asked():
    conv, model, _, _ = talk([call("book_repair", BOOK)], ["Fine.", answer("no")], ["Hello."])
    for text in ("Book it", "No", "Hi"):
        await say(conv, text)
    told = [[i["content"] for i in r.input if i.get("role") == "developer"] for r in model.requests]
    assert ASKED in told[1][0] and "their_answer" in told[1][0] and "their_answer" not in str(told[0] + told[2])


async def test_an_agent_that_never_asks_first_has_no_such_tool():
    conv, model, _, _ = talk(["Hello."], agent={**SHOP, "tools": SHOP["tools"][:1]})
    await say(conv, "Hi")
    assert "their_answer" not in [t["name"] for t in model.requests[0].tools]


async def test_an_ending_held_once_happens_when_the_model_only_says_goodbye():
    """Seen live: held to check the open question, the model said "take care" and the call stayed open."""
    conv, _, _, _ = talk([call("book_repair", BOOK)], ["All right."], [call("end_call")], ["Nothing was booked."])
    for text in ("Book it", "Leave it"):
        await say(conv, text)
    assert await say(conv, "Bye") == "Nothing was booked. Thanks. Goodbye." and conv.ended


async def test_an_ending_held_once_does_not_happen_over_a_question():
    conv, _, _, _ = talk([call("book_repair", BOOK)], ["All right."], [call("end_call")], ["Did you want that booked?"])
    for text in ("Book it", "Hm"):
        await say(conv, text)
    assert await say(conv, "Bye") == "Did you want that booked?" and not conv.ended


# ---- fixed lines in the person's language ---------------------------------------------------------------------

SPANISH = {"their_language": "Spanish"}


async def test_the_question_is_asked_in_their_language_with_exactly_what_is_sent():
    conv, model, tools, _ = talk([call("book_repair", {**BOOK, **SPANISH})], ["¿Reservo {{service}} para {{day}}?"],
                                 [call("book_repair", {**BOOK, **SPANISH})], ["Reservado."], [call("end_call", SPANISH)], ["Gracias, adiós."])
    assert await say(conv, "Hola") == "¿Reservo a new screen para Monday?"
    assert "a new screen" not in str(model.requests[1].input), "only the line is translated, never what is sent"
    assert await say(conv, "sí") == "Reservado." and tools.calls == [("book_repair", BOOK)]
    assert await say(conv, "adiós") == "Gracias, adiós." and conv.ended


async def test_a_question_made_from_the_arguments_is_translated_too_and_only_once():
    plain_shop = {**SHOP, "tools": [SHOP["tools"][0], {**SHOP["tools"][1], "question": ""}]}
    line = "Reservar: servicio {{service}}, día {{day}}. ¿Sigo?"
    first = [call("book_repair", {**BOOK, "their_language": "Catalan"})]
    conv, model, _, _ = talk(first, [line], agent=plain_shop)
    assert await say(conv, "Hola") == "Reservar: servicio a new screen, día Monday. ¿Sigo?"
    again, model, _, _ = talk(first, agent=plain_shop)
    assert await say(again, "Hola") == "Reservar: servicio a new screen, día Monday. ¿Sigo?" and len(model.requests) == 1


@pytest.mark.parametrize("n, bad", list(enumerate(["¿Reservo para {{day}}?", "", "¿{{service}} {{day}} {{price}}?", RuntimeError("down")])))
async def test_a_translation_that_lost_a_detail_or_failed_is_not_used(n, bad):
    conv, _, _, _ = talk([call("book_repair", {**BOOK, "their_language": f"Language {n}"})], [bad])
    assert await say(conv, "Hola") == ASKED


async def test_the_question_asked_again_keeps_their_language_after_a_restore():
    conv, _, _, _ = talk([call("book_repair", {**BOOK, "their_language": "Galician"})], ["¿Reservo {{service}} o {{day}}?"])
    await say(conv, "Ola")
    back = agents.restore(conv.agent, json.loads(json.dumps(conv.snapshot())), stream=Model(["Ás nove.", answer("something_else")]))
    assert await say(back, "Cando abren?") == "Ás nove. ¿Reservo a new screen o Monday?"


async def test_the_model_is_told_not_to_offer_what_it_has_no_tool_for():
    conv, model, _, _ = talk(["Hello."])
    await say(conv, "Hi")
    assert "Never offer" in model.requests[0].system


# ---- seen in the second live round ------------------------------------------------------------------------------

async def test_the_model_saying_the_details_of_the_question_that_follows_is_not_heard_twice():
    shop = {**SHOP, "tools": [SHOP["tools"][0], {**SHOP["tools"][1], "question": ""}]}
    line = "Book repair: service a new screen, day Monday."
    conv, _, _, _ = talk([call("book_repair", BOOK)], [f"At nine.\n\n{line} ", answer("something_else")], agent=shop)
    asked = await say(conv, "Book it")
    assert line in asked and await say(conv, "When do you open?") == f"At nine. {asked}"


async def test_the_details_are_said_when_no_question_follows():
    shop = {**SHOP, "tools": [SHOP["tools"][0], {**SHOP["tools"][1], "question": ""}]}
    line = "Book repair: service a new screen, day Monday."
    conv, _, _, _ = talk([call("book_repair", BOOK)], [line], agent=shop)
    await say(conv, "Book it")
    assert await say(conv, "What was it again?") == line


async def test_the_check_before_a_second_booking_says_that_the_first_is_not_replaced():
    conv, model, _, _ = talk([call("book_repair", BOOK)], [call("book_repair", BOOK)], ["Booked."],
                             [call("book_repair", {**BOOK, "day": "Friday"})], ["One moment."])
    for text in ("Book it", "Yes", "Make that Friday"):
        await say(conv, text)
    assert "does not change it" in outputs(model.requests[-1])[-1]["check"]


async def test_after_a_booking_the_model_is_told_to_go_on_with_what_else_they_asked_for():
    conv, model, _, _ = talk([call("book_repair", BOOK)], [call("book_repair", BOOK)], ["Booked."])
    for text in ("Two repairs please", "Yes"):
        await say(conv, text)
    assert "already asked for" in [i["output"] for i in model.requests[-1].input if i.get("type") == "function_call_output"][-1]


# ---- several requests, one question --------------------------------------------------------------------------------

def moving(cancel_takes):
    """A shop that can only book and cancel, so moving a repair takes both."""
    book = {**SHOP["tools"][1], "question": "", "parameters": {"name": "name", "day": "the day"}}
    cancel = {"id": "cancel_repair", "description": "Cancels a repair.", "url": "https://shop.example/cancel",
              "parameters": {p: p for p in cancel_takes}, "ask_first": True}
    return {**SHOP, "tools": [SHOP["tools"][0], book, cancel]}


NEW = {"name": "Lena", "day": "Friday"}
OLD = {"name": "Lena", "day": "Monday"}
MOVE = [call("book_repair", NEW), call("cancel_repair", {**OLD, "removes_old": True})]
MOVE_ASKED = "Book repair: name Lena, day Friday. Cancel repair: name Lena, day Monday. Shall I go ahead?"


def sent(tools):
    return [(name, args) for name, args in tools.calls]


async def test_moving_something_is_one_question_and_the_new_one_is_made_before_the_old_one_goes():
    tools = Tools(cancel_repair={"ok": True})
    conv, _, _, _ = talk(MOVE[::-1], MOVE, ["Moved."], agent=moving(["name", "day"]), tools=tools)
    assert await say(conv, "Make it Friday") == MOVE_ASKED and tools.calls == []
    assert await say(conv, "Yes") == "Moved." and sent(tools) == [("book_repair", NEW), ("cancel_repair", OLD)]


async def test_a_cancellation_that_would_fit_the_new_one_too_goes_first():
    """By name alone the shop's system could not tell them apart, and might cancel the one just made."""
    tools = Tools(cancel_repair={"ok": True})
    move = [call("book_repair", NEW), call("cancel_repair", {"name": "Lena", "removes_old": True})]
    conv, _, _, _ = talk(move, move, ["Moved."], agent=moving(["name"]), tools=tools)
    await say(conv, "Make it Friday")
    assert await say(conv, "Yes") == "Moved." and [t for t, _ in sent(tools)] == ["cancel_repair", "book_repair"]


@pytest.mark.parametrize("reply", [{"error": "full"}, {"error": "no answer", "unknown": True}])
async def test_the_old_one_stays_when_the_new_one_was_not_made(reply):
    tools = Tools(book_repair=reply, cancel_repair={"ok": True})
    conv, model, _, _ = talk(MOVE, MOVE, ["Friday is full, you keep Monday."], agent=moving(["name", "day"]), tools=tools)
    await say(conv, "Make it Friday")
    await say(conv, "Yes")
    assert sent(tools) == [("book_repair", NEW)]
    assert "book_repair" in outputs(model.requests[-1])[-1]["error"]


async def test_when_the_old_one_had_to_go_first_and_the_new_one_failed_the_model_is_told_what_is_gone():
    tools = Tools(book_repair={"error": "full"}, cancel_repair={"ok": True})
    move = [call("cancel_repair", {"name": "Lena", "removes_old": True}), call("book_repair", NEW)]
    conv, model, _, _ = talk(move, move, ["Sorry."], agent=moving(["name"]), tools=tools)
    await say(conv, "Make it Friday")
    await say(conv, "Yes")
    assert "cancel_repair" in outputs(model.requests[-1])[-1]["already_done"]


async def test_a_yes_to_both_with_only_one_called_is_checked_and_then_asked_about_alone():
    tools = Tools(cancel_repair={"ok": True})
    conv, model, _, _ = talk(MOVE, [MOVE[1]], [call("cancel_repair", {**OLD, "removes_old": False})], agent=moving(["name", "day"]), tools=tools)
    await say(conv, "Make it Friday")
    assert await say(conv, "Just cancel it") == "Cancel repair: name Lena, day Monday. Shall I go ahead?" and tools.calls == []
    assert "together" in outputs(model.requests[2])[-1]["error"]


async def test_the_other_one_is_added_when_the_model_is_reminded():
    tools = Tools(cancel_repair={"ok": True})
    conv, _, _, _ = talk(MOVE, [MOVE[0]], MOVE, ["Moved."], agent=moving(["name", "day"]), tools=tools)
    await say(conv, "Make it Friday")
    assert await say(conv, "Yes") == "Moved." and len(tools.calls) == 2


async def test_a_no_is_a_no_to_all_of_it():
    tools = Tools()
    conv, _, _, _ = talk(MOVE, ["It stays as it was.", answer("no")], [call("end_call")], agent=moving(["name", "day"]), tools=tools)
    await say(conv, "Make it Friday")
    await say(conv, "No, leave it")
    assert await say(conv, "Bye") == "Thanks. Goodbye." and tools.calls == []


async def test_all_of_it_is_asked_again_after_a_question_in_between_also_after_a_restore():
    tools = Tools(cancel_repair={"ok": True})
    conv, _, _, _ = talk(MOVE, agent=moving(["name", "day"]))
    await say(conv, "Make it Friday")
    back = agents.restore(conv.agent, json.loads(json.dumps(conv.snapshot())), tool=tools,
                          stream=Model(["At nine.", answer("something_else")], MOVE, ["Moved."]))
    assert await say(back, "When do you open?") == f"At nine. {MOVE_ASKED}"
    assert await say(back, "Yes") == "Moved." and len(tools.calls) == 2


async def test_a_joint_question_cut_short_was_not_asked():
    tools = Tools(cancel_repair={"ok": True})
    conv, _, _, _ = talk(MOVE, MOVE, agent=moving(["name", "day"]), tools=tools)
    await say(conv, "Make it Friday")
    conv.interrupted("Book repair: name Lena, day Friday.")
    assert await say(conv, "Yes") == MOVE_ASKED and tools.calls == []


async def test_a_changed_detail_asks_about_all_of_it_anew():
    tools = Tools()
    conv, _, _, _ = talk(MOVE, [call("book_repair", {**NEW, "day": "Saturday"}), MOVE[1]], agent=moving(["name", "day"]), tools=tools)
    await say(conv, "Make it Friday")
    assert await say(conv, "Saturday then") == MOVE_ASKED.replace("Friday", "Saturday") and tools.calls == []


async def test_a_joint_question_follows_their_language():
    said = {"their_language": "Asturian"}
    move = [call("book_repair", {**NEW, **said}), call("cancel_repair", {**OLD, **said, "removes_old": True})]
    conv, _, _, _ = talk(move, ["Reservar: {{name}}, {{day}}."], ["Anular: {{name}}, {{day}}. ¿Sigo?"], agent=moving(["name", "day"]))
    assert await say(conv, "Hola") == "Reservar: Lena, Friday. Anular: Lena, Monday. ¿Sigo?"


async def test_replacing_what_was_just_booked_is_not_checked_against_it():
    tools = Tools(cancel_repair={"ok": True})
    conv, _, _, _ = talk([call("book_repair", OLD)], [call("book_repair", OLD)], ["Booked."], MOVE, agent=moving(["name", "day"]), tools=tools)
    for text in ("Monday, Lena", "Yes"):
        await say(conv, text)
    assert await say(conv, "Make that Friday") == MOVE_ASKED


async def test_a_removal_that_makes_room_for_something_is_not_asked_about_without_it():
    """Seen live, 1 of 3: "can you move it to 9?" cancelled the table first, and they left before the new one was made."""
    conv, model, _, _ = talk([MOVE[1]], MOVE, agent=moving(["name", "day"]))
    assert await say(conv, "Make it Friday") == MOVE_ASKED and "in one reply" in outputs(model.requests[1])[-1]["check"].replace("\n", " ")


async def test_a_removal_the_model_stands_by_is_asked_about():
    conv, _, _, _ = talk([MOVE[1]], [MOVE[1]], agent=moving(["name", "day"]))
    assert await say(conv, "Cancel it") == "Cancel repair: name Lena, day Monday. Shall I go ahead?"


async def test_only_an_agent_that_can_do_both_is_told_to_call_both():
    for agent, told in ((moving(["name"]), True), (SHOP, False)):
        conv, model, _, _ = talk(["Hello."], agent=agent)
        await say(conv, "Hi")
        assert ("removes_old" in str(model.requests[0].tools)) is told


FRIDAY = {"service": "a battery", "day": "Friday"}


async def test_two_bookings_asked_for_at_once_take_one_yes_each():
    """Seen live, 0 of 8: the second call was returned, the model asked about it itself, and code asked once more."""
    both = [call("book_repair", BOOK, id="a"), call("book_repair", FRIDAY, id="b")]
    conv, _, tools, _ = talk(both, both, ["Monday is booked. Now, shall I book Friday too?"], [both[1]], ["Both are booked."])
    assert await say(conv, "A screen on Monday and a battery on Friday") == ASKED
    assert await say(conv, "Yes") == "Monday is booked. Shall I book a battery for Friday?"
    assert await say(conv, "Yes") == "Both are booked." and [a for _, a in tools.calls] == [BOOK, FRIDAY]


async def test_the_next_question_comes_before_a_goodbye():
    both = [call("book_repair", BOOK, id="a"), call("book_repair", FRIDAY, id="b")]
    conv, _, _, _ = talk(both, both, ["Monday is booked.", call("end_call")])
    await say(conv, "A screen on Monday and a battery on Friday")
    assert await say(conv, "Yes, bye") == "Monday is booked. Shall I book a battery for Friday?" and not conv.ended


async def test_the_next_one_is_not_asked_about_by_itself_when_the_first_failed():
    both = [call("book_repair", BOOK, id="a"), call("book_repair", FRIDAY, id="b")]
    conv, _, _, _ = talk(both, both, ["Monday did not work."], tools=Tools(book_repair={"error": "down"}))
    await say(conv, "A screen on Monday and a battery on Friday")
    assert await say(conv, "Yes") == "Monday did not work."


async def test_when_the_model_says_that_both_remove_the_order_is_still_safe():
    """Seen live: "removes_old" on the new booking too."""
    move = [call("book_repair", {**NEW, "removes_old": True}), call("cancel_repair", {"name": "Lena", "removes_old": True})]
    tools = Tools(cancel_repair={"ok": True})
    conv, _, _, _ = talk(move, move, ["Moved."], agent=moving(["name"]), tools=tools)
    await say(conv, "Make it Friday")
    assert await say(conv, "Yes") == "Moved." and [t for t, _ in tools.calls] == ["cancel_repair", "book_repair"]


async def test_the_order_stays_safe_when_the_model_takes_its_word_back_after_a_reminder():
    tools = Tools(cancel_repair={"ok": True})
    move = [call("book_repair", NEW), call("cancel_repair", {"name": "Lena", "removes_old": False})]
    conv, _, _, _ = talk([call("cancel_repair", {"name": "Lena", "removes_old": True})], move, move, ["Moved."],
                         agent=moving(["name"]), tools=tools)
    await say(conv, "Make it Friday")
    assert await say(conv, "Yes") == "Moved." and [t for t, _ in tools.calls] == ["cancel_repair", "book_repair"]


async def test_after_a_check_the_model_is_told_to_call_again_and_not_to_ask():
    """Seen live, 4 of 8: a call returned for a check became "just to confirm, you want...?", and then code asked too."""
    conv, model, _, _ = talk([MOVE[1]], MOVE, [answer("no"), "Fine."], agent=moving(["name", "day"]))
    await say(conv, "Make it Friday")
    note = model.requests[1].input[-1]
    assert note["role"] == "developer" and "came back for a check" in note["content"]
    await say(conv, "No")
    assert "came back for a check" not in str(model.requests[2].input), "and never kept in the history"


async def test_a_removal_beside_a_booking_that_went_out_is_asked_about_after_the_words():
    tools = Tools(cancel_repair={"ok": True})
    conv, _, _, _ = talk([call("book_repair", NEW)], [call("book_repair", NEW), MOVE[1]], ["Friday is booked."],
                         agent=moving(["name", "day"]), tools=tools)
    await say(conv, "Book Friday")
    assert await say(conv, "Yes, and drop Monday") == "Friday is booked. Cancel repair: name Lena, day Monday. Shall I go ahead?"
