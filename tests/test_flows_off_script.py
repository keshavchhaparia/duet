"""Callers who do not follow the script (experiments/off_script): several details at once, an answer before its question,
and a transfer that is announced and has to happen."""

import pytest

from duet.flows.conversation import FlowConversation
from duet.flows.flow_config import load_flow
from duet.flows.graph import CallState, note_ops, parse_notes, split_notes, system_prompt


def step(nid, text, collects=(), edges=(), **more):
    return {"id": nid, "type": "conversation", "instruction": {"type": "prompt", "text": text}, "collects": list(collects),
            "edges": [{"id": f"{nid}_{i}", "to": to, "condition": c} for i, (to, c) in enumerate(edges)], **more}


def has(*names):
    return {"type": "equation", "match": "all", "rules": [[n, "exists"] for n in names]}


def flow(confirm=False):
    return load_flow({
        "id": "shop", "name": "Shop", "global_prompt": "You are Sam.", "start_node_id": "ask_day",
        "variables": [{"id": "day", "description": "the day", "question": "Which day?"},
                      {"id": "slots", "description": "open times, set by the lookup", "question": ""},
                      {"id": "time", "description": "the time they picked", "question": "Which of those times?",
                       **({"confirm": True, "confirm_question": "{value}, right?"} if confirm else {})}],
        "tools": [{"id": "open_times", "description": "open times", "url": "http://shop.example/t", "parameters": {"day": "day"},
                   "response_variables": {"slots": "slots"}}],
        "nodes": [step("ask_day", "Ask the day.", ["day"], [("look", has("day"))]),
                  {"id": "look", "type": "function", "tool": "open_times", "args": {"day": "{{day}}"},
                   "edges": [{"id": "l", "to": "offer", "condition": has("slots")}], "else_edge": {"to": "desk"}},
                  step("offer", "Offer {{slots}}.", ["time"], [("done", has("time"))]),
                  {"id": "done", "type": "end", "say": "Booked for {{time}}."},
                  {"id": "desk", "type": "transfer", "say": "Putting you through.", "destination": "desk",
                   "global": {"condition": "the caller wants a person"}}]})


class Call:
    def __init__(self, agent):
        self.events, self.replies, self.prompts = [], [], []

        async def tool(_tool, _args):
            return {"slots": "9 am or 2 pm"}

        def model(system, _messages, _name):
            self.prompts.append(system)

            async def words():
                yield self.replies.pop(0)
            return words()
        self.conv = FlowConversation(agent, "voice", stream=model, tool=tool, on_event=self.events.append)

    async def start(self, reply):
        self.replies = [reply]
        return "".join([p async for p in self.conv.start()])

    async def say(self, text, *replies):
        self.replies = list(replies)
        said = "".join([p async for p in self.conv.send(text)])
        assert not self.replies, "the engine asked the model fewer times than expected"
        return said


# ---- an answer given before its question ------------------------------------------------------------------------

async def test_a_time_given_in_front_of_the_lookup_is_kept_and_takes_the_call_on():
    call = Call(flow())
    await call.start("[] Hi. Which day?")
    said = await call.say("Tuesday, the first time you have", "[set day=Tuesday; go look] Sure.", "[set time=9 am; go done] 9 am it is.")
    assert call.conv.ended["id"] == "done" and "Booked for 9 am." in said
    assert "Which of those times" not in said      # before: asked, with no time ever said


async def test_a_detail_that_is_read_back_waits_for_its_yes_when_given_early_too():
    call = Call(flow(confirm=True))
    await call.start("[] Hi. Which day?")
    said = await call.say("Tuesday, the first time you have", "[set day=Tuesday; go look] Sure.",
                          "[set time=9 am; go done] Booking it.", "[] We have 9 am first. 9 am, right?")
    assert call.conv.state.node == "offer" and not call.conv.ended
    assert "9 am" in said and "Booking it" not in said


async def test_a_second_reply_with_nothing_early_is_said_as_it_was():
    call = Call(flow())
    await call.start("[] Hi. Which day?")
    said = await call.say("Tuesday", "[set day=Tuesday; go look] Sure.", "[] 9 am or 2 pm?")
    assert "9 am or 2 pm?" in said and call.conv.state.node == "offer"
    assert not [e for e in call.events if e["type"] == "given_early"]


async def test_a_time_settled_before_the_open_times_were_found_is_compared_with_them_first():
    call = Call(flow())
    await call.start("[] Hi. Which day?")
    said = await call.say("Tuesday at 3 pm", "[set day=Tuesday; set time=3 pm; go look] Sure.", "[set fits=no] 3 pm is taken. 9 am or 2 pm?")
    assert call.conv.state.node == "offer" and not call.conv.ended      # before: booked for 3 pm
    assert "3 pm is taken" in said and "found what this step shows: time (3 pm)" in call.prompts[-1]
    assert call.conv.state.vars["time"].value is None     # nothing later can still book it
    await call.say("2 pm", "[set time=2 pm; go done] Great.")
    assert call.conv.ended["id"] == "done"
    assert "found what this step shows" not in call.prompts[-1]


async def test_a_time_that_is_read_back_is_compared_too():
    call = Call(flow(confirm=True))
    await call.start("[] Hi. Which day?")
    said = await call.say("Tuesday at 3 pm", "[set day=Tuesday; set time=3 pm; go look] Sure.", "[set fits=no] 3 pm is taken. 9 am or 2 pm?")
    assert "Then ask them if it is right." in call.prompts[-1]
    assert "3 pm is taken" in said and "3 pm, right?" not in said and not call.conv.ended


async def test_a_time_that_fits_what_was_found_is_not_asked_about_again():
    call = Call(flow())
    await call.start("[] Hi. Which day?")
    said = await call.say("Tuesday at 2 pm", "[set day=Tuesday; set time=2 pm; go look] Sure.", "[set fits=yes]")
    assert call.conv.ended["id"] == "done" and "Booked for 2 pm." in said


async def test_back_from_an_aside_the_greeting_is_not_said_again():
    agent = flow()
    greet = agent["nodes"][0]
    greet["instruction"] = {"type": "static_text", "text": "Thanks for calling. Which day?"}
    agent["nodes"].append(load_flow({**agent, "nodes": [*agent["nodes"], step("faq", "Answer.", global_={}) | {
        "global": {"condition": "a question", "go_back_when": "answered"}}]})["nodes"][-1])
    call = Call(load_flow(agent))
    call.replies = []
    assert "Thanks for calling" in "".join([p async for p in call.conv.start()])
    await call.say("Are you open?", "[go faq] We are. Want to come in?")
    said = await call.say("Yes please", "[go look] Checking.", "[] Which day suits you?")
    assert "Thanks for calling" not in said and "Which day suits you?" in said


# ---- a transfer that was announced ------------------------------------------------------------------------------

async def test_an_announced_transfer_with_its_go_left_out_is_asked_about_and_happens():
    call = Call(flow())
    await call.start("[] Hi. Which day?")
    said = await call.say("I need a manager", "[stay] I'll put you through now.", "[go desk] I'll put you through to the desk now.")
    assert call.conv.ended["id"] == "desk" and said.count("put you through") == 1
    assert "That happens only with its go" in call.prompts[-1]


async def test_an_announced_transfer_that_was_not_meant_is_taken_back_unsaid():
    call = Call(flow())
    await call.start("[] Hi. Which day?")
    said = await call.say("Hm", "[stay] I'll put you through now.", "[] Which day suits you?")
    assert not call.conv.ended and said.strip() == "Which day suits you?"
    await call.say("Hm", "[stay] Any day is fine.")
    assert "That happens only with its go" not in call.prompts[-1]     # only for the reply that announced it


# ---- the notes --------------------------------------------------------------------------------------------------

def test_every_reply_is_told_to_say_whether_the_call_stays_or_goes():
    prompt = system_prompt(CallState(flow(), node="ask_day"))
    assert "Write [stay] when nothing" in prompt and "[set day=...; set slots" not in prompt
    assert "write a set for every one of them" in prompt


@pytest.mark.parametrize("reply, words", [("[stay] Hello.", "Hello."), ("[set day=Monday; stay] Fine.", "Fine."), ("stay\nHello.", "Hello."),
                                          ("[] [stay] Hello.", "Hello.")])
def test_stay_is_a_note_and_is_never_spoken(reply, words):
    ops, said, found = parse_notes(reply)
    assert said == words and found and not [op for op in ops if op[0] not in ("set",)]


def test_words_that_only_begin_like_stay_are_words():
    assert parse_notes("Stay on the line, please.")[1] == "Stay on the line, please."
    assert split_notes("[stay", False) is None


def test_a_move_written_behind_set_is_still_the_move():
    assert note_ops("set go desk") == [("go", "desk")]
    assert note_ops("set day=go home early") == [("set", "day", "go home early")]


async def test_a_run_names_the_agents_whose_documents_cannot_be_searched(monkeypatch):
    from types import SimpleNamespace
    from experiments.off_script import run

    class Search:
        async def search(self, kb, query, k):
            if kb == "gone":
                raise ConnectionError("refused")
            return []

    monkeypatch.setattr(run, "for_flow", lambda agent: SimpleNamespace(searcher=Search()) if agent["knowledge_bases"] else None)
    agents = [{"id": name, "knowledge_bases": [{"quarry_kb_id": kb}] if kb else []} for name, kb in (("up", "here"), ("down", "gone"), ("none", None))]
    assert [a.split(" ")[0] for a in await run.without_documents(agents)] == ["down"]
