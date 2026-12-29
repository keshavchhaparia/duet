"""The notes in front of a reply, however the model writes them: several pairs of brackets, line breaks, brackets in
a value, one never closed. All of them are read, and none is ever said."""

import pytest

from duet.flows.graph import parse_notes, split_notes
from tests.flow_script import Script, eq, when

FLOW = {
    "id": "notes", "name": "Notes", "global_prompt": "You help.", "start_node_id": "ask", "channels": ["voice", "chat"],
    "variables": [{"id": "name", "description": "name", "question": "Your name?"}, {"id": "day", "description": "day"}],
    "tools": [{"id": "look", "description": "Looks.", "url": "http://localhost:9/x", "parameters": {"q": "words"}}],
    "nodes": [
        {"id": "ask", "type": "conversation", "collects": ["name"], "tools": ["look"], "instruction": {"type": "prompt", "text": "Ask."},
         "edges": [eq("next", ["name", "exists"])]},
        {"id": "next", "type": "conversation", "instruction": {"type": "prompt", "text": "Help."}, "edges": [when("bye", "done")]},
        {"id": "bye", "type": "end", "say": "Bye."}]}


@pytest.mark.parametrize("text, ops, spoken", [
    ("[] [set name=Ana] Hi.", [("set", "name", "Ana")], "Hi."),
    ("[set name=Ana][go next]Hi.", [("set", "name", "Ana"), ("go", "next")], "Hi."),
    ("\n [set name=Ana]\n\n[set day=Friday]\nHi.", [("set", "name", "Ana"), ("set", "day", "Friday")], "Hi."),
    ("[set name=Ana;\n go next] Hi.", [("set", "name", "Ana"), ("go", "next")], "Hi."),
    ("[set day=[Mon, Tue]; go next] Hi.", [("set", "day", "[Mon, Tue]"), ("go", "next")], "Hi."),
    ('[call look {"q": "a]b", "l": [1, {"x": "}"}]}; go next] Hi.', [("call", "look", {"q": "a]b", "l": [1, {"x": "}"}]}), ("go", "next")], "Hi."),
    ("[set day=asked us to call back; go next] Hi.", [("set", "day", "asked us to call back"), ("go", "next")], "Hi."),
    ("[go next, call look {}] Hi.", [("call", "look", {}), ("go", "next,")], "Hi."),
    ("[set day=a [b; go next] Hi.", [], ""),                                                   # one never closed inside: the same
    ("[set name=Ana\nHi there.", [("set", "name", "Ana")], "Hi there."),                       # closed by the line break
    ("[] [set name=Ana Hi there.", [], ""),                                                    # where it ends is a guess
    ("[Happy to help. What's up?", [], "Happy to help. What's up?"),                           # not notes at all
    ("Hi [there].", [], "Hi [there].")])
def test_every_leading_pair_is_read(text, ops, spoken):
    got, said, _ = parse_notes(text)
    assert sorted(got, key=str) == sorted(ops, key=str) and said == spoken


def test_a_stream_waits_only_to_see_whether_another_pair_follows():
    assert split_notes("[set name=Ana") is None
    assert split_notes("[set name=Ana] ") is None            # the next characters may open another pair
    assert split_notes("[set name=Ana] [go") is None
    assert split_notes("[set name=Ana] H") == (["set name=Ana"], "H")
    assert split_notes("[set name=Ana] [go next] H") == (["set name=Ana", "go next"], "H")


async def _reply(reply: str, chunk: int, channel="chat") -> tuple[Script, str]:
    s = Script(FLOW, channel=channel, chunk=chunk)
    await s.start("[] Hello.")
    return s, await s.say("I'm Ana", reply, "[] Sorry, say that again?")


@pytest.mark.parametrize("chunk", [1, 3, 7, 500])
@pytest.mark.parametrize("reply", ["[] [set name=Ana] Thanks. How can I help?", "[]\n[set name=Ana]\nThanks. How can I help?",
                                   "[set name=Ana;\ngo next][] Thanks. How can I help?"])
async def test_a_second_pair_is_applied_and_never_said(reply, chunk):
    s, said = await _reply(reply, chunk)
    assert s.st.settled("name") == "Ana" and s.st.node == "next" and said == "Thanks. How can I help?"
    assert s.requests[-1] and len(s.prompts) == 2                  # one request for the turn
    await s.say("Hi", "[] Hi.")
    assert "[set name=Ana" in s.requests[-1][2]["content"]          # what the model reads back as its own notes
    assert "[] [" not in s.requests[-1][2]["content"]


@pytest.mark.parametrize("chunk", [1, 7, 500])
@pytest.mark.parametrize("reply, heard", [
    ("[] Thanks. [set name=Ana] How are you?", "Thanks. How are you?"),
    ("Thanks.\n[set name=Ana; go next]\nHow are you?", "Thanks.\nHow are you?"),
    ("[] Thanks, how are you? [set name=Ana", "Thanks, how are you?"),
    ("[] Thanks. [] How are you?", "Thanks. How are you?"),
    ("[] See [go to billing](https://shop.example). - [ ] one [s]. Okay?", "See [go to billing](https://shop.example). - [ ] one [s]. Okay?"),
    ("[] Open [Settings], then [press] it. Okay?", "Open [Settings], then [press] it. Okay?")])
async def test_notes_among_the_words_are_never_said(reply, heard, chunk):
    s, said = await _reply(reply, chunk)
    assert said == heard


@pytest.mark.parametrize("chunk", [7, 500])
@pytest.mark.parametrize("tail", ["", " and " + "so on " * 100])
async def test_notes_never_closed_are_not_said_and_the_caller_still_hears_something(chunk, tail):
    s, said = await _reply("[set name=Ana Thanks for that." + tail, chunk)
    assert "[" not in said and "set name" not in said and said == "Sorry, say that again?"
    assert s.st.settled("name") is None


async def test_a_second_reply_never_says_its_notes_either():
    s = Script(FLOW)
    await s.start("[] Hello.")
    said = await s.say("Look it up", '[call look {"q": "x"}] One moment.', "[] [set name=Ana]\n[go next] Found it. Anything else?")
    assert said == "One moment. Found it. Anything else?"
    said = await s.say("Again", '[call look {"q": "x"}] One moment.', "[set name=Ana Found it.")
    assert said == "One moment. Your name?"


async def test_the_first_word_waits_for_nothing_more_than_itself():
    """What reading every pair costs: the engine acts on the piece that holds the first word, not the one that
    closes the brackets. No piece after the first word is waited for, so the words are not later."""
    arrived, spoken_at = [], []
    s = Script(FLOW)
    await s.start("[] Hello.")

    def model(system, messages, name):
        async def gen():
            for piece in ("[set name=Ana]", " ", "Thanks", ".", " How", " are you?"):
                arrived.append(piece)
                yield piece
        return gen()
    s.conv.turn.stream = model
    s.conv.run.on_event = lambda e: spoken_at.append(list(arrived)) if e["type"] == "notes" else None
    s.conv.state.flow["safety_nets"]["drop_false_handoff"] = False    # that one holds words to the end of a sentence
    first = None
    async for piece in s.conv.send("I'm Ana"):
        first = first or (piece, list(arrived))
    assert spoken_at == [["[set name=Ana]", " ", "Thanks"]]
    assert first == ("Thanks", ["[set name=Ana]", " ", "Thanks"])
