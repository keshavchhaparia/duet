"""What the builder is told about its own call while it goes on (duet/flows/voice/watch.py, web/builder/engine_view.js)."""

import json
import shutil
import subprocess

import pytest

from duet.config import ROOT
from duet.flows.voice.watch import watch
from duet.flows.watched import MAX_CHARS, watched
from tests.test_flows_voice import BOOK, CONFIRM, NAME, TO_VISIT, VISIT, ScriptedModel, brain_for, caller, run


async def test_a_watched_call_tells_where_it_is_what_it_knows_and_what_it_sent():
    brain, delivered = brain_for(ScriptedModel(BOOK, NAME, CONFIRM, f"[] {VISIT}"))
    told = []

    async def send(event):
        told.append(event)
    watch(brain, send)
    await run(brain, *(caller(*TO_VISIT[:i + 1]) for i in range(len(TO_VISIT))))
    assert delivered, "everything else that handles the events still gets them"
    tool = next(e for e in told if e["event"] == "tool")
    assert tool["tool"] == "patient_lookup" and tool["result"] == {"patient": {"found": "yes"}}
    path = [n for e in told for n in e.get("path", [])]
    assert path[-1] == "ask_visit" and "lookup_patient" in path
    assert told[-1]["event"] == "agent" and told[-1]["values"]["caller_name"] == "Maria Gonzalez"
    json.dumps(told)


async def test_what_the_page_does_not_show_is_not_sent_and_long_answers_are_cut():
    brain, _ = brain_for(ScriptedModel())
    st = brain.conv.state
    assert watched({"type": "user", "text": "hi"}, st) is None
    long = watched({"type": "tool", "tool": "t", "args": {}, "result": {"x": "y" * 5000}}, st)
    assert len(long["result"]) == MAX_CHARS + 3 and long["args"] == {}


async def test_the_question_it_waits_on_is_told():
    from duet.flows import agents
    from tests.test_phrasing import AGENT, FOR_3
    st = agents.conversation(AGENT, "chat", stream=lambda *a: None).state
    st.questions.wait("book_table", FOR_3)
    assert "Lena" in watched({"type": "agent", "timing": {"first_text_ms": 700, "model_calls": 1}}, st)["waiting"]
    assert watched({"type": "agent", "timing": {"first_text_ms": 0, "model_calls": 0}}, st)["first_text_ms"] is None


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_page_says_each_thing_once_and_in_order():
    url = json.dumps((ROOT / "web" / "builder" / "engine_view.js").as_uri())
    script = f"""
import assert from "node:assert";
const {{ follow, nowhere }} = await import({url});
const at = nowhere(), name = (id) => id.toUpperCase();
assert.deepEqual(follow(at, {{ event: "enter", node: "greet", path: ["greet"], values: {{}} }}, name), []);
assert.deepEqual(follow(at, {{ event: "notes", node: "ask", path: ["ask"], values: {{ day: "Friday" }} }}, name), ["Step: ASK", "Noted day: Friday"]);
assert.deepEqual(follow(at, {{ event: "enter", node: "ask", path: ["ask"], values: {{ day: "Friday" }} }}, name), []);
assert.deepEqual(follow(at, {{ event: "agent", node: "ask", values: {{}}, waiting: "Shall I?", first_text_ms: 640 }}, name),
  ["Dropped day", "First words written after 0.6 s"]);
assert.equal(at.waiting, "Shall I?");
assert.deepEqual(follow(at, {{ event: "ended", id: "bye", path: [], values: {{}} }}, name), ["Ended: BYE"]);
assert.deepEqual(at.path, ["greet", "ask"]);
assert.deepEqual(follow(at, {{ event: "tool", tool: "t", args: {{}}, result: "ok", values: {{ ref: "R1" }} }}, name),
  ["Sent t: {{}}\\nIt answered: ok", "Noted ref: R1"]);
"""
    done = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_word_heard_in_the_middle_of_a_reply_does_not_show_the_reply_twice():
    """web/builder/voice_call.js, with the call library replaced by one that hands over its callbacks."""
    source = (ROOT / "web" / "builder" / "voice_call.js").read_text()
    fake = """
let on; class PipecatClient { constructor(o) { on = o.callbacks; } async connect() {} disconnect() {} }
const library = async () => ({ PipecatClient, SmallWebRTCTransport: class {} });
globalThis.document = { createElement: () => ({}), body: { appendChild: (x) => x } };
"""
    check = """
const lines = new Map(), call = new VoiceCall("a", { status() {}, line: (role, text, key) => lines.set(key, `${role}: ${text}`) });
await call.start();
const say = (id, text) => on.onBotOutput({ segment_id: id, text });
say(1, "I have John Doe."); on.onUserTranscript({ text: "Mm.", final: true }); say(2, "Which visit?"); on.onBotStoppedSpeaking();
on.onUserTranscript({ text: "A cleaning.", final: true }); say(3, "Which day?");
const got = JSON.stringify([...lines.values()]);
if (got !== JSON.stringify(["agent: I have John Doe. Which visit?", "user: Mm.", "user: A cleaning.", "agent: Which day?"])) throw new Error(got);
"""
    script = fake + source.replace("export class", "class").replace("import(PIPECAT)", "library()").replace("import(PIPECAT_WEBRTC)", "library()") + check
    done = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
