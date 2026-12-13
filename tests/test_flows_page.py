"""A flow agent embedded in a website: what it sees of the page (duet/flows/page.py and
web/embed/page-context.js), pointing at an element, the website's events moving the flow, and the chat,
voice and site-key plumbing for both. A scripted model stands in for OpenAI. No network.
"""

import asyncio
import json
import shutil
import subprocess
import uuid

import httpx
import pytest
from fastapi import FastAPI
from pipecat.processors.aggregators.llm_context import LLMContext

from duet.config import ROOT, load_settings
from duet.flows import chat_api, embed, page
from duet.flows.conversation import FlowConversation
from duet.flows.flow_config import load_flow, resolve
from duet.flows.graph import parse_notes
from duet.flows.voice import call as flow_call
from duet.flows.voice.brain import FlowAppEventFrame, FlowBrain, FlowEvents
from duet.sessions import CallSession

AGENT = "onboarding_guide"
NODE = shutil.which("node")

PROJECTS_PAGE = {
    "path": "/demo-dashboard/projects?invite=jane@example.com", "title": "Projects - Tidewell",
    "headings": ["Projects"], "dialog": "", "errors": [], "text": ["No projects yet. Create one to get started."],
    "elements": [
        {"ref": "e1", "role": "link", "name": "Home", "where": "nav", "state": []},
        {"ref": "e2", "role": "link", "name": "Projects", "where": "nav", "state": ["current"]},
        {"ref": "e5", "role": "button", "name": "New project", "where": "main", "state": []},
    ],
    "omitted": 0, "visual": False,
}


class ScriptedModel:
    """Replies in order, streamed a few characters at a time. Records what it was asked."""

    def __init__(self, *replies: str):
        self.replies, self.calls = list(replies), []

    def add(self, *replies: str) -> None:
        self.replies.extend(replies)

    def __call__(self, system: str, messages: list[dict], model: str):
        self.calls.append({"system": system, "messages": [dict(m) for m in messages]})
        reply = self.replies.pop(0)

        async def gen():
            for i in range(0, len(reply), 7):
                yield reply[i:i + 7]
        return gen()


async def said(pieces) -> str:
    return "".join([p async for p in pieces])


def conversation(model: ScriptedModel, channel: str = "chat") -> tuple[FlowConversation, list[dict]]:
    events: list[dict] = []
    conv = FlowConversation(load_flow(resolve(AGENT)), channel, stream=model, on_event=events.append)
    return conv, events


# ---- privacy: nothing personal reaches the prompt ---------------------------------------------------

def test_redact_strips_emails_and_long_numbers_and_keeps_short_ones():
    assert page.redact("Signed in as jamie.rivera@example.com") == "Signed in as [email]"
    assert page.redact("Call +1 (555) 010-2299 or card 4242 4242 4242 4242") == "Call [number] or card [number]"
    assert page.redact("3 projects, plan 15 dollars, room 4242") == "3 projects, plan 15 dollars, room 4242"
    assert len(page.redact("x" * 500)) == page.MAX_TEXT


def test_clean_rechecks_everything_the_browser_sent():
    raw = {**PROJECTS_PAGE, "title": "Hi jane@example.com", "headings": ["Projects", 7, "Call 555 010 2299"],
           "errors": ["Card 4111111111111111 declined"],
           "text": ["Invoices go to jane@example.com"] + [f"line {i}" for i in range(20)] + [{"not": "text"}],
           "elements": PROJECTS_PAGE["elements"] + [
               {"ref": "x9", "role": "button", "name": "bad ref"},                  # not a ref the embed makes
               {"ref": "e7", "role": "iframe", "name": "not a role we know"},
               {"ref": "e8", "role": "textbox", "name": "Email", "where": "space", "state": ["filled", "typed: jane"],
                "value": "jane@example.com"},                                     # values are never kept
           ]}
    out = page.clean(raw)
    assert out["path"] == "/demo-dashboard/projects"          # the query string is dropped
    assert out["title"] == "Hi [email]"
    assert out["headings"] == ["Projects", "Call [number]"]
    assert out["errors"] == ["Card [number] declined"]
    assert out["text"] == ["Invoices go to [email]"] + [f"line {i}" for i in range(page.MAX_TEXTS - 1)]
    assert [e["ref"] for e in out["elements"]] == ["e1", "e2", "e5", "e8"]
    assert out["elements"][-1] == {"ref": "e8", "role": "textbox", "name": "Email", "where": "page", "state": ["filled"]}
    assert out["omitted"] == 2
    assert "jane" not in json.dumps(out)
    assert page.clean("not a page") is None and page.clean(None) is None


# ---- trimming to the token budget -------------------------------------------------------------------

def many_elements() -> dict:
    regions = ["page", "main", "nav", "dialog", "header", "aside"]
    elements = [{"ref": f"e{i}", "role": "button", "name": f"Button number {i}", "where": regions[i % 6], "state": []}
                for i in range(60)]
    return {**PROJECTS_PAGE, "path": "/p", "elements": elements}


def test_trim_fits_the_budget_and_drops_the_least_useful_regions_first():
    out = page.clean(many_elements(), budget=300)
    assert page.estimate_tokens(out) <= 300
    kept = {e["where"] for e in out["elements"]}
    assert "dialog" in kept and "nav" in kept and "page" not in kept and "aside" not in kept
    assert out["omitted"] == 60 - len(out["elements"])
    assert page.clean(many_elements(), budget=100_000)["omitted"] == 0


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_the_browser_redacts_and_trims_exactly_like_the_server():
    texts = ["Mail jamie@example.com now", "Call +44 20 7946 0958", "Room 4242", "  many   spaces  ", "y" * 120]
    trimmed = page.clean(many_elements(), budget=100_000)
    script = (f"import {{ redact, trim }} from {json.dumps(str(ROOT / 'web' / 'embed' / 'page-context.js'))};"
              f"const texts = {json.dumps(texts)}; const p = {json.dumps(trimmed)};"
              "process.stdout.write(JSON.stringify({texts: texts.map(redact), trimmed: trim(p, 300)}));")
    out = json.loads(subprocess.run([NODE, "--input-type=module", "-e", script], capture_output=True, text=True,
                                    check=True).stdout)
    assert out["texts"] == [page.redact(t) for t in texts]
    assert out["trimmed"] == page.trim(trimmed, 300)


# ---- the prompt and pointing --------------------------------------------------------------------------

def test_the_page_is_a_section_of_the_turns_prompt_only_when_there_is_one():
    model = ScriptedModel("[go guide_project] Sure. Open Projects in the left menu.")
    conv, _ = conversation(model)
    asyncio.run(said(conv.start()))
    asyncio.run(said(conv.send("hi")))
    assert "# On the person's screen now" not in model.calls[0]["system"]
    assert "point REF" not in model.calls[0]["system"]

    conv.see(PROJECTS_PAGE)
    model.add("[] Click New project.")
    asyncio.run(said(conv.send("now what")))
    system = model.calls[1]["system"]
    assert 'e5 button "New project" (main)' in system
    assert "Text shown: No projects yet. Create one to get started." in system
    assert "Page: Projects - Tidewell (/demo-dashboard/projects)" in system
    assert "point REF" in system
    assert "jane@example.com" not in system


def test_the_screen_rules_come_from_the_engine_and_an_agent_may_change_one():
    flow = load_flow(resolve(AGENT))
    screen_rules = ("beside_screen", "point_at_screen", "screen_grounding", "app_events")
    defaults = {k: flow["rules"][k] for k in screen_rules}
    model = ScriptedModel("[] Hello.", "[] Click New project.")
    conv, _ = conversation(model)
    asyncio.run(said(conv.start()))
    asyncio.run(said(conv.send("hi")))
    # No page yet: none of the page's rules. App events have their own section, there because the agent
    # declares events.
    assert not any(defaults[k] in model.calls[0]["system"] for k in screen_rules[:3])
    assert defaults["app_events"] in model.calls[0]["system"]
    conv.see(PROJECTS_PAGE)
    asyncio.run(said(conv.send("now what")))
    system = model.calls[1]["system"]
    assert all(text in system for text in defaults.values())
    # Around the page: how to guide first, then how to point, what to state, what app events are.
    order = [system.index(defaults[k]) for k in screen_rules]
    assert order[0] < system.index("Page: Projects") < order[1] < order[2] < order[3]
    # The agent's own prompt no longer repeats them.
    assert "App event:" not in flow["global_prompt"] and "cannot click" not in flow["global_prompt"]

    flow["rules"]["screen_grounding"] = "Answer from the help centre only."
    other_model = ScriptedModel("[] Hi.", "[] Ok.")
    other = FlowConversation(flow, "chat", stream=other_model, on_event=lambda e: None)
    asyncio.run(said(other.start()))
    other.see(PROJECTS_PAGE)
    asyncio.run(said(other.send("hi")))
    system = other_model.calls[-1]["system"]
    assert "Answer from the help centre only." in system and defaults["screen_grounding"] not in system


def test_point_in_the_notes_is_parsed_as_its_own_op():
    ops, text, found = parse_notes("[set project_created=yes; point e5; go guide_invite] Nice.")
    assert ("point", "e5") in ops and ("go", "guide_invite") in ops and text == "Nice." and found


def test_point_rings_only_an_element_of_the_page_now_open():
    model = ScriptedModel("[go guide_project; point e2] Projects is in the left menu.",
                          "[point e99] Try the blue button.")
    conv, events = conversation(model)
    asyncio.run(said(conv.start()))
    conv.see(PROJECTS_PAGE)
    words = asyncio.run(said(conv.send("help me create a project")))
    assert words == "Projects is in the left menu."           # the notes are never said
    actions = [e for e in events if e["type"] == "page_action"]
    assert actions == [{"type": "page_action", "node": "guide_project", "action": "highlight", "ref": "e2",
                        "name": "Projects", "path": "/demo-dashboard/projects"}]

    asyncio.run(said(conv.send("where?")))                     # e99 is not on the page: refused, not sent
    assert [e["ref"] for e in events if e["type"] == "page_action"] == ["e2"]
    assert [e["ref"] for e in events if e["type"] == "page_action_refused"] == ["e99"]
    assert page.point_action(None, "e2") is None


def test_a_pointer_written_among_the_words_is_acted_on_and_never_shown():
    # Seen live: empty notes, and the pointer at the end of the words, where the person read it.
    model = ScriptedModel("[go guide_project] Click New project at the top right. [point e5]",
                          "[] Use the [point e2] Projects link, or [press] the button [point e5",
                          "[] Type a name [point e99] in the box.")
    conv, events = conversation(model)
    asyncio.run(said(conv.start()))
    conv.see(PROJECTS_PAGE)
    assert asyncio.run(said(conv.send("help me"))) == "Click New project at the top right."
    # Split across stream pieces, mid-sentence; a bracket that is not a pointer stays; an unclosed one is words.
    assert asyncio.run(said(conv.send("where?"))) == "Use the Projects link, or [press] the button [point e5"
    assert asyncio.run(said(conv.send("and then?"))) == "Type a name in the box."
    assert [e["ref"] for e in events if e["type"] == "page_action"] == ["e5", "e2"]
    assert [e["ref"] for e in events if e["type"] == "page_action_refused"] == ["e99"]


# ---- events from the website move the flow ------------------------------------------------------------

def test_an_event_settles_its_values_and_moves_the_flow_before_the_agent_replies():
    model = ScriptedModel("[go guide_project; point e2] Projects is in the left menu.",
                          "[] Nice, Apollo is ready. Want to invite a teammate next?")
    conv, events = conversation(model)
    asyncio.run(said(conv.start()))
    asyncio.run(said(conv.send("create a project")))
    assert conv.state.node == "guide_project"

    words = asyncio.run(said(conv.event("Project Created", {"project_created": "yes", "project_name": "Apollo",
                                                            "not_a_variable": "x", "contact": "jane@example.com"})))
    assert words.startswith("Nice, Apollo is ready")
    assert conv.state.values()["project_created"] == "yes" and conv.state.values()["project_name"] == "Apollo"
    assert conv.state.node == "guide_invite"
    # The reply was made from the step the event led to, and the model read what happened.
    assert "# The step you are in: Guide: invite a teammate" in model.calls[-1]["system"]
    assert model.calls[-1]["messages"][-1]["content"].startswith("App event: project_created: they created a project")
    event = next(e for e in events if e["type"] == "app_event")
    assert event["name"] == "project_created" and sorted(event["ignored"]) == ["contact", "not_a_variable"]


def test_an_event_before_the_conversation_starts_is_settled_quietly():
    model = ScriptedModel()
    conv, _ = conversation(model)
    assert asyncio.run(said(conv.event("billing_opened", {"billing_found": "yes"}, reply=False))) == ""
    assert conv.state.values() == {"billing_found": "yes"} and model.calls == []
    restored = FlowConversation.restore(conv.agent, conv.snapshot(), stream=model)
    assert restored.state.values() == {"billing_found": "yes"}


def test_the_page_survives_a_snapshot():
    conv, _ = conversation(ScriptedModel())
    conv.see(PROJECTS_PAGE)
    restored = FlowConversation.restore(conv.agent, json.loads(json.dumps(conv.snapshot())), stream=ScriptedModel())
    assert restored.state.page == page.clean(PROJECTS_PAGE)
    old = {k: v for k, v in conv.snapshot().items() if k != "page"}   # a snapshot from before pages
    assert FlowConversation.restore(conv.agent, old, stream=ScriptedModel()).state.page is None


# ---- chat: the page and events over AG-UI -------------------------------------------------------------

@pytest.fixture
def model(monkeypatch):
    scripted = ScriptedModel()
    monkeypatch.setattr(chat_api, "stream_factory", lambda agent: scripted)
    monkeypatch.setattr(chat_api, "store", chat_api.MemoryStore())
    monkeypatch.setattr(chat_api, "leases", chat_api.Leases(30))
    return scripted


@pytest.fixture
async def client():
    app = FastAPI()
    app.include_router(chat_api.router)
    app.include_router(embed.router)
    app.include_router(embed.builder_router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        yield c


async def run(client, sid: str, text: str | None = None, **props) -> list[dict]:
    body = {"threadId": sid, "runId": uuid.uuid4().hex, "state": {}, "tools": [], "context": [],
            "messages": [{"id": "m", "role": "user", "content": text}] if text else [], "forwardedProps": props}
    r = await client.post("/api/flows/run", json=body)
    assert r.status_code == 200, r.text
    return [json.loads(b[len("data: "):]) for b in r.text.strip().split("\n\n")]


async def test_chat_runs_carry_the_page_and_stream_page_actions(client, model):
    sid = (await client.post("/api/flows/sessions", json={"agent_id": AGENT})).json()["session_id"]
    await run(client, sid, duetPage=PROJECTS_PAGE)            # the opening is the step's fixed line
    model.add("[go guide_project; point e5] Click New project, top right.")
    events = await run(client, sid, "yes please", duetPage=PROJECTS_PAGE)

    [action] = [e for e in events if e["type"] == "CUSTOM"]
    assert action == {"type": "CUSTOM", "name": chat_api.PAGE_ACTION,
                      "value": {"action": "highlight", "ref": "e5", "name": "New project", "path": "/demo-dashboard/projects"}}
    assert 'e5 button "New project"' in model.calls[-1]["system"]


async def test_chat_events_move_the_flow_and_a_quiet_one_does_not_start_it(client, model):
    sid = (await client.post("/api/flows/sessions", json={"agent_id": AGENT})).json()["session_id"]
    events = await run(client, sid, duetEvent={"name": "billing_opened", "values": {"billing_found": "yes"}})
    assert not any(e["type"] == "TEXT_MESSAGE_CONTENT" for e in events) and model.calls == []
    session = (await client.get(f"/api/flows/sessions/{sid}")).json()
    assert session["values"] == {"billing_found": "yes"}

    await run(client, sid)                                     # the start still works after a quiet event
    model.add("[go guide_project] Open Projects in the left menu.")
    await run(client, sid, "sure")
    model.add("[] Nice, that worked. Want to invite a teammate?")
    events = await run(client, sid, duetEvent={"name": "project_created", "values": {"project_created": "yes"}})
    assert "Nice, that worked." in "".join(e.get("delta", "") for e in events)
    # the event moved the flow on to inviting (billing, settled before the start, waits its turn)
    assert [e for e in events if e["type"] == "STATE_SNAPSHOT"][-1]["snapshot"]["node"] == "guide_invite"

    r = await client.post("/api/flows/run", json={"threadId": sid, "runId": "x", "state": {}, "tools": [], "context": [],
                                                   "messages": [], "forwardedProps": {"duetEvent": {"name": " "}}})
    assert r.status_code == 400


# ---- the site key -----------------------------------------------------------------------------------------

@pytest.fixture
def sites(embed_sites_in_memory):
    return embed_sites_in_memory


async def test_site_key_picks_the_agent_and_checks_the_origin(client, sites):
    sites.create(AGENT, key="open")
    sites.create(AGENT, origins=["https://app.example.com/"], key="locked")
    sites.create("nope", key="broken")

    r = await client.get("/api/embed/config", params={"key": "open"})
    assert r.status_code == 200
    name = "Tidewell onboarding guide (website embed)"
    assert r.json() == {"agent_id": AGENT, "name": name, "title": name,   # no title set: the agent's name
                        "channels": ["chat", "voice"], "voice": True, "page_tokens": page.TOKEN_BUDGET}
    assert (await client.get("/api/embed/config", params={"key": "nope"})).status_code == 404
    assert (await client.get("/api/embed/config", params={"key": "broken"})).status_code == 404
    locked = {"key": "locked"}
    assert (await client.get("/api/embed/config", params=locked, headers={"origin": "https://evil.example"})).status_code == 403
    assert (await client.get("/api/embed/config", params=locked, headers={"origin": "https://app.example.com"})).status_code == 200


def test_the_shipped_seed_file_names_the_onboarding_agent(sites):
    from duet.flows.sites import SEED_FILE
    assert sites.seed(SEED_FILE) == ["demo-dashboard"] and sites.seed(SEED_FILE) == []   # once only
    site = sites.get("demo-dashboard")
    assert site["agent_id"] == AGENT and site["title"]


async def test_the_builder_adds_edits_and_removes_an_agents_websites(client, sites):
    base = f"/api/flows/builder/agents/{AGENT}/sites"
    r = await client.post(base, json={"title": "Setup help", "origins": ["https://app.example.com/", " "]})
    assert r.status_code == 201
    site = r.json()
    assert site["origins"] == ["https://app.example.com"] and len(site["key"]) >= 16
    assert (await client.post(base, json={"origins": ["app.example.com"]})).status_code == 400
    assert (await client.post("/api/flows/builder/agents/nope/sites", json={})).status_code == 404
    r = await client.put(f"/api/flows/builder/sites/{site['key']}", json={"title": "Help", "origins": []})
    assert r.json()["title"] == "Help" and r.json()["origins"] == []
    assert [s["key"] for s in (await client.get(base)).json()["sites"]] == [site["key"]]
    assert (await client.delete(f"/api/flows/builder/sites/{site['key']}")).status_code == 204
    assert (await client.get(base)).json()["sites"] == []
    assert (await client.delete(f"/api/flows/builder/sites/{site['key']}")).status_code == 404


# ---- voice: the page socket carries the page, events and pointing ------------------------------------------

class FakeRTVI:
    async def interrupt_bot(self):
        self.interrupted = True


class FakeWorker:
    def __init__(self):
        self.rtvi, self.queued = FakeRTVI(), []

    async def flush_pipeline(self):
        return True

    async def queue_frames(self, frames):
        self.queued.extend(frames)


class FakeSocket:
    def __init__(self):
        self.sent = []

    async def send_json(self, data):
        self.sent.append(data)


async def test_a_call_sees_the_page_answers_events_and_points_on_the_page():
    model = ScriptedModel("[go guide_project; point e2] It's in the left menu.")
    events = FlowEvents()
    conv = FlowConversation(load_flow(resolve(AGENT)), "voice", stream=model, on_event=events)
    brain = FlowBrain(conv, events)
    session = CallSession(call_id="c1", settings=load_settings(), context=LLMContext())
    session.worker, session.flow = FakeWorker(), flow_call.FlowPage("Tide", brain)
    events.deliver = flow_call.deliver_to(session)
    socket, lines = FakeSocket(), []
    await session.hub.attach(socket)
    session.record = lambda *a: lines.append(a)

    session.flow.see(PROJECTS_PAGE)
    assert conv.state.page["path"] == "/demo-dashboard/projects"
    await said(conv.start())
    await said(conv.send("yes"))
    await events.flush()
    assert {"type": "page_action", "action": "highlight", "ref": "e2", "name": "Projects",
            "path": "/demo-dashboard/projects"} in socket.sent

    await session.page_event("project_created", {"project_created": "yes"})
    assert session.worker.rtvi.interrupted
    [frame] = session.worker.queued
    assert isinstance(frame, FlowAppEventFrame) and frame.event == "project_created"
    assert lines[-1][:3] == ("user", "event", "project_created")


def test_a_declared_event_brings_its_own_values_and_the_prompt_says_what_events_mean():
    model = ScriptedModel("[go guide_project] Let's make your first project.", "[] Nice. Next, invite a teammate.")
    conv, _ = conversation(model)
    asyncio.run(said(conv.start()))
    asyncio.run(said(conv.send("create a project")))
    asyncio.run(said(conv.event("project_created")))    # the website sent no values
    assert conv.state.values()["project_created"] == "yes" and conv.state.node == "guide_invite"
    system = model.calls[-1]["system"]
    assert "# What the website reports" in system and "- teammate_invited: an invite to a teammate went out" in system


def test_app_events_are_checked_against_the_variables():
    from duet.flows.flow_config import ConfigError
    raw = json.loads(resolve(AGENT).read_text())
    raw["events"] = [{"id": "Bad Id", "description": "", "sets": {}},
                     {"id": "x", "description": "x", "sets": {"nope": "1", "billing_found": "maybe"}},
                     {"id": "x", "description": "again", "sets": {}}]
    with pytest.raises(ConfigError) as e:
        load_flow(raw)
    text = "; ".join(e.value.errors)
    for bit in ("id must be lower_snake_case", "'description' is required", "unknown variable 'nope'",
                "'maybe' is not one of billing_found's options", "app event x: duplicate id"):
        assert bit in text
