"""The flow test harness (duet/flows/harness): the conversation loop in each mode, checks, metrics, the
results store, compare and the CLI. No network: a fake model answers by what the user last said, a
scripted user plays fixed actions, and a fake judge answers the judges."""

import json

import pytest

from duet.flows.harness import HarnessConfig, ResultsStore, ScriptedUser, cli, run_tests
from duet.flows.harness.checks import channel_judge, code_checks, judge_checks, norm
from duet.flows.harness.compare import compare, format_compare
from duet.flows.harness.metrics import pct, summarize, turn_kind
from duet.flows.harness.store import StoredRun, agent_hash, git_sha
from duet.flows.harness.user import SAY_GOODBYE, Action


def make_agent(**over) -> dict:
    raw = {
        "id": "demo", "name": "Demo Clinic", "global_prompt": "You book visits.",
        "channels": ["voice", "chat"], "screen": True, "start_node_id": "greet",
        "variables": [{"id": "name", "description": "full name"},
                      {"id": "visit", "description": "kind of visit", "type": "enum", "options": ["cleaning", "checkup"]}],
        "nodes": [
            {"id": "greet", "type": "conversation", "collects": ["name"],
             "instruction": {"type": "static_text", "text": "Hi, what's your name?"},
             "edges": [{"id": "g1", "to": "ask_visit", "condition": {"type": "equation", "rules": [["name", "exists"]]}},
                       {"id": "g2", "to": "desk", "condition": {"type": "prompt", "text": "the caller wants a person"}}]},
            {"id": "ask_visit", "type": "conversation", "collects": ["visit"],
             "instruction": {"type": "prompt", "text": "Ask what kind of visit."},
             "components": [{"id": "kind", "type": "buttons", "fills": ["visit"], "title": "Visit"}],
             "edges": [{"id": "a1", "to": "booked", "condition": {"type": "equation", "rules": [["visit", "exists"]]}}]},
            {"id": "booked", "type": "end", "say": "You're booked."},
            {"id": "desk", "type": "transfer", "say": "Putting you through.", "destination": "+15550100"},
        ],
        "tests": [{"id": "book", "caller": "Give your name, then book a cleaning.", "facts": {"name": "Ana"},
                   "expect": {"outcome": "booked", "values": {"name": "Ana", "visit": "cleaning"}}},
                  {"id": "person", "caller": "Ask for a person.", "expect": {"outcome": "desk", "values": {}}}],
    }
    raw.update(over)
    return raw


class FakeModel:
    """The agent's model: replies by the first rule whose text is in the user's last message, streamed in
    pieces. Order-free, so it serves any number of conversations at once."""

    def __init__(self, rules: list[tuple[str, str]], default: str = "[] Sorry, could you say that again?"):
        self.rules, self.default, self.calls = rules, default, 0

    def __call__(self, system: str, messages: list[dict], model: str):
        self.calls += 1
        last = messages[-1]["content"] if messages else ""
        reply = next((r for key, r in self.rules if key in last), self.default)

        async def gen():
            for i in range(0, len(reply), 6):
                yield reply[i:i + 6]
        return gen()


BOOKING = [("Ana", "[set name=Ana; go ask_visit] Thanks, Ana. What kind of visit is it?"),
           ("cleaning", "[set visit=cleaning; go booked] Great."),
           ("person", "[go desk] Sure.")]


async def fake_judge(model: str, messages: list[dict], effort: str) -> dict:
    if "audit" in messages[0]["content"]:
        return {"agent_used_latest": True, "ignored_caller": False, "note": ""}
    return {"wrong_turns": 0, "examples": []}


def scripted(*actions):
    """A user factory that hands every conversation its own ScriptedUser, kept for inspection."""
    made = []

    def factory(agent, test, mode):
        made.append(ScriptedUser([dict(a) for a in actions]))
        return made[-1]
    factory.made = made
    return factory


def config(tmp_path, **over) -> HarnessConfig:
    return HarnessConfig(**{"max_turns": 8, "concurrency": 2, "data_dir": tmp_path, **over})


async def run(tmp_path, modes, user, tests=("book",), rules=BOOKING, **kw):
    return await run_tests(make_agent(), modes, 1, list(tests), config=config(tmp_path, **kw.pop("cfg", {})),
                           llm=fake_judge, stream=FakeModel(rules), user=user, sha=lambda: "abc1234", **kw)


# ---- the loop, per mode -----------------------------------------------------------------------

async def test_chat_user_taps_buttons_and_the_booking_passes(tmp_path):
    user = scripted({"action": "say", "text": "Ana"}, {"action": "use", "values": {"visit": "cleaning"}})
    summary = await run(tmp_path, ["chat"], user)
    row = summary.rows[0]
    assert row["pass"], row
    assert row["outcome"] == "booked" and row["values"]["visit"] == "cleaning"
    assert row["components_shown"] == 1 and row["components_used"] == 1
    assert row["transcript"][3]["used"] == {"visit": "cleaning"}
    assert row["stopped"] == "agent_ended"
    # A chat user sees what is on its screen from the start.
    seen = user.made[0].seen
    assert seen[0].screen == [] and seen[1].screen[0]["id"] == "kind"
    assert summary.metrics["chat"]["components_used"] == 1


async def test_a_refused_tap_is_explained_and_the_user_tries_again(tmp_path):
    """As the page shows why it refused a tap, the user is told and gets one more go (a half-filled form
    once ended the whole conversation)."""
    user = scripted({"action": "say", "text": "Ana"}, {"action": "use", "values": {"visit": "root canal"}},
                    {"action": "use", "values": {"visit": "cleaning"}})
    row = (await run(tmp_path, ["chat"], user)).rows[0]
    retry = user.made[0].seen[2]
    assert "did not take that: pick one of the choices" in retry.nudge
    assert row["unusable_uses"] == 1 and row["components_used"] == 1 and row["pass"], row


PICKED = [{"id": "visit_picked", "description": "they picked a cleaning on the website", "sets": {"visit": "cleaning"}}]


async def test_a_user_does_things_in_the_website_as_app_events(tmp_path):
    """A website-guide agent waits for what the person does on the site; a simulated user could only say it
    did, so those values were never set and every such case failed (e2e sweep, setup_guide, 2026-12-13)."""
    user = scripted({"action": "say", "text": "Ana"}, {"action": "do", "event": "nope"},
                    {"action": "do", "event": "visit_picked"})
    summary = await run_tests(make_agent(events=PICKED), ["voice"], 1, ["book"], config=config(tmp_path),
                              llm=fake_judge, stream=FakeModel(BOOKING), user=user, sha=lambda: "abc1234")
    row = summary.rows[0]
    assert "The website has no 'nope'. You can do: visit_picked." in user.made[0].seen[2].nudge
    assert {"role": "user", "text": "(did in the website: visit_picked)", "did": "visit_picked"} in row["transcript"]
    assert row["values"]["visit"] == "cleaning" and row["outcome"] == "booked" and row["app_events"] == 1, row


def test_only_an_agent_with_app_events_offers_the_do_action():
    from duet.flows.harness.user import SimulatedUser
    from duet.flows.flow_config import load_flow
    test = make_agent()["tests"][0]
    plain = SimulatedUser(load_flow(make_agent()), test, "chat", llm=fake_judge, model="m", effort="low").system(True)
    site = SimulatedUser(load_flow(make_agent(events=PICKED)), test, "chat", llm=fake_judge, model="m", effort="low").system(True)
    assert '"action": "do"' not in plain and "using the website" not in plain
    assert '"action": "do"' in site and "- visit_picked: they picked a cleaning on the website" in site
    assert "whatever the agent says is on it" in site, "it cannot see the site, so it takes the agent's word for it"
    assert Action.parse({"action": "do"}).kind == "end" and Action.parse({"action": "do", "event": "x"}).event == "x"


async def test_voice_user_has_no_screen_and_a_tap_falls_back_to_words(tmp_path):
    user = scripted({"action": "say", "text": "Ana"},
                    {"action": "use", "values": {"visit": "cleaning"}, "text": "a cleaning please"})
    summary = await run(tmp_path, ["voice"], user)
    row = summary.rows[0]
    assert all(v.screen is None for v in user.made[0].seen)
    assert row["unusable_uses"] == 1 and row["components_used"] == 0 and row["components_shown"] == 0
    assert row["transcript"][-2] == {"role": "user", "text": "a cleaning please"}
    assert row["pass"], row


async def test_screen_user_sees_the_page_only_once_the_agent_mentions_it(tmp_path):
    quiet = scripted({"action": "say", "text": "Ana"}, {"action": "use", "values": {"visit": "cleaning"}})
    row = (await run(tmp_path, ["screen"], quiet)).rows[0]
    # The page showed the buttons, but the agent never said so: the user never saw them, and its tap was dropped.
    assert row["components_shown"] == 1 and row["components_used"] == 0 and row["unusable_uses"] == 1
    assert all(v.screen is None for v in quiet.made[0].seen) and row["screen_seen_at"] is None

    mentioned = [("Ana", "[set name=Ana; go ask_visit] Thanks. I've put the options on your screen, which visit is it?"),
                 *BOOKING[1:]]
    told = scripted({"action": "say", "text": "Ana"}, {"action": "use", "values": {"visit": "cleaning"}})
    row = (await run(tmp_path, ["screen"], told, rules=mentioned)).rows[0]
    assert told.made[0].seen[0].screen is None
    assert told.made[0].seen[1].screen[0]["id"] == "kind"
    assert row["screen_seen_at"] == 1 and row["components_used"] == 1 and row["pass"], row


async def test_a_user_that_hangs_up_is_asked_once_to_say_goodbye(tmp_path):
    user = scripted({"action": "end"}, {"action": "end"})
    row = (await run(tmp_path, ["voice"], user)).rows[0]
    seen = user.made[0].seen
    assert len(seen) == 2 and seen[0].nudge == "" and seen[1].nudge == SAY_GOODBYE
    assert row["stopped"] == "user_ended" and row["outcome"] is None
    assert row["checks"]["outcome"] is False and not row["pass"]


async def test_a_conversation_is_cut_off_at_max_turns(tmp_path):
    user = scripted(*[{"action": "say", "text": "hmm"}] * 10)
    row = (await run(tmp_path, ["voice"], user, cfg={"max_turns": 3})).rows[0]
    assert row["stopped"] == "max_turns" and row["user_turns"] == 3
    assert len(row["latency_ms"]) == 3   # one per reply to the user; the opening is not counted


async def test_transfer_outcome_and_every_mode_in_one_run(tmp_path):
    user = scripted({"action": "say", "text": "a person please"})
    summary = await run(tmp_path, ["voice", "chat", "screen"], user, tests=("person",))
    assert [r["mode"] for r in summary.rows] == ["voice", "chat", "screen"]
    assert all(r["pass"] and r["outcome"] == "desk" for r in summary.rows), summary.rows
    assert set(summary.metrics) == {"voice", "chat", "screen"}


# ---- the run: errors, callbacks, the store ----------------------------------------------------

async def test_a_broken_conversation_is_a_failed_row_not_a_failed_run(tmp_path):
    def broken(system, messages, model):
        raise RuntimeError("model down")
    user = scripted({"action": "say", "text": "Ana"})
    summary = await run_tests(make_agent(), ["voice"], 2, ["book"], config=config(tmp_path), llm=fake_judge,
                              stream=broken, user=user, sha=lambda: None)
    assert len(summary.rows) == 2 and all("model down" in r["error"] for r in summary.rows)
    assert summary.metrics["voice"]["errors"] == 2 and summary.metrics["voice"]["passed"] == 0


async def test_on_result_may_be_sync_or_async_and_rows_are_stored_as_they_finish(tmp_path):
    store = ResultsStore(tmp_path / "runs")
    got = []

    async def on_result(row):
        got.append(row["mode"])
        # The row is already on disk when the callback runs.
        assert store.load(store.runs()[0]["run_id"]).rows[-1]["mode"] == row["mode"]

    user = scripted({"action": "say", "text": "a person please"})
    summary = await run(tmp_path, ["voice", "chat"], user, tests=("person",), on_result=on_result, store=store)
    assert sorted(got) == ["chat", "voice"]
    stored = store.load(summary.meta["run_id"])
    assert stored.meta["agent_hash"] == summary.meta["agent_hash"] and stored.meta["git_sha"] == "abc1234"
    assert stored.meta["models"]["agent"] == "gpt-4.1" and stored.meta["tests"] == ["person"]
    assert len(stored.rows) == 2 and summary.path == store.path_of(summary.meta["run_id"])
    got.clear()
    await run(tmp_path, ["voice"], user, tests=("person",), on_result=lambda row: got.append(row["test"]))
    assert got == ["person"]


async def test_bad_requests_are_refused_before_anything_runs(tmp_path):
    user = scripted()
    with pytest.raises(ValueError, match="no test 'nope'"):
        await run(tmp_path, ["voice"], user, tests=("nope",))
    with pytest.raises(ValueError, match="unknown mode 'fax'"):
        await run(tmp_path, ["fax"], user)
    voice_only = make_agent(channels=["voice"], screen=False)
    for mode, message in (("chat", "does not run in chat"), ("screen", "has no screen")):
        with pytest.raises(ValueError, match=message):
            await run_tests(voice_only, [mode], config=config(tmp_path), llm=fake_judge, user=user)
    bad_persona = make_agent()
    bad_persona["tests"][0]["persona"] = {"urgency": "frantic"}
    with pytest.raises(ValueError, match="persona urgency 'frantic'"):
        await run_tests(bad_persona, ["voice"], config=config(tmp_path), llm=fake_judge, user=user)
    assert user.made == []


def test_store_round_trip_listing_and_hashes(tmp_path):
    store = ResultsStore(tmp_path)
    for run_id in ("20261201T000000Z-demo-aaaa", "20261202T000000Z-demo-bbbb"):
        f = store.open({"run_id": run_id, "agent_hash": "h", "modes": ["voice"], "runs": 1})
        f.add({"mode": "voice", "test": "t", "pass": True})
    assert [m["run_id"] for m in store.runs()] == ["20261202T000000Z-demo-bbbb", "20261201T000000Z-demo-aaaa"]
    loaded = store.load(str(tmp_path / "20261201T000000Z-demo-aaaa.jsonl"))
    assert loaded.meta["run_id"].endswith("aaaa") and loaded.rows == [{"mode": "voice", "test": "t", "pass": True}]
    with pytest.raises(FileNotFoundError):
        store.load("missing")

    agent = make_agent()
    edited_test = {**agent, "tests": []}
    edited_prompt = {**agent, "global_prompt": "You book visits, quickly."}
    assert agent_hash(agent) == agent_hash(edited_test) != agent_hash(edited_prompt)
    assert git_sha(tmp_path) is None   # not a git checkout


# ---- checks and metrics -----------------------------------------------------------------------

def test_code_checks_compare_loosely_and_count_turns():
    expect = {"outcome": "booked", "values": {"phone": "415-555-0142", "name": "Sam Lee"}, "max_turns": 4}
    checks = code_checks(expect, "booked", {"phone": "4155550142", "name": "sam lee."}, user_turns=5)
    assert checks == {"outcome": True, "value:phone": True, "value:name": False, "max_turns": False}
    assert norm("Sam Lee") == "samlee" and norm(None) == ""
    assert judge_checks({"agent_used_latest": True, "ignored_caller": True}) == {"latest_used": True, "no_ignore": False}


async def test_channel_judge_count_is_kept_within_the_agent_replies():
    async def wild(model, messages, effort):
        return {"wrong_turns": 9, "examples": ["a", "b", "c", "d"]}
    transcript = [{"role": "agent", "text": "hi"}, {"role": "user", "text": "yo"}, {"role": "agent", "text": "tap it"}]
    assert await channel_judge(wild, "m", "low", transcript, "voice") == {"wrong_turns": 2, "examples": ["a", "b", "c"]}

    async def junk(model, messages, effort):
        return {"wrong_turns": "many"}
    assert (await channel_judge(junk, "m", "low", transcript, "voice"))["wrong_turns"] == 0


def _row(mode, test, ok, **kw):
    return {"mode": mode, "test": test, "run": 0, "pass": ok, "checks": {}, **kw}


def test_metrics_per_mode():
    rows = [_row("chat", "a", True, agent_turns=4, channel_wrong=1, latency_ms=[100, 300, None], components_shown=2,
                 components_used=1, redo_turns=1, timings=[{"mode": "speak", "first_text_ms": 100},
                                                           {"mode": "ack", "tools": [{"ms": 5}], "first_text_ms": 300},
                                                           {"mode": "opening", "first_text_ms": 1}]),
            _row("chat", "b", False, agent_turns=6, latency_ms=[200], error="boom"),
            _row("voice", "a", True, agent_turns=5, latency_ms=[500])]
    m = summarize(rows)
    assert list(m) == ["voice", "chat"]
    chat = m["chat"]
    assert chat["pass_rate"] == 0.5 and chat["errors"] == 1
    assert chat["channel_wrong_turns"] == 1 and chat["channel_mistake_rate"] == 0.1
    assert chat["first_text_p50_ms"] == 200 and chat["first_text_p90_ms"] == 300
    assert chat["components_shown"] == 2 and chat["components_used"] == 1 and chat["redo_turns"] == 1
    assert chat["by_test"] == {"a": "1/1", "b": "0/1"}
    assert set(chat["by_kind"]) == {"speak", "ack+tool"}
    assert pct([], 0.5) is None and turn_kind({"mode": "redo", "model_calls": 2}) == "redo+2nd_reply"


def test_compare_reports_deltas_and_flips():
    a = StoredRun({"run_id": "A", "agent_hash": "x"},
                  [_row("voice", "t1", True, latency_ms=[100]), _row("voice", "t2", False, latency_ms=[100]),
                   _row("chat", "t1", True), _row("chat", "only_a", True)])
    b = StoredRun({"run_id": "B", "agent_hash": "y"},
                  [_row("voice", "t1", False, latency_ms=[300]), _row("voice", "t2", True, latency_ms=[300]),
                   _row("chat", "t1", True), _row("screen", "t1", True)])
    result = compare(a, b)
    assert result["same"]["agent_hash"] is False
    assert {(f["test"], f["change"]) for f in result["flips"]} == {("t1", "broke"), ("t2", "fixed")}
    assert result["modes"]["voice"]["first_text_p50_ms"] == {"a": 100, "b": 300, "delta": 200}
    assert set(result["modes"]) == {"voice", "chat"}
    assert result["only_in_a"] == ["chat/only_a"] and result["only_in_b"] == ["screen/t1"]
    text = format_compare(result)
    assert "differs in: agent_hash" in text and "broke voice" in text and "(+200)" in text


# ---- the CLI ----------------------------------------------------------------------------------

def test_cli_compare_runs_and_errors(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FF_HARNESS_DIR", str(tmp_path))
    store = ResultsStore(tmp_path)
    for run_id, ok in (("20261201T000000Z-demo-aaaa", True), ("20261202T000000Z-demo-bbbb", False)):
        store.open({"run_id": run_id, "agent_hash": "h", "modes": ["voice"], "runs": 1}).add(_row("voice", "t", ok))
    assert cli.main(["compare", "20261201T000000Z-demo-aaaa", "20261202T000000Z-demo-bbbb"]) == 0
    out = capsys.readouterr().out
    assert "broke voice  t" in out
    assert cli.main(["runs"]) == 0
    assert capsys.readouterr().out.splitlines()[0].startswith("20261202T000000Z-demo-bbbb")
    # Refused before any model is called: the agent has no chat channel.
    assert cli.main(["run", "bright_smile_dental", "--modes", "chat"]) == 2
    assert "does not run in chat" in capsys.readouterr().err
    assert cli.main(["compare", "nope", "nada"]) == 2


async def test_cli_run_prints_the_summary_and_saves_the_run(tmp_path, monkeypatch, capsys):
    """``run`` with the live pieces swapped for fakes: the agent's model and the harness's model call."""
    monkeypatch.setenv("FF_HARNESS_DIR", str(tmp_path))
    agent_file = tmp_path / "demo.json"
    agent_file.write_text(json.dumps(make_agent()))
    real = cli.run_tests

    async def offline(*args, **kwargs):
        return await real(*args, **kwargs, llm=fake_judge, stream=FakeModel(BOOKING),
                          user=scripted({"action": "say", "text": "a person please"}))
    monkeypatch.setattr(cli, "run_tests", offline)
    args = cli.argparse.Namespace(agent=str(agent_file), modes="voice,chat", runs=1, tests="person", model="gpt-x",
                                  reasoning="-", tag="smoke")
    assert await cli._run(args, HarnessConfig.from_env()) == 0
    out = capsys.readouterr().out
    assert "voice: pass_rate=1.0" in out and "chat: pass_rate=1.0" in out and "saved " in out
    meta = ResultsStore(tmp_path).runs()[0]
    assert meta["models"]["agent"] == "gpt-x" and meta["models"]["agent_reasoning"] == "" and meta["tag"] == "smoke"


SITE_PAGES = [
    {"path": "/", "title": "Home", "headings": ["Welcome"], "text": ["Nothing yet."],
     "elements": [{"ref": "e1", "role": "link", "name": "Settings", "where": "nav", "state": []}]},
    {"path": "/settings", "title": "Settings", "headings": ["Settings"], "text": [],
     "elements": [{"ref": "e1", "role": "link", "name": "Settings", "where": "nav", "state": ["current"]},
                  {"ref": "e2", "role": "tab", "name": "Billing", "where": "main", "state": []}]},
]


async def test_a_website_user_starts_on_a_page_and_opens_others_as_the_embed_would(tmp_path):
    """With no page, the agent guessed where things were ("the Billing tab at the top") and the judge failed it
    (setup_guide, 2026-12-13). Now the agent sees the page the user has open; opening one after the agent
    pointed the way gets a reply, as the embed's "navigated" event does, and otherwise changes quietly."""
    systems = []
    model = FakeModel([("Ana", "[set name=Ana; point e1] Open Settings in the left menu."),
                       ("App event: navigated", "[] That's Settings.")])

    def stream(system, messages, m):
        systems.append(system)
        return model(system, messages, m)
    user = scripted({"action": "say", "text": "Ana"}, {"action": "open", "path": "/nope"},
                    {"action": "open", "path": "/settings"}, {"action": "open", "path": "/"})
    summary = await run_tests(make_agent(site_pages=SITE_PAGES), ["chat"], 1, ["book"], config=config(tmp_path),
                              llm=fake_judge, stream=stream, user=user, sha=lambda: "abc1234")
    row, seen = summary.rows[0], user.made[0].seen
    assert seen[0].page["path"] == "/" and "Page: Home (/)" in systems[0]
    assert "The website has no page '/nope'. Its pages: /, /settings." in seen[2].nudge
    said = [m for m in row["transcript"] if m["role"] == "agent"]
    assert said[-2]["text"] == "Open Settings in the left menu." and said[-1]["text"] == "That's Settings."
    assert "Page: Settings (/settings)" in systems[-1] and '"Billing" (main)' in systems[-1]
    # Back home without being pointed there: the page changes, and the agent says nothing.
    assert row["transcript"][-1] == {"role": "user", "text": "(opened in the website: /)", "opened": "/"}
    assert seen[-1].page["path"] == "/" and row["pages_opened"] == 2 and row["unusable_uses"] == 0, row


async def test_a_website_user_filling_the_websites_form_with_use_is_told_how_and_keeps_going(tmp_path):
    """Shown the website's form, users filled it with "use" (the agent's own components), were refused, gave no
    words and the loop ended the conversation before they ever did the app event (setup_guide, 30 of 127)."""
    from duet.flows.harness.user import WEBSITE_USE
    site = make_agent(events=PICKED, site_pages=SITE_PAGES)
    # Voice: nothing of the agent's on screen. Told how website forms work, it uses again: the turn is spent, not
    # the conversation, and it goes on to do the event.
    user = scripted({"action": "say", "text": "Ana"}, {"action": "use", "values": {"project_name": "Reading list"}},
                    {"action": "use", "values": {"project_name": "Reading list"}}, {"action": "do", "event": "visit_picked"})
    row = (await run_tests(site, ["voice"], 1, ["book"], config=config(tmp_path), llm=fake_judge,
                           stream=FakeModel(BOOKING), user=user, sha=lambda: "abc1234")).rows[0]
    assert WEBSITE_USE in user.made[0].seen[2].nudge
    assert row["outcome"] == "booked" and row["app_events"] == 1 and row["stopped"] == "agent_ended", row
    # Chat: refused on screen, it answers the nudge with the "do", which is played, not dropped.
    user = scripted({"action": "say", "text": "Ana"}, {"action": "use", "values": {"project_name": "x"}},
                    {"action": "do", "event": "visit_picked"})
    row = (await run_tests(site, ["chat"], 1, ["book"], config=config(tmp_path), llm=fake_judge,
                           stream=FakeModel(BOOKING), user=user, sha=lambda: "abc1234")).rows[0]
    assert user.made[0].seen[2].nudge.startswith("Your screen did not take that") and WEBSITE_USE in user.made[0].seen[2].nudge
    assert row["outcome"] == "booked" and row["app_events"] == 1, row


def test_a_website_user_with_pages_reads_them_instead_of_taking_the_agents_word():
    from duet.flows.flow_config import load_flow
    from duet.flows.harness.user import SimulatedUser
    test = make_agent()["tests"][0]
    blind = SimulatedUser(load_flow(make_agent(events=PICKED)), test, "chat", llm=fake_judge, model="m", effort="low")
    seeing = SimulatedUser(load_flow(make_agent(site_pages=SITE_PAGES)), test, "chat", llm=fake_judge, model="m", effort="low")
    assert "whatever the agent says is on it" in blind.system(True) and '"action": "open"' not in blind.system(True)
    text = seeing.system(True)
    assert '"action": "open"' in text and "- /settings: Settings" in text and "whatever the agent says" not in text
    assert '"action": "do"' not in text, "no app events, so nothing to do"
    with_dialog = SimulatedUser(load_flow(make_agent(site_pages=[*SITE_PAGES, {**SITE_PAGES[1], "dialog": "Change plan"}])),
                                test, "chat", llm=fake_judge, model="m", effort="low").system(True)
    assert "- /settings (Change plan): Settings" in with_dialog, "a dialog is opened by name, like a page"
    assert "\"use\" action is only for the agent's own buttons and forms" in text
    assert Action.parse({"action": "open"}).kind == "end" and Action.parse({"action": "open", "path": "/x"}).path == "/x"


def test_site_pages_must_be_pages_with_unique_paths():
    from duet.flows.flow_config import ConfigError, load_flow
    assert load_flow(make_agent(site_pages=SITE_PAGES))["site_pages"][1]["path"] == "/settings"
    # The same path with a dialog open is a page of its own: a form a button opens is filled there.
    dialog = {**SITE_PAGES[1], "dialog": "Change plan"}
    assert len(load_flow(make_agent(site_pages=[*SITE_PAGES, dialog]))["site_pages"]) == 3
    for bad, why in (([{"title": "no path"}], "must be a page with a path"), ([SITE_PAGES[0], SITE_PAGES[0]], "duplicate page"),
                     ("nope", "must be a list")):
        with pytest.raises(ConfigError, match=why):
            load_flow(make_agent(site_pages=bad))


def test_action_parse_falls_back_sensibly():
    assert Action.parse({"action": "say", "text": " hi "}).text == "hi"
    assert Action.parse({"action": "dance", "text": "hello"}).kind == "say"
    assert Action.parse({}).kind == "end"
    assert Action.parse({"action": "use", "values": "nope"}).values == {}


async def test_with_a_website_the_screen_is_named_as_the_agents_own_not_the_site():
    """Told "on your screen: nothing to tap", a website user said it could not see the button the agent
    pointed at, and never did the thing (setup_guide rerun, 2026-12-13)."""
    from duet.flows.flow_config import load_flow
    from duet.flows.harness.user import SimulatedUser, UserView
    seen = []

    async def llm(model, messages, effort):
        seen.append(messages)
        return {"action": "say", "text": "ok"}
    test = make_agent()["tests"][0]
    for events in ([], PICKED):
        user = SimulatedUser(load_flow(make_agent(events=events)), test, "chat", llm=llm, model="m", effort="low")
        await user.act(UserView([], []))
    assert seen[0][-1]["content"].startswith("On your screen now:")
    assert seen[1][-1]["content"].startswith("The agent's own buttons and forms (not the website):")
