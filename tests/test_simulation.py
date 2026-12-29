"""Simulated calls: the in-memory line, scenarios, live events, sign-in."""
import asyncio
import base64
from pathlib import Path

import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient

from duet.auth import BasicAuth
from duet.knowledge.chunking import Chunk
from duet.knowledge.prefetch import lookup_event
from duet.processors import _stage
from duet.simulation.line import Earpiece, _Speaker
from duet.simulation.scenarios import load_scenarios

ROOT = Path(__file__).resolve().parent.parent


def test_earpiece_pads_with_silence_and_keeps_order():
    ear = Earpiece()
    ear.write(b"\x01\x02\x03")
    assert ear.read(2) == b"\x01\x02"
    assert ear.read(4) == b"\x03\x00\x00\x00"  # what's left, then silence
    assert ear.read(2) == b"\x00\x00"


async def test_speaker_paces_audio_in_real_time():
    """Written one chunk ahead of playback: 5 chunks of 40 ms take about 160 ms, not 0 and not 200."""
    from pipecat.frames.frames import OutputAudioRawFrame
    from pipecat.transports.base_transport import TransportParams

    far, heard = Earpiece(), []
    speaker = _Speaker(far, TransportParams(audio_out_enabled=True), heard.append)
    chunk = bytes(16000 * 2 * 40 // 1000)  # 40 ms at 16 kHz
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    for _ in range(5):
        await speaker.write_audio_frame(OutputAudioRawFrame(audio=chunk, sample_rate=16000, num_channels=1))
    elapsed = loop.time() - t0
    assert 0.13 < elapsed < 0.25
    assert len(heard) == 5 and far.read(len(chunk) * 5) == chunk * 5


def test_every_shipped_scenario_loads():
    scenarios = load_scenarios(ROOT / "scenarios")
    assert scenarios, "no scenarios shipped"
    for s in scenarios.values():
        assert s.title and s.persona.strip()


def test_missing_scenarios_dir_is_empty(tmp_path):
    assert load_scenarios(tmp_path / "nope") == {}


def test_lookup_event_shape():
    chunk = Chunk("1", "guide.pdf", "Chip reader", "Chip reader\n\nInsert the card chip up.",
                  figures=[{"id": "q-x-1", "description": "", "url": "/f"}])
    ev = lookup_event("used", {"gate": 4.2, "search": 60.1}, 123.4, gate=0.97, queries=["chip card"], chunks=[chunk])
    assert ev["type"] == "retrieval" and ev["total_ms"] == 123 and ev["queries"] == ["chip card"]
    assert ev["hits"] == [{"source": "guide.pdf", "heading": "Chip reader", "text": chunk.text, "figures": ["q-x-1"], "similarity": None}]
    assert lookup_event("skipped", {}, 5)["hits"] == []


@pytest.mark.parametrize("name,stage", [("OpenAIResponsesHttpLLMService#0", "llm"), ("CartesiaTTSService#1", "tts"),
                                        ("DeepgramFluxSTTService#0", None)])
def test_latency_stage_by_processor_name(name, stage):
    assert _stage(name) == stage


def _app(credentials: str) -> TestClient:
    app = FastAPI()

    @app.get("/")
    async def home():
        return {"ok": True}

    @app.websocket("/ws")
    async def ws(socket: WebSocket):
        await socket.accept()
        await socket.send_text("hi")
        await socket.close()

    app.add_middleware(BasicAuth, credentials=credentials)
    return TestClient(app)


def _header(credentials: str) -> dict:
    return {"Authorization": "Basic " + base64.b64encode(credentials.encode()).decode()}


def test_basic_auth_off_when_unset():
    assert _app("").get("/").status_code == 200


def test_basic_auth_asks_for_a_sign_in():
    # TestClient's client address is "testclient", not loopback, so the check applies
    client = _app("demo:s3cret")
    r = client.get("/")
    assert r.status_code == 401 and r.headers["www-authenticate"].startswith("Basic")
    assert client.get("/", headers=_header("demo:wrong")).status_code == 401
    assert client.get("/", headers=_header("demo:s3cret")).status_code == 200


def test_basic_auth_covers_websockets():
    client = _app("demo:s3cret")
    with client.websocket_connect("/ws", headers=_header("demo:s3cret")) as ws:
        assert ws.receive_text() == "hi"
    from starlette.websockets import WebSocketDisconnect
    with pytest.raises(WebSocketDisconnect) as e:
        with client.websocket_connect("/ws") as ws:
            ws.receive_text()
    assert e.value.code == 4401


def test_only_the_demo_endpoints_are_open_to_this_machine():
    """An agent's tools run on this machine, so whatever loopback may reach without a sign-in, they may too."""
    app = FastAPI()

    @app.get("/{path:path}")
    async def any_page(path: str):
        return {"ok": True}
    app.add_middleware(BasicAuth, credentials="demo:s3cret", local_paths=("/api/demo/",))
    local = TestClient(app, client=("127.0.0.1", 5000))
    assert local.get("/api/demo/order-status").status_code == 200
    assert local.get("/api/flows/builder/agents").status_code == 401
    assert local.get("/api/flows/builder/agents", headers=_header("demo:s3cret")).status_code == 200
    assert TestClient(app).get("/api/demo/order-status").status_code == 401


async def test_hang_up_waits_for_both_sides_to_finish(monkeypatch):
    # The caller hung up while the agent was still saying goodbye, cutting it off mid-word.
    import time
    from duet.simulation import call
    started = time.monotonic()
    agent_speaking_until = started + 0.5
    await call._until_quiet(lambda: time.monotonic() < agent_speaking_until, 0.2)
    assert time.monotonic() - started >= 0.6   # 0.5 s of agent speech (seen every 0.1 s), then 0.2 s of quiet


async def test_hang_up_wait_gives_up(monkeypatch):
    import time
    from duet.simulation import call
    monkeypatch.setattr(call, "SPEECH_WAIT_MAX_S", 0.3)
    started = time.monotonic()
    await call._until_quiet(lambda: True, 0.2)
    assert time.monotonic() - started < 1


def test_every_scenario_names_a_voice():
    # One scenario's voice id didn't exist, and the caller was silent for a whole call.
    import re
    from duet.simulation.scenarios import load_scenarios
    uuid = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
    for scenario in load_scenarios(Path(__file__).resolve().parents[1] / "scenarios").values():
        assert uuid.match(scenario.voice), scenario.id


def test_every_scenario_names_its_caller():
    # The demo page labels the transcript and the phone with the caller's name and role.
    for scenario in load_scenarios(ROOT / "scenarios").values():
        assert scenario.caller and scenario.caller_role, scenario.id
        assert scenario.caller.split()[0] in scenario.persona, f"{scenario.id}: persona doesn't use the name"


def test_no_caller_asks_for_the_phone_page():
    # Callers don't know the page exists; the agent offers it. A persona telling the caller to
    # ask for steps on their phone made every demo call look staged.
    for scenario in load_scenarios(ROOT / "scenarios").values():
        assert "ask whether it can send" not in scenario.persona, scenario.id
    assert "Never ask for steps, a link" in (ROOT / "duet" / "prompts" / "caller.md").read_text()


def test_every_scenario_photo_exists():
    for scenario in load_scenarios(ROOT / "scenarios").values():
        if scenario.photo:
            assert (ROOT / "scenarios" / "photos" / scenario.photo).is_file(), scenario.id


async def test_caller_photo_goes_through_the_page_upload(tmp_path):
    from duet.simulation.call import _photo_sender
    photo = tmp_path / "p.jpg"
    photo.write_bytes(b"jpeg")

    class Session:
        page_connected = False
        sent = []
        async def page_photo(self, data, caption):
            self.sent.append((data, caption))

    session = Session()
    send = _photo_sender(session, photo)
    assert (await send()).startswith("not sent")   # the page isn't open yet
    session.page_connected = True
    assert await send() == "sent"
    assert session.sent == [(b"jpeg", "")]


def test_caller_speaks_again_only_when_its_photo_did_not_send():
    from duet.simulation.caller import PHOTO_SENT, photo_result_properties
    assert photo_result_properties(PHOTO_SENT).run_llm is False
    assert photo_result_properties("not sent: the support page isn't open on your phone") is None


def test_scenario_turn_values_are_in_fluxs_range():
    for scenario in load_scenarios(ROOT / "scenarios").values():
        if scenario.eot_threshold is not None:
            assert 0.5 <= scenario.eot_threshold <= 0.9, scenario.id
        if scenario.eot_timeout_ms is not None:
            assert 500 <= scenario.eot_timeout_ms <= 10000, scenario.id


def test_double_charge_story_matches_demo_data():
    """Priya's serial and amount must come back as the double charge, on her card's ending,
    every day: the demo data is seeded by terminal and amount, not the date."""
    import asyncio
    import re
    from duet import demo_tools
    persona = load_scenarios(Path("scenarios"))["tillwave-double-charge"].persona
    serial = re.search(r"serial (\d+)", persona).group(1)
    ending = re.search(r"Visa ending (\d{4})", persona).group(1)
    for day in ("", "2026-12-08", "2027-01-15"):
        r = asyncio.run(demo_tools.transaction_lookup(demo_tools.PaymentQuery(serial_number=serial, amount=42.5, date=day)))
        assert len(r["payments"]) == 2 and all(p["result"] == "approved" for p in r["payments"])
        assert r["payments"][0]["card"] == f"Visa ending {ending}"


def test_every_scenario_has_a_flow_agent_of_its_name():
    """The demo pairs a scenario with the voice flow agent its ``agent`` names; a scenario whose agent is gone
    plays only as a fallback "(written for ...)"."""
    from duet.flows.flow_config import AGENTS_DIR, load_flow
    voice_agents = {f["name"] for f in map(load_flow, AGENTS_DIR.glob("*.json")) if "voice" in f["channels"]}
    for scenario in load_scenarios(ROOT / "scenarios").values():
        assert not scenario.agent or scenario.agent in voice_agents, scenario.id


def test_a_flow_agents_local_tools_are_routes_this_server_serves():
    """A tool url like /api/demo/... is called on this server, so it must be one of its demo routes."""
    from duet.flows.flow_config import AGENTS_DIR, load_flow
    from duet import demo_tools
    routes = {r.path for r in demo_tools.router.routes}
    for flow in map(load_flow, AGENTS_DIR.glob("*.json")):
        for tool in flow["tools"]:
            if tool["url"].startswith("/"):
                assert tool["url"] in routes, (flow["id"], tool["id"])


def test_the_case_tools_reply_fills_the_flows_result_variables():
    """The tamper story's case, as the agent opens it: the demo endpoint's reply has every path the flow reads."""
    import asyncio
    from duet import demo_tools
    from duet.flows.flow_config import AGENTS_DIR, load_flow
    flow = load_flow(AGENTS_DIR / "tillwave_terminal_support.json")
    tool = next(t for t in flow["tools"] if t["id"] == "create_support_case")
    case = demo_tools.CaseRequest(serial_number="20481177", category="tamper_alert", urgent="true",
                                  summary="ALERT IRRUPTION on screen, code ERR 0B8E-71A4-D9C3.", callback_phone="07700900456")
    reply = asyncio.run(demo_tools.support_case(case))
    assert reply["urgent"] is True and reply["response"] == "within 4 business hours"
    assert all(reply.get(path) for path in tool["response_variables"].values())



async def test_speaking_tracker_runs_on_the_callers_speaking_state():
    # SpeakingTracker gained bot_replies (2a4cd15) but the caller's _Speaking did not, so the
    # caller's tracker died on its first reply and left it "speaking" for the rest of the call.
    from pipecat.frames.frames import BotStartedSpeakingFrame, BotStoppedSpeakingFrame, TTSTextFrame
    from pipecat.observers.base_observer import FramePushed
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
    from duet.sessions import SpeakingTracker
    from duet.simulation.caller import _Speaking
    speaking = _Speaking()
    tracker, src = SpeakingTracker(speaking), FrameProcessor()
    for frame in (BotStartedSpeakingFrame(), TTSTextFrame("okay hang on", aggregated_by="word"), BotStoppedSpeakingFrame()):
        await tracker.on_push_frame(FramePushed(source=src, destination=src, frame=frame,
                                                direction=FrameDirection.DOWNSTREAM, timestamp=0))
    assert speaking.bot_replies == 1 and not speaking.bot_speaking and "hang" in speaking.bot_words


def test_the_caller_reads_a_flows_components_off_its_phone():
    from duet.simulation.call import on_screen
    items = [{"type": "buttons", "title": "What is the visit for?", "options": ["cleaning", "check-up"],
              "fields": [{"id": "visit"}]},
             {"type": "form", "title": "Your details", "fields": [{"id": "full_name"}, {"id": "phone"}]},
             {"type": "link", "title": "Directions", "text": "Parking at the back", "url": "https://example.test/map"}]
    assert on_screen(items).splitlines() == [
        "- What is the visit for?. buttons: Cleaning, Check-up",
        "- Your details. fields to fill in: Full name, Phone",
        "- Directions. Parking at the back. https://example.test/map",
    ]
