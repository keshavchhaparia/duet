"""Run one simulated call: an AI caller and a flow agent on one in-memory line, until either hangs up.

Everything the demo page needs goes through ``send``:
    bytes   audio as it is spoken: one byte for the speaker (AGENT or CALLER), then 16-bit
            mono PCM at ``sim_sample_rate``
    dict    events: the call starting and ending, plus every live event of the agent's session
            (turns, tool calls, knowledge lookups, latency, the pairing code, the page connecting)

The caller sees what the flow shows on the companion page (its components) as notes in its context, the way
a person would read their phone, so it can say "okay, I can see it". It answers by voice; it does not tap.
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from urllib.parse import urlparse

from loguru import logger

from pipecat.workers.runner import WorkerRunner

from duet.flows import a2ui
from duet.flows.voice.brain import FlowStartFrame
from duet.flows.voice.call import flow_voice_worker, page_code
from duet.runtime import Runtime, run_worker
from duet.simulation.caller import PHOTO_SENT, Caller
from duet.simulation.line import line
from duet.simulation.scenarios import Scenario

AGENT, CALLER = 0, 1
SPEECH_WAIT_MAX_S = 15  # never wait longer than this for that silence

Send = Callable[[dict | bytes], None]


async def simulate(flow: dict, scenario: Scenario, rt: Runtime, send: Send) -> str:
    """Run the call with a flow agent (duet/flows/voice/call.py); returns why it ended."""
    settings = rt.settings
    agent_end, caller_end = line(sample_rate=settings.sim_sample_rate,
                                 on_agent_audio=lambda pcm: send(bytes([AGENT]) + pcm),
                                 on_caller_audio=lambda pcm: send(bytes([CALLER]) + pcm))
    worker, session = flow_voice_worker(agent_end, flow, rt, test=True)
    caller = Caller(scenario, caller_end, settings,
                    send_photo=_photo_sender(session, settings.scenarios_dir / "photos" / scenario.photo)
                    if scenario.photo else None)
    pending: set[asyncio.Task] = set()

    def tell_caller(text: str) -> None:
        task = asyncio.create_task(caller.notice(text))
        pending.add(task)
        task.add_done_callback(pending.discard)

    def on_event(event: dict) -> None:
        send(event)
        if event["type"] == "flow" and event["event"] == "components" and session.page_connected:
            tell_caller(f"Your phone screen now shows:\n{on_screen(event['items'])}")
        elif event["type"] == "page" and event["connected"]:
            shown = session.flow.screen.open() if session.flow is not None else []
            tell_caller("You opened the link on your phone and typed the code. The support page is open."
                        + (f" It shows:\n{on_screen(shown)}" if shown else ""))

    session.listeners.append(on_event)
    send({"type": "call", "call_id": session.call_id, "agent": flow["name"], "scenario": scenario.id,
          "sample_rate": settings.sim_sample_rate, "caller_model": settings.caller_model,
          "public_host": urlparse(settings.public_base_url).netloc,
          "gate_threshold": settings.kb_gate_threshold})
    logger.info(f"[SIM] {session.call_id}: scenario {scenario.id} with flow agent {flow['id']}")

    async def agent_run():
        # The line is connected from the start, so the flow speaks first as soon as it runs. A flow with a
        # screen offers its page as a real call does; the demo's phone joins with the code.
        if flow["screen"]:
            page_code(session, rt)
        await worker.queue_frames([FlowStartFrame()])
        await run_worker(worker, session, rt)

    agent_task = asyncio.create_task(agent_run())
    caller_task = asyncio.create_task(_run_caller(caller))
    hung_up = asyncio.create_task(caller.hung_up.wait())
    voice_failed = asyncio.create_task(caller.voice_failed.wait())
    reason = "time limit"
    try:
        done, _ = await asyncio.wait({agent_task, caller_task, hung_up, voice_failed},
                                     timeout=settings.sim_max_minutes * 60, return_when=asyncio.FIRST_COMPLETED)
        if voice_failed in done:
            reason = f"the caller's voice failed: {caller.error}"
            logger.error(f"[SIM] {session.call_id}: {reason}")
        elif hung_up in done:
            reason = "caller hung up"
            await _until_quiet(lambda: caller.speaking or session.bot_speaking, settings.sim_hangup_settle_s)
            await asyncio.sleep(settings.sim_hangup_grace_s)
        elif agent_task in done:
            reason = "agent ended the call"
        elif caller_task in done:
            reason = "caller stopped"
    finally:
        await caller.worker.cancel()
        if session.worker is not None:
            await session.worker.cancel()
        for task in (agent_task, caller_task, hung_up, voice_failed, *pending):
            task.cancel()
        await asyncio.gather(agent_task, caller_task, hung_up, voice_failed, *pending, return_exceptions=True)
        logger.info(f"[SIM] {session.call_id}: ended ({reason})")
    send({"type": "ended", "reason": reason, "call_id": session.call_id})
    return reason


def on_screen(items: list[dict]) -> str:
    """What a flow's components look like to someone reading their phone: one line each."""
    lines = []
    for item in items:
        parts = [item.get("title") or "", item.get("text") or ""]
        if item.get("options"):
            parts.append("buttons: " + ", ".join(a2ui.label(o) for o in item["options"]))
        elif item["type"] in ("form", "date"):
            parts.append("fields to fill in: " + ", ".join(a2ui.field_name(f) for f in item.get("fields", [])))
        if item.get("url"):
            parts.append(item["url"])
        lines.append("- " + ". ".join(p for p in parts if p))
    return "\n".join(lines)


async def _run_caller(caller: Caller) -> None:
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(caller.worker)
    await runner.run()


async def _until_quiet(speaking: Callable[[], bool], settle_s: float) -> None:
    """Wait until both sides have been silent for a moment, so neither goodbye is cut off
    (the caller often hangs up while the agent is still saying its own)."""
    deadline = time.monotonic() + SPEECH_WAIT_MAX_S
    quiet_since = time.monotonic()
    while time.monotonic() < deadline:
        if speaking():
            quiet_since = time.monotonic()
        elif time.monotonic() - quiet_since >= settle_s:
            return
        await asyncio.sleep(0.1)


def _photo_sender(session, path):
    """The caller's send_photo: the scenario's picture goes through the page's own upload path,
    so the agent sees it exactly as it would a real caller's photo."""
    async def send() -> str:
        if not session.page_connected:
            return "not sent: the support page isn't open on your phone"
        await session.page_photo(path.read_bytes(), "")
        return PHOTO_SENT
    return send
