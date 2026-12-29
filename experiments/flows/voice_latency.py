"""Time to first text: the flow brain vs one LLM service with the same prompt, on the same machine and model.

Each brain runs in a Pipecat pipeline as it does on a call, minus speech: a caller turn goes in as the user
aggregator's LLMContextFrame (the transcript Flux would have committed), and the clock stops at the first
LLMTextFrame out, the moment TTS could start. A few scripted caller turns per run, real model requests.

    flow     FlowBrain on a flow agent (default bright_smile_dental), tools from their mocks
    single   Duet's LLM service with the same flow's global prompt as one prompt, same caller turns

Knowledge lookups are left out of both (no Quarry needed): the dental agent does not search, and the
single-prompt brain has no retrieval, so the numbers compare the brains alone. For the flow
brain the engine's own timing splits each turn: the model's first token, the notes bracket closing (no word
can be spoken before it), and the first text.

    uv run --env-file ~/Documents/duet/.env python experiments/flows/voice_latency.py [runs] [brains]
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

from loguru import logger
from pipecat.frames.frames import EndFrame, LLMContextFrame, LLMFullResponseEndFrame, LLMTextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.workers.runner import WorkerRunner

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from duet.runtime import llm_service  # noqa: E402
from duet.flows.common import client  # noqa: E402
from duet.flows.conversation import FlowConversation  # noqa: E402
from duet.flows.flow_config import llm_options, load_flow, resolve  # noqa: E402
from duet.flows.graph_turn import openai_stream  # noqa: E402
from duet.flows.mocks import mock_tool  # noqa: E402
from duet.flows.voice.brain import FlowBrain, FlowEvents, FlowStartFrame  # noqa: E402

FLOW = os.getenv("LATENCY_FLOW", "bright_smile_dental")
TURN_TIMEOUT_S = float(os.getenv("LATENCY_TURN_TIMEOUT_S", "30"))
DENTAL_TURNS = ["Hi, I'd like to book a cleaning.", "Maria Gonzalez.", "Yes, that's right.",
                "Just a regular cleaning.", "Tuesday works.", "The first one is fine.", "Yes, please book it."]


class FirstText(FrameProcessor):
    """At the end of the pipeline: notes when each reply's first text arrives and when the reply ends."""

    def __init__(self):
        super().__init__()
        self.first: float | None = None
        self.text = ""
        self.done = asyncio.Event()

    def reset(self) -> None:
        self.first, self.text = None, ""
        self.done = asyncio.Event()

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMTextFrame):
            self.first = self.first or time.perf_counter()
            self.text += frame.text
        elif isinstance(frame, LLMFullResponseEndFrame):
            self.done.set()
        await self.push_frame(frame, direction)


async def measure(brain: FrameProcessor, turns: list[str], start_frame=None) -> list[float]:
    """Ms from each caller turn entering the brain to its first text out."""
    probe = FirstText()
    worker = PipelineWorker(Pipeline([brain, probe]), cancel_on_idle_timeout=False)
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    running = asyncio.create_task(runner.run())
    await asyncio.sleep(0.5)  # the StartFrame reaches every processor
    context, out = LLMContext(), []
    if start_frame is not None:
        await worker.queue_frames([start_frame])
        await asyncio.wait_for(probe.done.wait(), TURN_TIMEOUT_S)
        context.add_message({"role": "assistant", "content": probe.text})
    for words in turns:
        probe.reset()
        context.add_message({"role": "user", "content": words})
        t0 = time.perf_counter()
        await worker.queue_frames([LLMContextFrame(context)])
        try:
            await asyncio.wait_for(probe.done.wait(), TURN_TIMEOUT_S)
        except asyncio.TimeoutError:
            logger.warning(f"no reply to {words!r}")
            continue
        if probe.first is not None:
            out.append((probe.first - t0) * 1000)
        context.add_message({"role": "assistant", "content": probe.text})
        print(f"  {words!r} -> {probe.text.strip()[:70]!r} ({out[-1]:.0f} ms)" if probe.first else "  (no text)")
    await worker.queue_frames([EndFrame()])
    await running
    return out


BREAKDOWN: list[dict] = []  # the flow brain's turns: model_first_ms, notes_ms, first_text_ms, mode
REQUESTS: list[int] = []    # this turn's model requests so far: ms to each one's first token


def timed(stream):
    """The engine's model stream, noting when each request's first token arrives (ms after the request)."""
    def call(system, messages, model):
        async def gen():
            t0, first = time.perf_counter(), True
            async for delta in stream(system, messages, model):
                if first:
                    first = False
                    REQUESTS.append(round((time.perf_counter() - t0) * 1000))
                yield delta
        return gen()
    return call


def flow_brain(flow: dict) -> FlowBrain:
    events = FlowEvents()

    def on_event(event):
        events(event)
        if event["type"] == "agent":  # the end of one reply, with the engine's timing for it
            t = event["timing"]
            BREAKDOWN.append({"model_first_ms": REQUESTS[0] if REQUESTS else None, "notes_ms": t.get("notes_ms"),
                              "first_text_ms": t.get("first_text_ms"), "mode": t.get("mode"),
                              "model_calls": t.get("model_calls", 0)})
            REQUESTS.clear()
    stream = timed(openai_stream(client(), options=lambda m: llm_options(flow, m)))
    conv = FlowConversation(flow, "voice", stream=stream, tool=mock_tool, on_event=on_event)
    return FlowBrain(conv, events, end_on_handoff=False)


async def run_brain(name: str, flow: dict) -> list[float]:
    if name == "flow":
        return await measure(flow_brain(flow), DENTAL_TURNS, FlowStartFrame())
    return await measure(llm_service(flow["llm"]["model"], flow["global_prompt"]), DENTAL_TURNS)


def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, round(q * (len(s) - 1)))]


async def main(runs: int, brains: list[str]) -> None:
    logger.remove()
    logger.add(sys.stderr, level=os.getenv("LATENCY_LOG_LEVEL", "WARNING"), diagnose=False)  # INFO shows each turn's notes and mode
    flow = load_flow(resolve(FLOW))
    results: dict[str, list[float]] = {b: [] for b in brains}
    for i in range(runs):
        for name in brains:  # interleaved, so a slow minute of the API hits every brain alike
            print(f"run {i + 1} {name}")
            results[name] += await run_brain(name, flow)
    print(f"\nmodel {flow['llm']['model']}, {runs} runs, ms from caller turn to first text")
    for name, values in results.items():
        if values:
            print(f"{name:7} n={len(values):3}  p50 {pct(values, 0.5):6.0f}  p90 {pct(values, 0.9):6.0f}")
    print_breakdown([b for b in BREAKDOWN if b["model_calls"] and b["first_text_ms"] is not None])


def print_breakdown(turns: list[dict]) -> None:
    """The flow brain's turns by how the engine handled them (graph_turn: speak, ack, redo)."""
    if not turns:
        return
    print("\nflow turns by mode, engine timing in ms from the reply's start (p50 / p90):")
    for mode in sorted({b["mode"] for b in turns}):
        group = [b for b in turns if b["mode"] == mode]
        cells = []
        for key in ("model_first_ms", "notes_ms", "first_text_ms"):
            values = [b[key] for b in group if b[key] is not None]
            cells.append(f"{key} {pct(values, 0.5):.0f} / {pct(values, 0.9):.0f}" if values else f"{key} -")
        print(f"  {mode:6} n={len(group):3}  " + "   ".join(cells))
    print(f"  more than one model request on {sum(b['model_calls'] > 1 for b in turns)} of {len(turns)} turns")


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 2,
                     sys.argv[2].split(",") if len(sys.argv) > 2 else ["flow", "single"]))
