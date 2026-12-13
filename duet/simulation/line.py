"""An in-memory phone line between two pipelines: what one side says is what the other hears.

Each side has a ``LineTransport``. Its output writes the side's speech into the other side's
``Earpiece`` at real-time pace (like a speaker playing it); its input reads its own earpiece
on a fixed clock (like a microphone), sending silence when nobody is talking. So speech-to-text,
turn-taking and barge-in on both sides behave as on a real call, with no audio device, no
WebRTC and no UDP: the whole call runs inside the server.

``on_audio`` hears both sides as they speak, for a listener (the demo page plays it).
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

from pipecat.frames.frames import InputAudioRawFrame, OutputAudioRawFrame, StartFrame
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams

BYTES_PER_SAMPLE = 2  # 16-bit mono PCM


class Earpiece:
    """Audio waiting to be heard by one side: written by the other side's speaker, read by this mic."""

    def __init__(self):
        self._buf = bytearray()

    def write(self, pcm: bytes) -> None:
        self._buf += pcm

    def read(self, n: int) -> bytes:
        """The next ``n`` bytes, padded with silence when less is waiting."""
        chunk = bytes(self._buf[:n])
        del self._buf[:n]
        return chunk + bytes(n - len(chunk))


class _Mic(BaseInputTransport):
    def __init__(self, earpiece: Earpiece, params: TransportParams, frame_ms: int):
        super().__init__(params)
        self._earpiece = earpiece
        self._frame_ms = frame_ms
        self._clock: asyncio.Task | None = None

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)
        if self._clock is None:
            self._clock = self.create_task(self._tick())

    async def _tick(self):
        rate = self.sample_rate
        n = rate * self._frame_ms // 1000 * BYTES_PER_SAMPLE
        step = self._frame_ms / 1000
        next_at = time.monotonic()
        while True:
            await self.push_audio_frame(InputAudioRawFrame(audio=self._earpiece.read(n), sample_rate=rate,
                                                           num_channels=1))
            next_at += step  # an absolute schedule: no drift over a long call
            await asyncio.sleep(max(0.0, next_at - time.monotonic()))

    async def _stop_clock(self):
        if self._clock:
            await self.cancel_task(self._clock)
            self._clock = None

    async def stop(self, frame):
        await self._stop_clock()
        await super().stop(frame)

    async def cancel(self, frame):
        await self._stop_clock()
        await super().cancel(frame)


class _Speaker(BaseOutputTransport):
    def __init__(self, far_end: Earpiece, params: TransportParams, on_audio: Callable[[bytes], None]):
        super().__init__(params)
        self._far_end = far_end
        self._on_audio = on_audio
        self._next_at = 0.0

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        self._far_end.write(frame.audio)
        self._on_audio(frame.audio)
        # Play at real-time pace: the other side hears it as it is said, and an interruption
        # cuts it off where a listener would.
        duration = len(frame.audio) / (frame.sample_rate * BYTES_PER_SAMPLE)
        now = time.monotonic()
        self._next_at = max(self._next_at, now) + duration
        await asyncio.sleep(max(0.0, self._next_at - now - duration))
        return True


class LineTransport(BaseTransport):
    """One side's end of the line: hears ``earpiece``, speaks into ``far_end``."""

    def __init__(self, earpiece: Earpiece, far_end: Earpiece, *, sample_rate: int, frame_ms: int = 20,
                 on_audio: Callable[[bytes], None] = lambda pcm: None):
        super().__init__()
        params = TransportParams(audio_in_enabled=True, audio_out_enabled=True,
                                 audio_in_sample_rate=sample_rate, audio_out_sample_rate=sample_rate)
        self._input = _Mic(earpiece, params, frame_ms)
        self._output = _Speaker(far_end, params, on_audio)

    def input(self) -> _Mic:
        return self._input

    def output(self) -> _Speaker:
        return self._output


def line(*, sample_rate: int, frame_ms: int = 20, on_agent_audio=lambda pcm: None,
         on_caller_audio=lambda pcm: None) -> tuple[LineTransport, LineTransport]:
    """Both ends of one line: (the agent's end, the caller's end)."""
    agent_ear, caller_ear = Earpiece(), Earpiece()
    return (LineTransport(agent_ear, caller_ear, sample_rate=sample_rate, frame_ms=frame_ms, on_audio=on_agent_audio),
            LineTransport(caller_ear, agent_ear, sample_rate=sample_rate, frame_ms=frame_ms,
                          on_audio=on_caller_audio))
