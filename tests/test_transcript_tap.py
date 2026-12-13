"""UserTranscriptTap: interim transcripts go to the live log, finished ones to the page."""
import asyncio

from pipecat.frames.frames import InterimTranscriptionFrame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection

from duet.processors import UserTranscriptTap


class Page:
    def __init__(self):
        self.said = []

    async def user_said(self, text):
        self.said.append(text)


def run(frames):
    page, partials = Page(), []
    tap = UserTranscriptTap(page, on_partial=partials.append)

    async def push(frame, direction=FrameDirection.DOWNSTREAM):
        pass
    tap.push_frame = push

    async def go():
        for f in frames:
            await tap.process_frame(f, FrameDirection.DOWNSTREAM)
    asyncio.run(go())
    return page.said, partials


def test_interim_goes_to_live_log_only():
    said, partials = run([InterimTranscriptionFrame("my screen", "u", "t"),
                          InterimTranscriptionFrame("my screen says alert", "u", "t"),
                          TranscriptionFrame("my screen says alert", "u", "t")])
    assert [p["text"] for p in partials] == ["my screen", "my screen says alert"]
    assert all(p["type"] == "partial" and p["role"] == "user" for p in partials)
    assert said == ["my screen says alert"]


def test_blank_interim_ignored():
    _, partials = run([InterimTranscriptionFrame("  ", "u", "t")])
    assert partials == []
