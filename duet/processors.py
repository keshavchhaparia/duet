"""Pipeline processors.

``ShowSplitter`` sends the agent's ``<show>`` blocks to the companion page through
``PageOutput``; the spoken text is mirrored to the page too, and ``<show>`` blocks are
dropped (not stored as shown) while no page is connected.

"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Protocol

from loguru import logger

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    MetricsFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import TTFBMetricsData
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


OPEN, CLOSE = "<show>", "</show>"
_SHOW_BLOCK = re.compile(r"<show>.*?(?:</show>|$)", re.DOTALL)


def spoken_part(text: str) -> str:
    """A reply without its <show> blocks, including one cut off by an interruption, which
    otherwise reached the transcript as "You're good <show>"."""
    return re.sub(r"\s{2,}", " ", _SHOW_BLOCK.sub("", text)).strip()


class PageOutput(Protocol):
    """Where the agent's words and cards go on the companion page."""

    @property
    def page_connected(self) -> bool: ...
    async def agent_said(self, reply_id: int, text: str, done: bool) -> None: ...
    async def agent_showed(self, reply_id: int, block_id: int, content: str, done: bool) -> None: ...
    async def user_said(self, text: str) -> None: ...
    async def show_dropped(self) -> None: ...


def _partial_tag_len(text: str, tag: str) -> int:
    """Length of the longest suffix of ``text`` that is a prefix of ``tag``."""
    for n in range(min(len(tag) - 1, len(text)), 0, -1):
        if text.endswith(tag[:n]):
            return n
    return 0


class ShowSplitter(FrameProcessor):
    """One LLM reply -> speech (to TTS) and ``<show>`` blocks (to the page).

    Text inside the tags is marked ``skip_tts``: TTS skips it, the context
    still stores it, so the agent remembers what it showed. Tags split across
    tokens are held back until the next token decides them. A reply generated
    with ``skip_tts`` (a page-only answer to a typed message) is never spoken;
    its conversational part goes to the page as text.
    """

    def __init__(self, page: PageOutput, **kwargs):
        super().__init__(**kwargs)
        self._page = page
        self._reply_id = 0
        self._dropped_in = 0  # last reply whose <show> was dropped
        self._reset()

    def _reset(self):
        self._pending = ""
        self._inside = False
        self._dropping = False  # inside a block we can't show (no page)
        self._block_id = 0
        self._shown = ""
        self._said = ""
        self._text_only = False
        self._dropped_now = False

    async def _speak(self, text: str):
        if not text:
            return
        self._said += text
        if self._text_only:
            await self._keep_silent(text)
        else:
            await self.push_frame(LLMTextFrame(text))
        await self._page.agent_said(self._reply_id, self._said.strip(), done=False)

    async def _keep_silent(self, text: str):
        """Into the context, not into TTS."""
        if text:
            frame = LLMTextFrame(text)
            frame.skip_tts = True
            await self.push_frame(frame)

    async def _show(self, text: str, done: bool):
        if self._dropping:
            return
        self._shown += text
        await self._keep_silent(text)
        if text or done:
            await self._page.agent_showed(self._reply_id, self._block_id, self._shown.strip(), done)

    async def _open_block(self):
        self._block_id += 1
        self._shown = ""
        self._inside = True
        self._dropping = not self._page.page_connected
        if self._dropping:
            logger.warning("[SHOW] model used <show> with no page connected; dropped")
            self._dropped_now = True
        else:
            await self._keep_silent(OPEN)

    async def _close_block(self):
        if not self._dropping:
            await self._keep_silent(CLOSE)
        await self._show("", done=True)
        self._inside = self._dropping = False

    async def _route(self, final: bool = False):
        while self._pending:
            tag = CLOSE if self._inside else OPEN
            idx = self._pending.find(tag)
            if idx >= 0:
                head, self._pending = self._pending[:idx], self._pending[idx + len(tag):]
                if self._inside:
                    await self._show(head, done=False)
                    await self._close_block()
                else:
                    await self._speak(head)
                    await self._open_block()
                continue
            hold = 0 if final else _partial_tag_len(self._pending, tag)
            text, self._pending = self._pending[: len(self._pending) - hold], self._pending[len(self._pending) - hold:]
            if self._inside:
                await self._show(text, done=False)
            else:
                await self._speak(text)
            break

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMTextFrame) and direction == FrameDirection.DOWNSTREAM:
            self._text_only = bool(frame.skip_tts)
            self._pending += frame.text
            await self._route()
            return

        if isinstance(frame, LLMFullResponseStartFrame):
            self._reset()
            self._reply_id += 1
        elif isinstance(frame, LLMFullResponseEndFrame):
            await self._route(final=True)
            if self._inside:  # the model forgot to close the block
                await self._close_block()
            if self._said.strip():
                await self._page.agent_said(self._reply_id, self._said.strip(), done=True)
            # The caller just heard about a page they can't see. Tell the agent at once so it
            # can put that right; not twice in a row, so a reply to the note can't loop.
            if self._dropped_now and self._dropped_in != self._reply_id - 1:
                self._dropped_in = self._reply_id
                await self._page.show_dropped()
            self._reset()
        elif isinstance(frame, InterruptionFrame):
            if self._said.strip():
                await self._page.agent_said(self._reply_id, self._said.strip(), done=True)
            self._reset()

        await self.push_frame(frame, direction)


class UserTranscriptTap(FrameProcessor):
    """Mirrors what the user said by voice onto the companion page, and sends the transcript of
    a turn still in progress to ``on_partial`` (the demo log shows it growing as they speak)."""

    def __init__(self, page: PageOutput, on_partial: Callable[[dict], None] | None = None, **kwargs):
        super().__init__(**kwargs)
        self._page = page
        self._on_partial = on_partial

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, InterimTranscriptionFrame) and frame.text.strip() and self._on_partial:
            self._on_partial({"type": "partial", "role": "user", "text": frame.text.strip()})
        elif isinstance(frame, TranscriptionFrame) and frame.text.strip():
            await self._page.user_said(frame.text.strip())
        await self.push_frame(frame, direction)


class TurnLatencyLogger(BaseObserver):
    """End of the user's spoken turn -> first bot audio, per turn, with the LLM's and the
    TTS's time to first byte inside it. ``on_turn`` gets each turn's figures (the live log)."""

    def __init__(self, on_turn=None, **kwargs):
        super().__init__(**kwargs)
        self._on_turn = on_turn
        self._turn_end: float | None = None
        self._ttfb: dict[str, float] = {}

    async def on_push_frame(self, data: FramePushed):
        if data.direction != FrameDirection.DOWNSTREAM:
            return
        frame = data.frame
        if isinstance(frame, UserStoppedSpeakingFrame):
            self._turn_end = time.monotonic()
            self._ttfb = {}
        elif isinstance(frame, MetricsFrame) and self._turn_end is not None:
            for m in frame.data:
                stage = _stage(m.processor)
                if isinstance(m, TTFBMetricsData) and stage and stage not in self._ttfb:
                    self._ttfb[stage] = m.value
        elif isinstance(frame, BotStartedSpeakingFrame) and self._turn_end is not None:
            total = time.monotonic() - self._turn_end
            logger.info(f"[LATENCY] end of turn -> first audio: {total:.3f}s")
            if self._on_turn:
                self._on_turn({"type": "latency", "total_ms": round(total * 1000),
                               **{f"{k}_ttfb_ms": round(v * 1000) for k, v in self._ttfb.items()}})
            self._turn_end = None


def _stage(processor: str) -> str | None:
    """Which stage a metrics source is, by its processor's class name ("CartesiaTTSService#0").
    By suffix, because "STTService" contains "tts" once lowercased."""
    name = processor.split("#")[0]
    return "llm" if "LLM" in name else "tts" if name.endswith("TTSService") else None
