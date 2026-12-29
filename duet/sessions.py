"""One live call and everything attached to it.

``CallSession`` is the single place a call's state lives: its Pipecat context (the
transcript the flow reads its turns from), its companion hub, its user photos. Text typed
on the page becomes a user turn in that one context, the same way speech does, so voice and
page never drift apart; a tap or a form goes to the flow (``PageFlow``).
``SessionRegistry`` only creates, finds and ends sessions.
"""

from __future__ import annotations

import asyncio
import secrets
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from loguru import logger

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    LLMConfigureOutputFrame,
    LLMMessagesAppendFrame,
    LLMRunFrame,
    TTSTextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.aggregators.llm_context import LLMContext

from duet.companion import CompanionHub
from duet.config import Settings
from duet.images import prepare_photo
from duet.pairing import PairingCodes
from duet.turns import words

PAGE_TAG = "[On the page]"  # tells the model this turn was typed, tapped or sent, not spoken
PHOTO_TAG = "[Photo from the user]"
SHOWN_TAG = "[Shown on the page]"
OLD_PHOTO_NOTE = "[An earlier photo from the user was here. It is no longer attached; rely on what was said about it.]"


def note(text: str) -> dict:
    """A system event the agent should know about, as a user-role message."""
    return {"role": "user", "content": f"[Note: {text}]"}


class PageFlow(Protocol):
    """A flow agent's side of the page (duet/flows/voice/call.py): the page shows the flow's components,
    and a tap there is a submit to the flow, not a message for an LLM."""
    name: str

    async def page_opened(self) -> None: ...
    def page_closed(self) -> None: ...
    def submit_frames(self, values: dict) -> list: ...
    def see(self, page) -> None: ...
    def event_frames(self, name: str, values: dict) -> list: ...
    def accept(self, action) -> tuple[dict, dict] | None: ...
    def ending(self) -> tuple[str, str]: ...     # how the call ended and at which step (duet/history.py)


@dataclass
class CallSession:
    call_id: str
    settings: Settings
    context: LLMContext
    hub: CompanionHub = field(default_factory=CompanionHub)
    worker: object | None = None  # PipelineWorker, set once the pipeline is built
    agent_id: str = ""
    channel: str = "voice"
    bot_speaking: bool = False
    bot_replies: int = 0          # times the bot started speaking, to tell whether a reply came
    user_speaking: bool = False   # the caller is mid-turn (a confirmed turn, not held backchannel)
    _waits: set = field(default_factory=set)  # pending photo-reply checks (kept so they aren't collected)
    bot_words: set[str] = field(default_factory=set)  # words of what the bot is saying now (echo check)
    photos: dict[str, bytes] = field(default_factory=dict)
    # The page is not a call transcript: the agent's words appear there only
    # when it is answering something the user did on the page.
    answering_page: bool = False
    # Writes a line of the conversation history: (role, kind, text, data). Set by duet/runtime.py.
    record: Callable[..., None] = lambda *args: None
    # Live event listeners (the demo page's log): each gets every event dict ``emit`` sends.
    listeners: list[Callable[[dict], None]] = field(default_factory=list)
    flow: PageFlow | None = None  # the flow agent on the call (set by duet/flows/voice/call.py)

    def emit(self, event: dict) -> None:
        """Tell live listeners what just happened (a turn, a lookup, a tool call). Never raises."""
        for listener in self.listeners:
            try:
                listener(event)
            except Exception as e:
                logger.warning(f"[EVENTS] listener failed: {e}")

    # ---- PageOutput (used by ShowSplitter / UserTranscriptTap) ----
    @property
    def page_connected(self) -> bool:
        return self.hub.connected

    async def agent_said(self, reply_id: int, text: str, done: bool) -> None:
        if self.answering_page:
            await self.hub.send({"type": "agent", "reply_id": reply_id, "text": text, "done": done})

    async def agent_showed(self, reply_id: int, block_id: int, content: str, done: bool) -> None:
        await self.hub.send({"type": "show", "reply_id": reply_id, "block_id": block_id,
                             "content": content, "done": done})
        if done and content:
            self.record("agent", "show", content)
            # Pipecat's assistant aggregator keeps only what was spoken, so without
            # this the agent never sees its own cards and drifts into promising
            # things "on the page" without showing them.
            self.context.add_message({"role": "assistant", "content": f"{SHOWN_TAG}\n{content}"})

    async def user_said(self, text: str) -> None:
        """A spoken turn: it stays off the page, and the agent's answer to it is spoken."""
        self.answering_page = False

    # ---- input from the page ----
    async def page_text(self, text: str, via: str) -> None:
        """A typed message or a tapped choice: a user turn that answers now."""
        await self.hub.send({"type": "user", "via": via, "text": text})
        self.record("user", via, text)
        await self._interrupt()
        await self._page_turn({"role": "user", "content": f"{PAGE_TAG} {text}"})

    async def page_submit(self, values: dict) -> None:
        """A tap or a form on a flow agent's page: the agent stops talking, the flow settles the values
        and answers. Ignored on a session with no flow."""
        if self.flow is None:
            return
        self.record("user", "submit", "; ".join(f"{k}: {v}" for k, v in values.items()), {"values": values})
        self.answering_page = True
        await self._interrupt()
        await self._queue(*self.flow.submit_frames(values))

    async def page_event(self, name: str, values: dict) -> None:
        """The website a flow agent is embedded in reported something ("project_created"): like a submit,
        the agent stops talking, the flow settles the values and answers."""
        if self.flow is None:
            return
        self.record("user", "event", name, {"values": values})
        self.answering_page = True
        await self._interrupt()
        await self._queue(*self.flow.event_frames(name, values))

    async def page_photo(self, data: bytes, caption: str) -> str:
        jpeg, size = prepare_photo(data, self.settings.photo_max_side)
        photo_id = uuid.uuid4().hex[:12]
        self.photos[photo_id] = jpeg
        await self.hub.send({"type": "user", "via": "photo", "text": caption, "photo_id": photo_id})
        self.record("user", "photo", caption, {"photo_id": photo_id})
        await self._interrupt()
        self._retire_old_photos()
        # The caption is the agent's own [[photo: ...]] request. Saying so keeps the
        # model from reading it as the user's claim about what the photo shows.
        text = f"{PAGE_TAG} {PHOTO_TAG}" + (f" (sent in reply to your request: {caption})" if caption else "")
        message = await LLMContext.create_image_message(format="image/jpeg", size=size, image=jpeg, text=text)
        if self.user_speaking:
            # The caller is talking as the photo lands. Answering it now and their words a moment
            # later gives two replies to the same thing, so their turn answers both.
            await self._page_turn(message, run_llm=False)
            task = asyncio.create_task(self._answer_if_unanswered(self.bot_replies))
            self._waits.add(task)
            task.add_done_callback(self._waits.discard)
        else:
            await self._page_turn(message)
        logger.info(f"[PHOTO] {size[0]}x{size[1]} {len(jpeg) // 1024}KB added to the context")
        return photo_id

    async def _answer_if_unanswered(self, replies_before: int) -> None:
        """Answer a photo held for the caller's turn if that turn brought no reply
        (a turn that was only noise, for example)."""
        while self.user_speaking:
            await asyncio.sleep(0.1)
        await asyncio.sleep(self.settings.photo_reply_wait_s)
        if self.bot_replies == replies_before and not (self.user_speaking or self.bot_speaking):
            await self._queue(LLMRunFrame())

    async def _page_turn(self, message: dict, run_llm: bool = True) -> None:
        """Queue a turn that came from the page and let the agent answer it.

        By default the answer is still spoken: people often talk and type details
        (an order number, an email) on the side, and expect a spoken reply.
        ``typed_reply=page_only`` writes the answer instead.
        """
        self.answering_page = True
        append = LLMMessagesAppendFrame(messages=[message], run_llm=run_llm)
        if self.settings.typed_reply == "page_only":
            await self._queue(LLMConfigureOutputFrame(skip_tts=True), append, LLMConfigureOutputFrame(skip_tts=False))
        else:
            await self._queue(append)

    async def page_attached(self) -> None:
        """The page connected: the flow puts its components there (there is no LLM to tell)."""
        self.emit({"type": "page", "connected": True})
        if self.flow is not None:
            await self.flow.page_opened()

    async def show_dropped(self) -> None:
        """A <show> block arrived with no page open (ShowSplitter). A flow shows things as components,
        not <show> blocks, so this is only logged."""
        logger.warning(f"[SHOW] {self.call_id}: a <show> block with no page open")

    async def page_detached(self) -> None:
        if self.hub.connected:
            return
        self.emit({"type": "page", "connected": False})
        if self.flow is not None:
            self.flow.page_closed()

    # ---- helpers ----
    def _retire_old_photos(self) -> None:
        """Keep at most ``photo_keep_last`` photos in the context, counting the one being added."""
        messages = self.context.get_messages()
        photo_idx = [i for i, m in enumerate(messages) if _is_photo(m)]
        surplus = len(photo_idx) - (self.settings.photo_keep_last - 1)
        if surplus <= 0:
            return
        for i in photo_idx[:surplus]:
            messages[i] = {"role": "user", "content": OLD_PHOTO_NOTE}
        self.context.set_messages(messages)

    async def _interrupt(self) -> None:
        """Stop the agent mid-sentence, as a spoken barge-in would, then let the
        interrupted reply settle into the context before the new turn lands."""
        if self.worker is None:
            return
        await self.worker.rtvi.interrupt_bot()
        await self.worker.flush_pipeline()

    async def _queue(self, *frames) -> None:
        if self.worker is None:
            raise RuntimeError("call pipeline not running")
        await self.worker.queue_frames(list(frames))


def _is_photo(message) -> bool:
    content = message.get("content") if isinstance(message, dict) else None
    return isinstance(content, list) and any(
        isinstance(p, dict) and PHOTO_TAG in str(p.get("text", "")) for p in content)


class SpeakingTracker(BaseObserver):
    """Keeps ``session.bot_speaking``, ``user_speaking``, ``bot_replies`` and the words of the bot's current utterance current."""

    def __init__(self, session: CallSession, **kwargs):
        super().__init__(**kwargs)
        self._session = session

    async def on_push_frame(self, data: FramePushed):
        if isinstance(data.frame, BotStartedSpeakingFrame):
            self._session.bot_speaking = True
            self._session.bot_replies += 1
            self._session.bot_words = set()
        elif isinstance(data.frame, BotStoppedSpeakingFrame):
            self._session.bot_speaking = False
        elif isinstance(data.frame, TTSTextFrame):
            self._session.bot_words |= set(words(data.frame.text))
        elif isinstance(data.frame, UserStartedSpeakingFrame):
            self._session.user_speaking = True
        elif isinstance(data.frame, UserStoppedSpeakingFrame):
            self._session.user_speaking = False


class SessionRegistry:
    def __init__(self, settings: Settings, codes: PairingCodes):
        self._settings = settings
        self.codes = codes
        self._sessions: dict[str, CallSession] = {}
        self._page_tokens: dict[str, str] = {}  # token -> call_id

    def create(self, context: LLMContext, *, agent_id: str = "", channel: str = "voice") -> CallSession:
        session = CallSession(call_id=uuid.uuid4().hex[:12], settings=self._settings, context=context,
                              agent_id=agent_id, channel=channel)
        self._sessions[session.call_id] = session
        return session

    def page_token(self, call_id: str) -> str:
        """A token for the page of a conversation the caller started themselves (a chat): no code needed."""
        token = secrets.token_urlsafe(24)
        self._page_tokens[token] = call_id
        return token

    def get(self, call_id: str) -> CallSession | None:
        return self._sessions.get(call_id)

    def join(self, code: str, client: str) -> tuple[str, str]:
        """Redeem a pairing code -> (call_id, page token). Raises ``JoinRefused``."""
        call_id = self.codes.redeem(code, client)
        return call_id, self.page_token(call_id)

    def by_token(self, token: str) -> CallSession | None:
        call_id = self._page_tokens.get(token)
        return self._sessions.get(call_id) if call_id else None

    async def end(self, call_id: str) -> None:
        session = self._sessions.pop(call_id, None)
        self.codes.revoke(call_id)
        self._page_tokens = {t: c for t, c in self._page_tokens.items() if c != call_id}
        if session:
            await session.hub.send({"type": "call_ended"})
