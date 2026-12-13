import asyncio

from pipecat.frames.frames import LLMMessagesAppendFrame, LLMRunFrame
from pipecat.processors.aggregators.llm_context import LLMContext

from duet.config import load_settings
from duet.sessions import OLD_PHOTO_NOTE, PHOTO_TAG, CallSession, SessionRegistry, _is_photo
from duet.pairing import PairingCodes


class FakeRTVI:
    def __init__(self):
        self.interrupts = 0

    async def interrupt_bot(self):
        self.interrupts += 1


class FakeWorker:
    def __init__(self):
        self.rtvi = FakeRTVI()
        self.queued = []

    async def flush_pipeline(self):
        return True

    async def queue_frames(self, frames):
        self.queued.extend(frames)

    async def cancel(self):
        self.cancelled = True


def _session(monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, str(v))
    s = CallSession(call_id="c1", settings=load_settings(), context=LLMContext())
    s.worker = FakeWorker()
    return s


def _png():
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (0, 120, 200)).save(buf, format="PNG")
    return buf.getvalue()


async def test_typed_text_interrupts_and_becomes_a_user_turn(monkeypatch):
    s = _session(monkeypatch)
    await s.page_text("done, next?", via="text")
    assert s.worker.rtvi.interrupts == 1
    frame = s.worker.queued[-1]
    assert isinstance(frame, LLMMessagesAppendFrame) and frame.run_llm
    assert frame.messages == [{"role": "user", "content": "[On the page] done, next?"}]
    assert s.hub.history[-1] == {"type": "user", "via": "text", "text": "done, next?"}


async def test_page_shows_replies_to_page_turns_but_not_the_voice_call(monkeypatch):
    s = _session(monkeypatch)
    await s.user_said("my AC is warm")             # spoken: not on the page
    await s.agent_said(1, "Let me check.", done=True)
    assert s.hub.history == []
    await s.page_text("done, next?", via="text")    # typed: its answer goes on the page
    await s.agent_said(2, "Great, step two.", done=True)
    await s.user_said("okay")                       # back to voice
    await s.agent_said(3, "Nice.", done=True)
    agent_texts = [e["text"] for e in s.hub.history if e["type"] == "agent"]
    assert agent_texts == ["Great, step two."]


async def test_cards_always_reach_the_page(monkeypatch):
    s = _session(monkeypatch)
    await s.user_said("show me")
    await s.agent_showed(1, 1, "1. Step", done=True)
    assert s.hub.history[-1]["type"] == "show"


async def test_finished_card_is_remembered_in_context_once(monkeypatch):
    s = _session(monkeypatch)
    await s.agent_showed(1, 1, "1. St", done=False)
    await s.agent_showed(1, 1, "1. Step one", done=True)
    assert s.context.get_messages() == [{"role": "assistant", "content": "[Shown on the page]\n1. Step one"}]


async def test_page_only_mode_wraps_the_turn_in_skip_tts(monkeypatch):
    s = _session(monkeypatch, DUET_TYPED_REPLY="page_only")
    await s.page_text("hi", via="text")
    kinds = [type(f).__name__ for f in s.worker.queued]
    assert kinds == ["LLMConfigureOutputFrame", "LLMMessagesAppendFrame", "LLMConfigureOutputFrame"]


async def test_only_last_n_photos_stay_attached(monkeypatch):
    s = _session(monkeypatch, DUET_PHOTO_KEEP_LAST=2)
    for i in range(3):
        await s.page_photo(_png(), f"photo {i}")
        # what the user aggregator would do with the queued frame:
        s.context.add_messages(s.worker.queued[-1].messages)
    messages = s.context.get_messages()
    assert sum(_is_photo(m) for m in messages) == 2
    assert messages[0] == {"role": "user", "content": OLD_PHOTO_NOTE}
    assert len(s.photos) == 3  # the page can still show all of them


async def test_photo_sent_while_the_caller_talks_gets_one_reply(monkeypatch):
    # Live tamper call: the photo landed mid-turn and was answered, then the caller's turn
    # ended and was answered too: two near-identical replies. Their turn now answers both.
    s = _session(monkeypatch, DUET_PHOTO_REPLY_WAIT_S=0.05)
    s.user_speaking = True
    await s.page_photo(_png(), "the terminal's screen")
    assert s.worker.queued[-1].run_llm is False
    s.user_speaking = False
    s.bot_replies += 1  # the caller's turn was answered
    await asyncio.sleep(0.2)
    assert not any(isinstance(f, LLMRunFrame) for f in s.worker.queued)


async def test_held_photo_is_answered_if_the_turn_brings_no_reply(monkeypatch):
    s = _session(monkeypatch, DUET_PHOTO_REPLY_WAIT_S=0.05)
    s.user_speaking = True
    await s.page_photo(_png(), "the terminal's screen")
    s.user_speaking = False  # the turn ended without a reply
    await asyncio.sleep(0.3)
    assert isinstance(s.worker.queued[-1], LLMRunFrame)


async def test_photo_with_the_caller_quiet_is_answered_at_once(monkeypatch):
    s = _session(monkeypatch)
    await s.page_photo(_png(), "the terminal's screen")
    assert s.worker.queued[-1].run_llm is True


async def test_registry_join_and_end(monkeypatch):
    settings = load_settings()
    reg = SessionRegistry(settings, PairingCodes(length=6, ttl_s=60, max_failures=5, failure_window_s=60))
    s = reg.create(LLMContext())
    code = reg.codes.issue(s.call_id)
    call_id, token = reg.join(code, "ip")
    assert call_id == s.call_id and reg.by_token(token) is s
    await reg.end(s.call_id)
    assert reg.by_token(token) is None and reg.get(s.call_id) is None
    assert s.hub.history[-1] == {"type": "call_ended"}


class FakeFlow:
    name = "Front desk"

    def __init__(self):
        self.events = []

    async def page_opened(self):
        self.events.append("opened")

    def page_closed(self):
        self.events.append("closed")

    def submit_frames(self, values):
        return [("submit", values)]

    def accept(self, action):
        return None


async def test_page_opening_and_closing_go_to_the_flow_not_to_a_model(monkeypatch):
    s = _session(monkeypatch)
    s.flow = FakeFlow()
    await s.page_attached()
    await s.page_detached()
    assert s.flow.events == ["opened", "closed"]
    assert s.worker.queued == []          # nothing is queued for an LLM: the flow has the page


async def test_a_tap_on_the_page_is_a_submit_to_the_flow(monkeypatch):
    s = _session(monkeypatch)
    s.flow = FakeFlow()
    lines = []
    s.record = lambda *a: lines.append(a)
    await s.page_submit({"visit": "cleaning"})
    assert s.worker.rtvi.interrupts == 1 and s.answering_page
    assert s.worker.queued == [("submit", {"visit": "cleaning"})]
    assert lines[0][:3] == ("user", "submit", "visit: cleaning")


async def test_a_session_without_a_flow_ignores_taps(monkeypatch):
    s = _session(monkeypatch)
    await s.page_submit({"visit": "cleaning"})
    await s.page_attached()
    assert s.worker.queued == []


def test_join_url_defaults_to_the_join_page_and_can_be_named(monkeypatch):
    from duet.config import load_settings
    monkeypatch.setenv("DUET_PUBLIC_BASE_URL", "https://duet.help/")
    monkeypatch.delenv("DUET_JOIN_URL", raising=False)
    assert load_settings().join_url == "https://duet.help/join"
    monkeypatch.setenv("DUET_JOIN_URL", "https://duet.help")   # a front page that takes the code itself
    assert load_settings().join_url == "https://duet.help"
