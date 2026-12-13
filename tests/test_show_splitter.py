"""ShowSplitter: one LLM reply becomes speech and page cards.

Shown text must never reach TTS but must stay in the context, tags may arrive
split across tokens, the page gets the card while it streams, and nothing is
"shown" while no page is connected.
"""

from pipecat.frames.frames import LLMFullResponseEndFrame, LLMFullResponseStartFrame, LLMTextFrame
from pipecat.tests.utils import run_test

from duet.processors import ShowSplitter, _partial_tag_len


class FakePage:
    def __init__(self, connected=True):
        self.page_connected = connected
        self.said, self.shown, self.users = [], [], []
        self.dropped = 0

    async def agent_said(self, reply_id, text, done):
        self.said.append((reply_id, text, done))

    async def agent_showed(self, reply_id, block_id, content, done):
        self.shown.append((reply_id, block_id, content, done))

    async def user_said(self, text):
        self.users.append(text)

    async def show_dropped(self):
        self.dropped += 1


def _reply(*tokens, skip_tts=False):
    frames = [LLMFullResponseStartFrame()]
    for t in tokens:
        f = LLMTextFrame(t)
        f.skip_tts = skip_tts
        frames.append(f)
    return frames + [LLMFullResponseEndFrame()]


async def _run(page, *tokens, skip_tts=False):
    down, _ = await run_test(ShowSplitter(page), frames_to_send=_reply(*tokens, skip_tts=skip_tts))
    spoken = "".join(f.text for f in down if isinstance(f, LLMTextFrame) and not f.skip_tts)
    silent = "".join(f.text for f in down if isinstance(f, LLMTextFrame) and f.skip_tts)
    return spoken, silent


async def test_split_tags_across_tokens_and_stream_card():
    page = FakePage()
    spoken, silent = await _run(page, "I've put the steps on the page. <sh", "ow>1. Turn it o",
                                "ff\n2. Wait</sh", "ow> Ready?")
    assert spoken == "I've put the steps on the page.  Ready?"
    assert silent == "<show>1. Turn it off\n2. Wait</show>"  # kept for the context, tags included
    assert page.shown[-1] == (1, 1, "1. Turn it off\n2. Wait", True)
    assert any(not done for *_, done in page.shown)  # streamed before it closed
    assert page.said[-1] == (1, "I've put the steps on the page.  Ready?", True)


async def test_plain_reply_is_spoken_and_mirrored():
    page = FakePage()
    spoken, silent = await _run(page, "Sure, ", "one moment.")
    assert (spoken, silent, page.shown) == ("Sure, one moment.", "", [])
    assert page.said[-1] == (1, "Sure, one moment.", True)


async def test_angle_bracket_that_is_not_a_tag_is_spoken():
    page = FakePage()
    spoken, _ = await _run(page, "Use a value <", "10 here.")
    assert spoken == "Use a value <10 here." and page.shown == []


async def test_unclosed_block_is_closed_at_end_of_reply():
    page = FakePage()
    spoken, silent = await _run(page, "Here: <show>1-800-555-0142")
    assert spoken == "Here: "
    assert silent == "<show>1-800-555-0142</show>"
    assert page.shown[-1][-1] is True


async def test_no_page_means_block_is_dropped_not_spoken_or_stored():
    page = FakePage(connected=False)
    spoken, silent = await _run(page, "Okay. <show>1. secret steps</show> Let's go.")
    assert spoken == "Okay.  Let's go."
    assert silent == "" and page.shown == []


async def test_two_blocks_get_separate_ids():
    page = FakePage()
    await _run(page, "A <show>one</show> B <show>two</show>")
    finals = [(b, c) for _, b, c, done in page.shown if done]
    assert finals == [(1, "one"), (2, "two")]


async def test_page_only_reply_is_never_spoken():
    page = FakePage()
    spoken, silent = await _run(page, "Here you go. ", "<show>1-800-555-0142</show>", skip_tts=True)
    assert spoken == ""
    assert page.said[-1] == (1, "Here you go.", True)
    assert page.shown[-1][2] == "1-800-555-0142"


def test_partial_tag_len():
    assert _partial_tag_len("abc <sh", "<show>") == 3
    assert _partial_tag_len("abc", "<show>") == 0
    assert _partial_tag_len("x</sho", "</show>") == 5


async def test_a_dropped_show_tells_the_agent_once_not_in_a_loop():
    page = FakePage(connected=False)
    frames = (_reply("It's on the page. <show>1. Off</show>")          # reply 1: dropped -> note
              + _reply("Opening it. <show>1. Off</show>")              # reply 2 answers the note: no note
              + _reply("Sure.")                                         # reply 3: nothing dropped
              + _reply("<show>steps</show>"))                           # reply 4: dropped again -> note
    await run_test(ShowSplitter(page), frames_to_send=frames)
    assert page.dropped == 2


async def test_shown_with_the_page_open_sends_no_note():
    page = FakePage()
    await _run(page, "Here. <show>1. Off</show>")
    assert page.dropped == 0
