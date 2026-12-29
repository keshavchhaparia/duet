"""One conversation between a user and an agent, in one mode, until it ends or runs out of turns.

The loop drives anything shaped like ``FlowConversation`` (start / send / submit, ``ended``, ``state``),
made by a ``ConversationFactory``. The default makes the agent's own (agents.py: a flow's or a prompt's) with mocked
tools, so a pass means the engine behaves. A real-audio driver would be another factory: one that speaks
the user's words through TTS onto ``duet.simulation.line`` and yields what STT hears back, exposing the
same methods.

An agent with ``site_pages`` is played inside its website: the conversation sees the first page before it
starts, and an "open" from the user shows the agent the new one. As in the embed (duet-embed.js
``navigated``), opening a page gets a reply only when the agent had just pointed the way (a "navigated" app
event); otherwise the page changes quietly and the user goes on.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

from duet.flows import agents
from duet.flows.common import now_ms
from duet.flows.components import ComponentError, Screen
from duet.flows.conversation import FlowConversation
from duet.flows.graph_turn import Stream, ToolCall
from duet.flows.mocks import mock_tool
from duet.flows.model import ModelFailed, lost_line

from duet.flows.page import page_key

from .user import SAY_GOODBYE, WEBSITE_USE, Action, User, UserView, screen_text

# (agent, mode, on_event) -> a started-but-not-opened conversation
ConversationFactory = Callable[[dict, str, Callable[[dict], None]], FlowConversation]


def flow_conversation(stream: Stream | None = None, tool: ToolCall = mock_tool,
                      values: dict | None = None) -> ConversationFactory:
    """The engine's own conversation. Screen mode is a voice call with its page open from the start; the
    user learns about the page only when the agent mentions it (see ``user.py``). ``values``: what the call
    knows when it starts (as a caller id or a CRM would give it), over each variable's start_value."""
    def make(agent: dict, mode: str, on_event: Callable[[dict], None]) -> FlowConversation:
        conv = agents.conversation(agent, "chat" if mode == "chat" else "voice", stream=stream, tool=tool,
                                   on_event=on_event, values=values)
        if mode == "screen":
            conv.open_screen()
        return conv
    return make


async def or_lost(conv: FlowConversation, pieces: AsyncIterator[str], on_event: Callable[[dict], None],
                  quietly: Callable[[], AsyncIterator[str]] | None = None) -> AsyncIterator[str]:
    """One turn's words. When no model answered (model.py) the turn is lost, not the conversation, as in a real chat or
    call: it goes back to where it was and the person is asked to say it again. ``quietly``: what to do instead for a
    turn they cannot repeat (an app event), with nothing said."""
    before, said = copy.deepcopy(conv.snapshot()), False
    try:
        async for piece in pieces:
            said = True
            yield piece
    except ModelFailed as exc:
        conv.rewind(before)
        on_event({"type": "turn_lost", "node": conv.state.node, "error": str(exc)})
        if quietly is None:
            line = lost_line(conv.agent)
            yield f" {line}" if said else line
        else:
            async for _ in quietly():
                pass


@dataclass
class Played:
    transcript: list[dict]
    events: list[dict]
    latency_ms: list[float | None]    # first text of each reply to the user (the opening is left out)
    user_turns: int
    components_used: int
    ended: dict | None                # the terminal node record, None if the agent never ended
    values: dict
    stopped: str                      # agent_ended | user_ended | max_turns
    screen_seen_at: int | None = None  # screen mode: the user turn from which it knew about the page
    unusable: int = 0                 # "use" actions dropped: nothing on screen matched
    app_events: int = 0               # things the user did in the website, sent as app events
    pages_opened: int = 0             # website pages the user went to (agents with site_pages)


def _use(screen: Screen, values: dict) -> tuple[dict | None, str]:
    """A "use" checked as the page checks a tap: (the values as accepted, "") or (None, why not)."""
    try:
        return screen.answer_fields(dict(values))[1], ""
    except ComponentError as e:
        return None, str(e)


async def play(agent: dict, test: dict, mode: str, user: User, make: ConversationFactory, *,
               max_turns: int, screen_mention: str) -> Played:
    events: list[dict] = []
    conv = make(agent, mode, events.append)
    mention = re.compile(screen_mention, re.IGNORECASE)
    knows_screen = mode == "chat"
    screen_seen_at = 0 if knows_screen else None
    screen = Screen(max_chars=agent["component_inputs"]["max_chars"])   # what the user's screen shows
    transcript: list[dict] = []
    latencies: list[float | None] = []
    user_turns = used = unusable = did = 0
    declared = {e["id"] for e in agent.get("events") or []}
    in_site = bool(declared or agent.get("site_pages"))
    pages = {page_key(p): p for p in agent.get("site_pages") or []}
    page = next(iter(pages.values()), None)    # the website page the user has open
    opened = 0
    pointed = False                             # the agent's latest reply pointed at something on the page
    if page:
        conv.see(page)

    async def agent_says(pieces: AsyncIterator[str], opening: bool = False, quietly=None) -> None:
        nonlocal knows_screen, screen_seen_at, pointed
        start, t0, first, out = len(events), now_ms(), None, ""
        async for text in or_lost(conv, pieces, events.append, quietly):
            if first is None and text.strip():
                first = now_ms() - t0
            out += text
        pointed = any(e["type"] == "page_action" for e in events[start:])
        new = [c for e in events[start:] if e["type"] == "components" for c in screen.follow(e)]
        for e in events[start:]:
            if e["type"] != "components":
                screen.follow(e)
        if not opening:
            latencies.append(first)
        said = out.strip()
        if said:
            # What showed under the reply, for the channel judge (a reply that lists the buttons' choices).
            shown = {"shown": screen_text(new)} if new and mode != "voice" else {}
            lost = {"lost": True} if any(e["type"] == "turn_lost" for e in events[start:]) else {}
            transcript.append({"role": "agent", "text": said, **shown, **lost})
        if mode == "screen" and not knows_screen and mention.search(said):
            knows_screen, screen_seen_at = True, user_turns

    await agent_says(conv.start(), opening=True)
    stopped, nudged = "max_turns", False
    pending: Action | None = None   # what a nudged user did instead, played as its next action
    while user_turns < max_turns:
        if conv.ended:
            stopped = "agent_ended"
            break
        # Copies, so a user that keeps its views sees each as it was.
        visible = [dict(c) for c in screen.open()] if knows_screen and mode != "voice" else None
        act, pending = pending or await user.act(UserView(list(transcript), visible, page=page)), None
        if act.kind == "end" and not nudged:
            nudged = True
            act = await user.act(UserView(list(transcript), visible, page=page, nudge=SAY_GOODBYE))
        if act.kind == "end":
            stopped = "user_ended"
            break
        if act.kind == "do":
            if act.event not in declared:
                # Told what it can do, it tries once more; then its words, if any, are what it said.
                act = await user.act(UserView(list(transcript), visible, page=page, nudge=(
                    f"The website has no '{act.event}'. You can do: {', '.join(sorted(declared)) or 'nothing'}. "
                    "Do one of those, or answer in words.")))
            if act.kind == "do" and act.event in declared:
                user_turns += 1
                did += 1
                transcript.append({"role": "user", "text": f"(did in the website: {act.event})", "did": act.event})
                await agent_says(conv.event(act.event, act.values or None),
                                 quietly=lambda: conv.event(act.event, act.values or None, reply=False))
                continue
            if act.kind == "do":
                # Still nothing the website has: counted like an unusable tap, and the turn passes (counted, so
                # a user stuck on it cannot loop for ever).
                unusable += 1
                user_turns += 1
                continue
        if act.kind == "open":
            if act.path not in pages:
                act = await user.act(UserView(list(transcript), visible, page=page, nudge=(
                    f"The website has no page '{act.path}'. Its pages: {', '.join(pages) or 'none'}. "
                    "Open one of those, or answer in words.")))
            user_turns += 1   # counted either way, so a user stuck on it cannot loop for ever
            if act.kind == "open" and act.path in pages:
                opened += 1
                page = pages[act.path]
                conv.see(page)
                transcript.append({"role": "user", "text": f"(opened in the website: {act.path})", "opened": act.path})
                if pointed:
                    await agent_says(conv.event("navigated"), quietly=lambda: conv.event("navigated", reply=False))
                continue
            if act.kind == "open":
                unusable += 1
                continue
        if act.kind == "use":
            values, refused = _use(screen, act.values) if visible is not None else (None, "")
            if refused or (values is None and in_site):
                # Told why, as the page shows it (a form sent half filled, a choice not there), the user tries
                # once more. Without this a half-filled form ended the conversation (harness, 2026-12-13). In a
                # website the usual miss is filling the website's own form with "use", so it is told how that works.
                unusable += 1
                why = f"Your screen did not take that: {refused}. " if refused else ""
                act = await user.act(UserView(list(transcript), visible, page=page,
                                              nudge=why + (WEBSITE_USE if in_site else "Fix it, or answer in words.")))
                if act.kind in ("do", "open"):
                    pending = act
                    continue
                values = _use(screen, act.values)[0] if act.kind == "use" and visible is not None else None
            if not values:
                unusable += 1 if visible is None or act.kind == "use" else 0   # fall back to its words, if any
            if not values and not act.text and act.kind == "use":
                # Nothing it could use and no words: the turn is used up, not the conversation. Ending it here
                # cut 30 of setup_guide's website conversations short, in the form, before the "do" (2026-12-13).
                user_turns += 1
                continue
            if values:
                user_turns += 1
                used += 1
                transcript.append({"role": "user", "text": f"(used on screen: {json.dumps(values)})", "used": values})
                await agent_says(conv.submit(values))
                continue
        if not act.text:
            stopped = "user_ended"
            break
        user_turns += 1
        transcript.append({"role": "user", "text": act.text})
        await agent_says(conv.send(act.text))
    else:
        if conv.ended:
            stopped = "agent_ended"

    return Played(transcript=transcript, events=events, latency_ms=latencies, user_turns=user_turns,
                  components_used=used, ended=conv.ended, values=conv.state.values(), stopped=stopped,
                  screen_seen_at=screen_seen_at, unusable=unusable, app_events=did,
                  pages_opened=opened)
