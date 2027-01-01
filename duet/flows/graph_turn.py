"""One agent reply on the node graph, from model stream to spoken text. No pipecat.

The live bot (``graph_pipeline.py``) and the simulator (``simulate.py``) both drive a
call through ``Turn``, so a simulated pass means the engine behaves, not a copy of it.

An ordinary turn is one model stream. The notes come first; as soon as the bracket
closes, ``CallState.transition`` says where the call is now (a few ms) and the reply
is handled in one of three ways before any word is spoken:

* speak  - the call is where the model expected (its ``go``, or the same node, or a
           read-back after a correction): the rest of the stream is spoken.
* ack    - the call reached a node the system speaks or acts on (transfer, end, a fixed
           line, a function or code node): the model's words are spoken minus any
           question, then code runs the node. The node's own line for that moment (its
           fixed line, or "say while it runs") is said only if the model said nothing,
           so the caller never hears the same thing twice. A line after a function or
           code node has run is always said: it can carry the result ({{booking_id}}).
* redo   - the call is somewhere the model did not expect (an equation fired, it
           forgot ``go``): the stream is dropped unspoken and one new reply is made
           from the right node. Costs one model round trip, on those turns only.

A tool that asks the customer first (asking.py) is not sent without their yes to exactly what it would send, nor one
that changes something while the caller does not know what became of an earlier request of it (``Turn._hold``). The
call then goes back to the conversation it came from and the reply ends with the question (mode ``ask``, or ``land``
when the model's words were for sending it, or for any other system step the call did not reach: they are not said).
When a detail is missing, or what the caller answered to the question, the model is asked once more for its notes,
before any word is spoken (mode ``again``).

Notes are read only in front of a reply. A ``[set ...]`` among the words is neither said nor applied. Notes whose bracket
never closes are not guessed at: nothing of that reply is said or applied, and one new reply is made.

A tool the model calls (``call TOOL {..}`` in its notes) runs after its short line,
then a second reply speaks with the result. A reply that ends without a question
while the node still needs something gets that node's configured question.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import AsyncIterator, Callable

from loguru import logger

from .common import env
from .code_node import run_code
from . import page as page_context, second_look, sums
from .asking import APP_EVENT
from .flow_config import RUNS_ON_ENTRY, edges_of
from .kb_search import KbSearch
from .graph import (GOING, parting_rules, ADDS, CLAIMS, DONE, GONE, NOTHING, OTHER, STAYS, UNDONE, FITS, MAX_HOPS, STAY, TERMINAL, CallState, are_notes, closes_at, component_item, fixed_line,
                    line_after, ahead_rules, claim_rules, claimed_rules, leaving_rules, may_be_notes, note_ops, one_more_rules, parse_notes, question, split_notes, spoken, sum_rules, system_prompt, tell_rules, to_judge)
from .model import Stream, _responses_message, close as _close, openai_stream  # noqa: F401 (imported from here elsewhere)
from .text import letters, norm
from .tool_runs import ToolCall, ToolRuns, plain, unknown
from .tools import (CARD_NUMBER_REFUSAL, call_tool, cannot_take, card_number_in, failed, fill, is_optional, log_details, pick, render,
                    without_card_numbers)

# Notes longer than this were never closed: stop waiting for the bracket and make sense of them as they are.
NOTES_WINDOW_CHARS = int(env("FF_NOTES_WINDOW_CHARS", "400"))
CLAIM_CHECK_MODEL = env("DUET_CLAIM_CHECK_MODEL", "")   # a model (gpt-4.1-mini) to read a second reply for "it is done" when it is not; off until it is shown to help
SUM_TRIES = int(env("DUET_SUM_TRIES", "3"))   # the most extra requests in one turn for amounts that are wrong or made up
NO_NOTES = f"[{STAY}]"   # a reply that noted nothing, as the model reads it back in the history
# A value shorter than this (letters and digits) is not looked for in a sentence by drop_unchecked_detail.
UNCHECKED_MIN_CHARS = int(env("FF_UNCHECKED_MIN_CHARS", "4"))
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")  # a dot inside an email is not a sentence end
SENTENCE_GAP = re.compile(r"((?<=[.!?])\s+)")  # the same, keeping the gap (a chat reply's line breaks)

# A sentence telling the caller a transfer is happening ("Connecting you now.", "Let me put you through.").
# A question ("Shall I put you through?") or a promise with a condition ("I'll connect you once I have your
# email") is not one. Used by the drop_false_handoff safety net.
# An offer ("I can put you through to sales.") is not one either: only a hand-off said as under way, or about to
# be ("let me", "I'll").
# In a chat it is the chat that is passed on: "I'm passing this chat to a specialist now" went out with no transfer (2026-12-31).
_WHOM = r"(you|(this|the|our|your)\s+(chat|call|conversation))"
_ONWARD = r"(on|over|along|off|to)"
_HAND_OFF = rf"(connect|transfer)\s+{_WHOM}|put\s+{_WHOM}\s+through|(pass|hand)\s+{_WHOM}\s+{_ONWARD}"
# Said as already done, it must name a person: "you're connected to the internet" is not a hand-off.
_PERSON = (r"(a|an|the|our|one\s+of\s+our)\s+(\w+\s+)?(person|human|agent|advis[eo]r|specialist|representative|colleague"
           r"|team|teammate)|someone")
_CONNECTED = r"you(\s+are|[’']re|\s+have\s+been|[’']ve\s+been)\s+(now\s+|already\s+)?(connected|transferred|put\s+through)"
HANDOFF_CLAIM = re.compile(
    rf"\b((connect|transferr)ing\s+{_WHOM}|putting\s+{_WHOM}\s+through|(passing|handing)\s+{_WHOM}\s+{_ONWARD})\b"
    r"|\b(let\s+me|i[’']ll|i\s+will|i[’']m\s+going\s+to|i\s+am\s+going\s+to)\s+(now\s+|just\s+)?(" + _HAND_OFF + r")\b"
    r"|\bbeing\s+(transferred|connected|put\s+through)\b"
    r"|\b" + _CONNECTED + r"\s+(to|with)\s+(" + _PERSON + r")\b"
    r"|\b(" + _PERSON + r")\s+is\s+(now\s+)?joining\b", re.I)
HANDOFF_CONDITION = re.compile(r"\b(if|once|when|after|before|until|as soon as)\b", re.I)


def claims_handoff(sentence: str) -> bool:
    """Whether a sentence announces a transfer as happening, rather than asking about or promising one."""
    s = sentence.strip()
    return not s.endswith("?") and not HANDOFF_CONDITION.search(s) and bool(HANDOFF_CLAIM.search(s))



@dataclass
class CallRun:
    """One call: the graph state plus what the pipeline needs to log, replay and hand off."""

    state: CallState
    notes: str | None = None          # this reply's notes bracket, once read
    # Every past reply's notes, by its spoken text: the pipeline's history keeps only what was
    # spoken, and a model that no longer sees its own notes in earlier turns stops writing them
    # (a live call drifted to 8 of 17 replies without notes; the simulator kept them and saw 0).
    reply_notes: dict[str, str] = field(default_factory=dict)
    moved_this_turn: bool = False
    turn_path: str = "-"
    handoff: list[dict] = field(default_factory=list)  # terminal nodes reached: {id, action, values}
    on_event: Callable[[dict], None] = lambda e: None
    knowledge: KbSearch | None = None  # knowledge_lookup: search (kb_search.for_flow)
    shown: set[str] = field(default_factory=set)  # Duet: "node:component" already sent to the screen
    # Duet: inputs on the screen not answered yet, "node:component" -> {fills, was: settled values when shown}
    open_inputs: dict[str, dict] = field(default_factory=dict)
    # Duet: how many times each "node:component" was shown before (a step entered again shows it afresh)
    reshown: dict[str, int] = field(default_factory=dict)
    # Duet: which entry into its step each "node:component" on the screen was shown on (CallState.entries)
    shown_at: dict[str, int] = field(default_factory=dict)

    @property
    def node(self) -> str:
        return self.state.node

    def model(self) -> str:
        return self.state.cur().get("model") or self.state.flow["llm"]["model"]

    def system_for_node(self) -> str:
        return system_prompt(self.state)

    def remember(self, said: str) -> None:
        """File this reply's notes under its spoken text (NO_NOTES when it had none)."""
        if said.strip():
            self.reply_notes[letters(said)] = self.notes if self.notes and self.notes != "[]" else NO_NOTES

    def notes_for(self, spoken: str) -> str:
        """The notes of the reply that said ``spoken``; an interrupted reply's text is a prefix."""
        key = letters(spoken)
        if key in self.reply_notes:
            return self.reply_notes[key]
        return next((n for k, n in self.reply_notes.items() if key and k.startswith(key)), NO_NOTES)

    async def look_up(self, messages: list[dict]) -> None:
        """Look up the caller's latest turn when this agent searches its knowledge; once per turn."""
        if self.knowledge is None:
            return
        found = await self.knowledge.look_up(self.state, messages)
        if found is not None:
            self.emit("kb_lookup", outcome=found.outcome, query=found.query, gate=found.gate, ms=found.ms,
                      hits=[{"chunk": h.get("chunk_id"), "similarity": h.get("similarity"),
                             "text": h.get("content", "")[:120]} for h in found.hits])

    def settle_components(self, ended: bool = False) -> list[dict]:
        """Duet: inputs on the screen that are done with, as one "components_done" event: answered (their
        details settled, or changed since they showed, by a tap or in words) or closed (the conversation left
        their step for good, or ended). A step entered again shows its components afresh, as new items (``seq``).
        Returns what was sent."""
        st, done = self.state, []
        # A step the conversation will come back to (it is on an aside, a question answered mid-step) keeps
        # its inputs open: the person may still use them.
        here = {st.node, *(st.back[-1:] if st.aside(st.cur()) else [])}
        for key, shown in list(self.open_inputs.items()):
            node, cid = key.split(":", 1)
            fills, was = shown["fills"], shown["was"]
            item = {"id": cid, "node": node, "seq": self.reshown.get(key, 0)}
            if all(st.vars[v].status == DONE for v in fills) and any(st.vars[v].value != was.get(v) for v in fills):
                done.append({**item, "values": {v: st.vars[v].value for v in fills}})
            elif ended or node not in here:
                done.append({**item, "closed": True})
            else:
                continue
            del self.open_inputs[key]
        # Shown afresh next time: a step left behind, or one left and entered again within this turn (a second
        # day full too: day_full, check_slots, day_full) whose input is no longer open.
        def again(key: str) -> bool:
            node = key.split(":", 1)[0]
            if node not in here:
                return True
            return key not in self.open_inputs and self.shown_at.get(key, 0) != st.entries.get(node, 0)
        for key in [k for k in self.shown if again(k)]:
            self.shown.discard(key)
            self.reshown[key] = self.reshown.get(key, 0) + 1
        if done:
            self.emit("components_done", items=done)
        return done

    def show_components(self) -> list[dict]:
        """Duet: send the current node's components that are not on the screen yet, as one "components"
        event, each with its options and any {{variable}} filled in, after settling the ones done with.
        Returns what was sent."""
        self.settle_components()
        st, out = self.state, []
        for c in st.components():
            key = f"{st.node}:{c['id']}"
            if key in self.shown:
                continue
            self.shown.add(key)
            self.shown_at[key] = st.entries.get(st.node, 0)
            if c["fills"]:
                self.open_inputs[key] = {"fills": list(c["fills"]),
                                         "was": {v: st.vars[v].value for v in c["fills"] if st.vars[v].status == DONE}}
            out.append(component_item(st, st.node, c, self.reshown.get(key, 0)))
        if out:
            self.emit("components", items=out)
        return out

    def emit(self, kind: str, **data) -> None:
        self.on_event({"type": kind, "node": self.state.node, **data})


def _system_step(node: dict, channel: str = "voice") -> bool:
    """A step the system speaks or acts on: transfer, end, a fixed line, a function or code node."""
    return node["type"] in TERMINAL or node["type"] in RUNS_ON_ENTRY or bool(fixed_line(node, channel))


class Turn:
    """Makes the agent's replies for one call. ``opening`` once, then ``reply`` per caller turn.
    Both yield (source, text) pieces in speaking order: llm, fixed, tool, ending, step_question."""

    def __init__(self, run: CallRun, stream: Stream, tool: ToolCall = call_tool, runs: ToolRuns | None = None):
        """``runs``: the conversation's tool calls so far, over the same ``tool``."""
        self.run, self.stream, self.tool = run, stream, tool
        self.runs = runs or ToolRuns(uuid.uuid4().hex, tool)
        self.reading: asyncio.Task | None = None     # the second look under way
        self.leaving: str | None = None     # the tool whose question a caller who is finishing up left open
        self.second_look = ""       # the model of the second look at each message (second_look.py); empty: none
        self.claim_check = ""       # the model that reads a second reply for "it is done" when something was not; empty: none
        self.spoken: list[tuple[str, str]] = []
        self.ended: dict | None = None
        self.check: str | None = None
        self.held: list[str] = []
        self.before: str | None = None  # the node this turn started on
        self.tag = False
        self.owed = False  # a read-back the reply did not give: its question is asked at the end
        self.deferred: list[str] | None = None

    def said(self) -> str:
        return "".join(t for _, t in self.spoken).strip()

    def interrupted(self) -> None:
        st = self.run.state
        # A live call crashed on every turn after a cut-in at a function step (2026-12-11). A request already on its way
        # is not undone by going back: coming to the step again uses its answer (tool_runs.py).
        if st.cut_off():
            self.run.emit("enter", path=[st.node], why="interrupted")
        st.questions.cut_off()
        self.run.remember(self.said())
        self.run.emit("interrupted", said=self.said())

    # ---- entry points ------------------------------------------------------------------------

    async def opening(self, messages: list[dict]) -> AsyncIterator[tuple[str, str]]:
        """The call starts: enter the start node; speak its line or make one reply there."""
        self._begin()
        self.timing["mode"] = "opening"
        st = self.run.state
        st.settle(st.flow["start_node_id"])
        self.run.emit("enter", path=[st.node], why="start")
        async for piece in self._land(messages, entered=True):
            yield piece
        async for piece in self._finish(messages):
            yield piece

    async def reply(self, messages: list[dict], first: AsyncIterator[str] | None = None) -> AsyncIterator[tuple[str, str]]:
        """A reply to the caller's last turn. ``first``: a stream already started (speculation)."""
        self._begin(messages[-1]["content"] if messages else "")
        self.run.state.just_asked = next((m["content"] for m in reversed(messages) if m["role"] == "assistant"), "")
        st, run = self.run.state, self.run
        before = self.before = st.node
        st.note_standing()
        st.change_by = None
        await self._late_answers()
        if st.cur()["type"] in RUNS_ON_ENTRY:
            # The opening was cut off in a step the system runs: there was nowhere to go back to, so run it now.
            async for piece in self._land(messages, entered=True):
                yield piece
            async for piece in self._finish(messages):
                yield piece
            return
        await self._looked(wait=0)      # what it found in the turn before, too late for that reply
        self.reading = self._look_twice()
        shown = set(st.pointed_out())       # for this reply to take or leave: not pointed out again
        await run.look_up(messages)  # a no-op when the pipeline already did it for this turn
        stream = first if first is not None else self.stream(system_prompt(st), messages, run.model())
        self.timing.update(model_calls=1, speculated=first is not None)
        mode, calls, pending = "again", [], ""
        while mode == "again":
            head, mode = "", None
            async for delta, done in _pieces(self._sums_right(stream, system_prompt(st), messages)):
                if mode is None:
                    head += delta
                    if split_notes(head, done or len(head) > NOTES_WINDOW_CHARS) is None:
                        continue
                    await self._looked()
                    if not st.change_by and await self._cannot_change(parse_notes(head)[0], messages):
                        mode = "again" if st.change_by else "said"
                        break
                    await self._weigh_days(parse_notes(head)[0])
                    self.leaving = await self._leaves_it_open(parse_notes(head)[0], messages)
                    mode, calls, text = self._take_notes(head, before)
                    shown |= set(st.pointed_out()) if mode != "again" else set()
                    if mode in ("redo", "again", "land"):
                        break
                else:
                    text = delta
                pending = self._shape(text, "hold" if self.check else mode, pending)
                for piece in self._drain():
                    yield piece
            await _close(stream)
            if mode == "again":
                before = st.node    # moved already, when it is asked for the way on from there
                self.timing["model_calls"] += 1
                stream = self.stream(system_prompt(st), messages, run.model())
        self._flush_guard()
        for vid in shown:
            st.maybe.pop(vid, None)
        if self.check:
            self._read_back(pending)
            pending = ""
        if mode in ("ack", "ask") and pending.strip() and not pending.strip().endswith("?"):
            self._speak_ack(pending.strip())
        for piece in self._drain():
            yield piece

        if calls and mode in ("speak", "redo"):  # the model's short "one moment" line is out: run, then answer
            await self._run_calls(calls)
            mode = "redo"
        if mode == "redo":
            async for piece in self._tell_passed(messages):
                yield piece
            async for piece in self._model(messages, may_call=True):
                yield piece
        elif mode == "ack" or mode == "land" and not (st.questions.now and st.node == before):
            async for piece in self._land(messages, entered=True, model_spoke=self.foreseen and bool(self.said().strip())):
                yield piece
        elif mode == "land" and self.also_asked and not self.said():   # only the question for a yes follows, and it knows nothing of theirs
            async for piece in self._answer_first(messages):
                yield piece
        if st.questions.now:    # a yes is asked for next: what they agree to comes first, also when this step left it out
            st.passed_over.append(st.node)
            async for piece in self._tell_passed(messages):
                yield piece
        if self._silent():   # notes and no words
            async for piece in self._model(messages):
                yield piece
        async for piece in self._finish(messages):
            yield piece

    # ---- deciding --------------------------------------------------------------------------

    async def _looked(self, wait: float | None = None) -> None:
        """Keep what the second look found, once it is ready."""
        if self.reading and (found := await second_look.finish(self.reading, wait)) is not None:
            self.reading = None
            self.run.state.maybe |= found
            self.run.emit("second_look", found=sorted(found))

    async def _sums_right(self, stream: AsyncIterator[str], prompt: str, messages: list[dict]) -> AsyncIterator[str]:
        """The stream of a reply, written again when a sum in its notes is wrong, or from the sentence on that says an amount
        nothing stands behind (sums.py). Words wait for their notes, and a sentence for its end, before they are said anyway."""
        given = [prompt, *(m["content"] for m in messages), *self.worked_out.values()]
        noted, said = False, ""        # whether the notes are out, and the words that are
        while True:
            head, tail, more = "", None, ""      # the notes still coming in, then the sentence still coming in
            try:
                async for piece, done in _pieces(stream):
                    if tail is None:
                        head += piece
                        if (notes := split_notes(head, done or len(head) > NOTES_WINDOW_CHARS)) is None:
                            continue
                        right = [fixed for inside in notes[0] for fixed in sums.corrections(inside)]
                        if right and self._may_ask_for_a_sum():
                            self.run.emit("sum_corrected", sums=right)
                            more = sums.again_rules(right)
                            break
                        given += notes[0]
                        words = notes[1] or ""
                        if not noted:
                            yield head[:len(head) - len(words)] if words and head.endswith(words) else head
                            noted = True
                            words = words if head.endswith(words) else ""
                        tail, piece = "", words
                    parts = SENTENCE_GAP.split(tail + piece)
                    if not self._checks_handoff():      # words are not held to the end of their sentence here, so not for this either
                        yield tail + piece      # what was held before the notes moved the call on goes too
                        said, tail = said + tail + piece, ""
                        continue
                    ready, tail = ("".join(parts), "") if done else ("".join(parts[:-1]), parts[-1])
                    ready = await self._founded(ready, given)
                    if (made_up := sums.unfounded(ready, *given)) and self._may_ask_for_a_sum():
                        self.run.emit("amount_not_founded", amounts=made_up)
                        more = sums.missing_rules(made_up) + (f'\nYou have said already: "{said.strip()}" Go on from there, and do not repeat it.' if said.strip() else "")
                        break
                    if ready:
                        said += ready
                        yield ready
            finally:
                await _close(stream)
            if not more:
                return
            self.timing["model_calls"] += 1
            prompt = f"{prompt}\n\n{more}"
            stream = self.stream(prompt, messages, self.run.model())

    def _may_ask_for_a_sum(self) -> bool:
        """Whether this turn has an extra request left for an amount, and takes it."""
        self.sum_tries += 1
        return self.sum_tries <= SUM_TRIES

    async def _founded(self, words: str, given: list[str]) -> str:
        """The words with each amount that stands in nothing given put right, where the business's own rule gives it. What is
        put in is added to ``given``."""
        for amount in dict.fromkeys(sums.unfounded(words, *given)):
            if known := self.worked_out.get(sums.number(amount)):       # the same figure once more
                words = sums.put_right(words, amount, sums.number(known.rsplit("=", 1)[1]))
                continue
            if not self._may_ask_for_a_sum():
                break
            self.timing["model_calls"] += 1
            reply = "".join([delta async for delta in self.stream(
                sum_rules(self.run.state, words, amount), [{"role": "user", "content": "Which sum?"}], self.run.model())])
            if (value := sums.read_sum(reply)) is not None:
                words = sums.put_right(words, amount, value)
                self.worked_out[sums.number(amount)] = f"{reply.strip().split('=')[0]}={value:.2f}"
                given.append(f"{value:.2f}")
                self.run.emit("amount_worked_out", said=amount, sum=reply.strip(), result=value)
        return words

    async def _cannot_change(self, ops: list[tuple], messages: list[dict]) -> bool:
        """Tell a caller who wants something already done to be different that it stays, when nothing here can change it
        (one_more_rules). What it was done with stays noted, and the call stays where it is."""
        st = self.run.state
        if not (undone := st.undoes(st.by_id(ops))):
            return False
        done = undone[0]["tool"]
        verdict, words = await self._weigh_again(st.tool(done), *undone, messages)
        if verdict.startswith(OTHER) and (ways := st.ways_to_tool(by := self._tool_named(verdict, done))):
            st.change_by = (by, done, ways)
            self.run.emit("change_by", tool=by, ways=ways)
            return True
        if verdict != STAYS or not words.strip():
            return False
        self.run.notes = None
        self._tell(words)
        for vid in list(st.maybe):      # nor is the new value pointed out later
            st.maybe.pop(vid)
        return True

    def _tool_named(self, verdict: str, but: str) -> str:
        """The other tool a verdict names, or ""."""
        said = letters(verdict.removeprefix(OTHER))
        return next((t["id"] for t in self.run.state.flow["tools"] if t["id"] != but and letters(t["id"]) == said), "")

    async def _weigh_again(self, tool: dict, earlier: dict, args: dict, messages: list[dict]) -> tuple[str, str]:
        """What a request is to the one the same tool has done before, and the words for the caller about it."""
        self.timing["model_calls"] += 1
        reply = "".join([delta async for delta in self.stream(
            one_more_rules(self.run.state, tool, earlier, args), to_judge(messages + self._said_so_far()), self.run.model())])
        verdict, _, words = reply.partition("]")
        verdict = verdict.strip("[ ").upper().removeprefix("MADE").strip(", ")
        self.run.emit("done_before", tool=tool["id"], verdict=verdict)
        return verdict, words

    async def _weigh_days(self, ops: list[tuple]) -> None:
        """Before a day gone by is noted: whether that detail may be one (ahead_rules)."""
        st = self.run.state
        for op in st.by_id(ops):
            if op[0] == "set" and op[1] in st.var_defs and op[1] not in st.ahead and st.gone_by(op[2]):
                self.timing["model_calls"] += 1
                reply = "".join([delta async for delta in self.stream(ahead_rules(st, op[1]), [{"role": "user", "content": "Which holds?"}], self.run.model())])
                st.ahead[op[1]] = reply.strip().upper().startswith(GONE)
                self.run.emit("day_gone_by", detail=op[1], refused=st.ahead[op[1]])

    async def _leaves_it_open(self, ops: list[tuple], messages: list[dict]) -> str | None:
        """The tool whose question the caller walks away from as if it were settled (leaving_rules): it is asked once more
        before they go. Asked only when the notes take the call away from an open question with nothing else said, or with
        a no: "perfect, that's all" and "nice one, bye" were noted as one (2 of 2, 2027-01-01)."""
        st = self.run.state
        ops = st.by_id(ops)
        go = next((op[1] for op in ops if op[0] == "go"), None)
        tool = next((t for t in st.questions.open if st.unsettled_here(t) and st.questions.answered(t)), None)
        ending = go in st.nodes and (st.nodes[go]["type"] == "end" or st.nodes[go]["type"] == "conversation" and go in st.globals())
        if not tool or not ending or st.answer_left_out(ops):
            return None
        seen = ["leaving", tool, plain(st.questions.open[tool]["args"])]
        # A detail noted beside it says something else only when the question is about that detail: "nothing else, cheers" was noted
        # as what they wanted next, "Shall I cancel the appointment?" was dropped, and the call ended on "Of course" (2027-01-02).
        about = st.sent_with(tool)
        if seen in st.weighed or any(op[0] in ("asked", "call", "wrong") or op[0] == "set" and op[1] in about
                                     or op[0] == "answer" and op[2] == "yes" for op in ops):
            return None
        st.weighed.append(seen)
        self.timing["model_calls"] += 1
        reply = "".join([delta async for delta in self.stream(leaving_rules(st.questions.text(tool)), messages[-2:], self.run.model())])
        self.run.emit("leaving", tool=tool, verdict=reply.strip())
        return tool if reply.strip().upper().startswith(UNDONE) else None

    def _look_twice(self) -> asyncio.Task | None:
        """Start the second look at what the caller has just said, for the details still open."""
        st = self.run.state
        open_ = {v: d for v, d in st.var_defs.items() if v not in st.found_by_system and not st.vars[v].value}
        said = st.just_said if not st.submitted and not st.just_said.startswith(APP_EVENT) else ""
        return second_look.start(self.stream, self.second_look, open_, parse_notes(st.just_asked)[1] or st.just_asked, said)

    def _take_notes(self, head: str, before: str) -> tuple[str, list, str]:
        """The start of a reply, once its notes are in: (mode, tool calls, the words so far)."""
        run = self.run
        ops, words, found = parse_notes(head)
        if not found:
            logger.warning("[GRAPH] reply had no notes")
            run.emit("no_notes")
            if head.strip() and not words:   # no clean end: none is applied and no word is said
                again, self.tried = not self.tried, True
                return "again" if again else "redo", [], ""
            if not run.state.answer_left_out([]):
                return "speak", [], words
        else:
            # One pair, as the model should have written them: it reads its own notes back in the history.
            inside = [(run.notes or "").strip("[]")] + [notes.strip().rstrip(";") for notes in split_notes(head, done=True)[0]]
            run.notes = f"[{'; '.join(dict.fromkeys(notes for notes in inside if notes))}]"
            self._mark("notes_ms")
        return *self._decide(ops, before), words

    def _decide(self, ops: list[tuple], before: str) -> tuple[str, list]:
        """Apply the notes and choose speak / ack / redo before any word of this reply is spoken."""
        st, run = self.run.state, self.run
        ask = st.questions
        ops = st.by_id(ops)
        if taken := st.choice_taken(ops):
            ops.insert(0, taken)
        self.also_asked = "; ".join(op[1] for op in ops if op[0] == "asked")
        node_before = st.nodes[before]
        self.gave_nothing = self.gave_nothing is not False and not any(op[0] in ("set", "confirm", "wrong", "answer", "go", "call") for op in ops)
        go = next((op[1] for op in ops if op[0] == "go"), None)
        if go == "back" and st.back:
            go = st.back[-1]
        # A step that is real and cannot be gone to from here is as good as one that does not exist: "and I'll be 20 minutes
        # late", noted with go to the step that follows the late log, stayed put, and "I'll log that now" was all (2027-01-02).
        near = {e["to"] for _, e in edges_of(node_before)} | set(st.globals()) | set(st.visited)
        # So is no move at all from a step that asks for nothing: "and the school car for my test", "have you had ten
        # hours?", "yes", noted where the first request had just been done, and "your test car request is in" with nothing
        # sent (2027-01-02).
        # The other way they asked for together with a yes, now that what they agreed to is sent. Not when these notes choose
        # a way themselves, or only say goodbye.
        if second := st.second_want(ops):
            run.emit("second_want_kept", choice=second[1:])
            ops, st.turn_then = [op for op in ops if op[:2] != second[:2] or op[2] != second[2]], second
        elif kept := st.turn_then:
            leaving = go in st.nodes and st.nodes[go]["type"] in TERMINAL
            told = any(op[0] == "set" for op in ops)
            # Taken where the call has nothing left to ask or wait for, which is where the first request is done.
            done_here = node_before["type"] == "conversation" and not node_before.get("collects") and not st.waiting()
            if any(op[0] == "set" and op[1] == kept[1] for op in ops) or leaving and not told:
                st.turn_then = None
            elif done_here or leaving:
                run.emit("turn_worked_out", written=go, choice=kept[1:], kept=True)
                ops, go, st.turn_then = [op for op in ops if op[0] != "go"] + [kept], None, None
        noted = {op[1] for op in ops if op[0] == "set"}
        # With no move written, only for what is given for the first time: a detail said anew is a correction, and goes back to
        # its own step. And never over a choice the notes make themselves: "sorry, this is my first time" was booked as a
        # returning customer. Nor for a detail noted as it already stands, which says nothing new: "car", noted a second time
        # beside a step that does not exist, took a tow booked for tomorrow to the breakdown steps, which ask what the vehicle
        # is too.
        news = {op[1] for op in ops if op[0] == "set" and op[1] in st.vars and norm(st.vars[op[1]].value or "") != norm(op[2])}
        first = {v for v in news if st.vars[v].value is None}
        # A goodbye noted beside a detail given for the first time is no goodbye either: "11:30 am", for the tow still to
        # book, was noted with go goodbye where the cancellation had just been done, and the call ended on "I'll now set up
        # a tow for tomorrow" (2027-01-02).
        ends = bool(first) and go in st.nodes and st.nodes[go]["type"] in TERMINAL
        far = go not in near or ends if go else node_before["type"] == "conversation" and not node_before.get("collects")
        given = news if go else first
        named = None if go in near else st.turn_named(go)     # a step that can be gone to from here names no other way
        if go != "back" and far and (turn := named or st.turn_towards(given)) and turn[1] not in noted:
            run.emit("turn_worked_out", written=go, choice=turn[1:])
            ops, go = [op for op in ops if op[0] != "go"] + [turn], None
        if st.no_step and go and go != "back" and go not in st.nodes:   # made up again, having been told
            towards = st.way_towards(node_before, {op[1] for op in ops if op[0] == "set"})
            if towards:
                run.emit("step_worked_out", written=go, step=towards)
                ops, go = [("go", towards) if op[0] == "go" else op for op in ops], towards
        expected = go if go in st.nodes else before
        # The same call again, once its question is answered, is the other way to say yes.
        no = {op[1] for op in ops if op[0] == "answer" and op[2] == "no"}
        again = {name for name, args in self._calls(ops, node_before) if name not in no and args is not None and ask.answered(name) and ask.about(name, args)}
        ops = [("answer", op[1], "yes") if op[0] == "call" and op[1] in again else op for op in ops]
        left_out = self.leaving or st.answer_left_out(ops)
        if left_out and not self.tried and not self.leaving:   # nothing of this reply is used: the next one is written afresh
            self.tried, st.unsettled, run.notes = True, left_out, None
            run.emit("answer_left_out", tool=left_out)
            return "again", []
        if left_out:
            ops = [op for op in ops if op[0] != "go" and op[:2] != ("answer", self.leaving)]
        visited = len(st.visited)
        missing_before, st.not_sent = st.not_sent, None   # of the try before this one
        dest, why = st.transition(ops)
        node = st.cur()
        if why == "agreed":   # to the model's own call, or to a step's: then the call is there now
            calls = [(t, q["args"]) for t, q in ask.open.items() if q["yes"] and not q["step"] and ("answer", t, "yes") in ops]
        else:
            calls = self._calls(ops, node_before) or self._calls_anew()
        # Before a word is spoken: the reply must not announce what is not sent.
        if self._holds_step(node) or (not _system_step(node, st.channel) and self._holds_calls(calls)):
            calls, dest, why, node = [], st.node, "not sent", st.cur()
        elif missing_before and dest == before and any(v in st.vars and not st.vars[v].value for v in missing_before["missing"]):
            st.not_sent = missing_before
        elif waits := st.waiting():   # not answered yet, and still open: asked again after the reply's words
            ask.wait(waits, **{k: v for k, v in ask.open[waits].items() if k not in ("asked_at", "yes", "no_at")})
        run.moved_this_turn = dest != before
        self.returned = dest if why == "back" else None
        # The model reads back any value it just heard (rule 1 of the reply), wherever that lands the call.
        readback = (st.pending(node) or ("",))[0] == "confirm"
        # The prompt lists each equation edge's next step, so a model that settled the edge without
        # writing "go" still speaks as that step.
        one_hop = expected == before and dest in {e["to"] for e in node_before.get("edges", [])
                                                  if e["condition"]["type"] == "equation"}
        # Words for another step do not tell the caller that the call ends or is handed over here: "you want Monday instead" was
        # the last thing heard before a transfer nobody mentioned (2026-12-30).
        self.foreseen = node["type"] not in TERMINAL or dest == expected
        # The model now says a transfer, ending or "checking" in its own words, so words written
        # for a system step the call did not reach would announce something that is not happening.
        promised = expected != before and _system_step(st.nodes[expected], st.channel)
        if not st.not_sent and why != "agreed" and dest == before != expected and expected in st.nodes:
            # Refused because the step it left still needs something the caller may have said long before it, or the model may
            # have said without noting: "two nights", in a caller's first words, was asked for again at the end (2026-12-31).
            # A step further on than the next one is refused for the same reason: with the booking step named and the check of
            # the new size not noted, "I'll book it, your order will be confirmed shortly" was said and nothing booked (2027-01-02).
            missing = [v for v in node.get("collects", []) if st.vars[v].value is None and v not in st.found_by_system]
            if missing and not self.tried:
                st.not_sent = {"tool": st.nodes[expected].get("tool"), "step": expected, "args": {}, "missing": missing, "wrong": "", "earlier": []}
        # Words for sending it ("I'm booking that now") are not said when it is not sent.
        for_sending = promised or bool(self._calls(ops, node_before))
        invented = go if go and go != "back" and go not in st.nodes and dest == before else None
        if invented and not calls and not st.not_sent and not self.tried:
            # Its words announce a move that is not there: "I'll check our slots", with go get_slots, was said ten turns running.
            mode, self.tried, st.no_step = "again", True, invented
            run.emit("no_such_step", step=invented)
        elif run.moved_this_turn and why != "back" and st.waits_for_a_choice() and not calls and not self.tried:
            # All it asks for came with the words that led here: which way on is asked now, from this step. "I'll log your
            # repair" was said, the caller was done, and nothing had been logged (2026-12-31).
            mode, self.tried = "again", True
            run.emit("way_on_asked", step=dest)
        elif st.pointed_out() and node["type"] == "conversation" and not calls and not self.tried and not (st.not_sent and st.not_sent["earlier"]):
            mode, self.tried = "again", True
            run.emit("pointed_out", details=list(st.pointed_out()))
        elif st.not_sent and st.not_sent["earlier"]:
            mode = "redo"
        elif st.not_sent and (st.not_sent["missing"] or st.not_sent["wrong"]):   # the model's to put right, once
            mode, self.tried = "again" if not self.tried else "land" if for_sending else "speak", True
        elif st.not_sent:
            # "I'll update that to collection" is not said either of what may only make a second one (_one_more).
            mode = "land" if for_sending or st.done_before() else "ask" if ask.now else "speak"
        elif left_out:   # still not said: its words may be for a yes or a no, so only the question is asked again
            mode = "land"
        elif invented and st.no_step:   # made up twice, and what they gave does not say where to: it is told that nothing runs
            mode = "redo"
        elif run.moved_this_turn and _system_step(node, st.channel) and not self._been_said(node):
            # Words for another system step ("I'm booking that now", and the changed day led to its price) are not said.
            # Nor are words for this step when the call is handed over: "Let me check Monday. I'll pass you to our front desk."
            mode = "land" if promised and dest != expected or not self.foreseen else "ack"
            if st.nets()["drop_unchecked_detail"]:
                self.unchecked = self._about_to_check(node, {op[1] for op in ops if op[0] == "set"})
            # A fixed line follows the system step at once: the model's words wait, and are said only if
            # the step is slow. Said first, they pre-empted it ("you're all set" twice, 2026-12-11).
            # In a chat nobody hears a silence, and "your parcel will be held at the shop" was read twice, before and after it
            # was done: there they wait as well, unless they answer something.
            spoken_for = line_after(st, node) or st.channel == "chat" and not self.also_asked
            if st.nets(node)["hold_words_before_fixed_line"] and node["type"] in RUNS_ON_ENTRY and spoken_for:
                self.deferred = []
        elif promised and dest != expected:
            mode = "redo"
        elif any(op[0] == "set" and op[1] in st.not_taken for op in ops):
            mode = "redo"   # its words take the value as given: "You'd like Monday 24 March, is that right?", with the 24th a Wednesday
        elif dest == expected or readback or one_hop or why == "implied":
            mode = "speak"
        else:
            mode = "redo"
        if mode == "redo" and why != "agreed":
            calls = []
        # A value awaiting a yes is read back on this turn: hold the reply's questions until it has been.
        owed = mode == "speak" and readback and not calls and st.nets(node)["add_missing_read_back"]
        self.check = st.pending(node)[1] if owed else None
        run.turn_path += f"+{mode}" if mode != "speak" else ""
        self.timing["mode"] = mode
        run.emit("notes", notes=run.notes, before=before, after=dest, why=why, expected=expected, mode=mode,
                 path=st.visited[visited:] or ([dest] if dest != before else []), values=st.values())
        self._point(ops)
        # What the caller said stays out of the log, as in tools.py, unless a debug setting asks for it.
        noted = run.notes if log_details() else "; ".join(op[0] if op[0] == "asked" else " ".join(map(str, op[:2])) for op in ops)
        logger.info(f"[GRAPH] notes=[{noted.strip('[]')}] {before} -> {dest} ({why}) expected={expected} mode={mode}")
        return mode, calls

    def _been_said(self, node: dict) -> bool:
        """Back from an aside, in a step whose set line was said when it began: the reply's own words carry on there. Asked
        for one more, the model said the greeting again after "You're welcome!"."""
        return node["id"] == self.returned and node["type"] == "conversation"

    def _point(self, ops: list[tuple]) -> None:
        """Duet: ``point REF`` in the notes rings an element of the person's page, as the reply starts. Only
        an element of the page they have open now; anything else is refused and logged, never sent."""
        st = self.run.state
        for op in ops:
            if op[0] != "point":
                continue
            action = page_context.point_action(st.page, op[1])
            if action is None:
                self.run.emit("page_action_refused", ref=op[1])
            else:
                self.run.emit("page_action", **action)

    # ---- after the model's first reply ---------------------------------------------------------

    async def _land(self, messages: list[dict], entered: bool, model_spoke: bool = False) -> AsyncIterator[tuple[str, str]]:
        """The call has just entered a node: run function and code nodes, say fixed lines, or make a reply.
        ``model_spoke``: the model's words already covered this moment, so the node's own line for
        it is skipped; once something has run, the next line is new news and is always said."""
        st = self.run.state
        runs, failed_at, sent = 0, set(), set()
        while st.cur()["type"] in RUNS_ON_ENTRY:
            node = st.cur()
            # Steps that run something can loop with no one speaking: a tool's reply sends the call to a step
            # whose condition already holds, which leads back to the tool (Pilot study, 2026-12-13: at full
            # CPU, memory growing, until killed). Stop it the way settle() stops a loop of silent steps.
            runs += 1
            if runs > MAX_HOPS:
                raise RuntimeError(f"flow ran {MAX_HOPS} system steps in one turn without speaking, last "
                                   f"{node['id']}: check for a loop")
            request = (node["id"], json.dumps(fill(node["args"], st.values()), sort_keys=True)) if node["type"] == "function" else None
            if (node["id"] in failed_at or request in sent) and st.talk:
                # Its answer leads back to it, through steps with nothing left to ask. The same request again gets the same
                # answer: a return was asked for 25 times in one turn (2026-12-30).
                st.wait_in_talk()
                break
            if request:
                sent.add(request)
            if self._holds_step(node):
                self.deferred = None   # the model's words for a step that did not run
                break
            work = asyncio.ensure_future(self._run_tool(st.tool(node["tool"]), fill(node["args"], st.values()))
                                         if node["type"] == "function" else self._run_code(node))
            words, self.deferred = " ".join(self.deferred or []), None
            filler = (words, "llm") if words else (render(node["speak_during"], st.values()), "tool")
            try:
                # Something is said while it runs only when it is slow, as a person would: a fast check
                # with "hold on" in front of its answer sounded scripted (live call, 2026-12-11).
                # The model's held words come first; the node's own line only when there are none.
                if filler[0]:
                    await asyncio.wait({work}, timeout=st.flow["filler_after_ms"] / 1000)
                    if not work.done():
                        self._say(filler[0] + " ", filler[1])
                        for piece in self._drain():
                            yield piece
                    elif words:
                        self.run.emit("ack_dropped", said=words)
                await work
            finally:
                if not work.done():  # the caller cut in: stop waiting on it
                    work.cancel()
            model_spoke = False
            start = len(st.visited)
            if st.tool_results and failed(st.tool_results[-1]["result"]):
                failed_at.add(node["id"])
            onward = st.after_run(node)
            st.held = onward if st.asks_afresh(node, onward) else None
            st.settle(onward, walk=st.held is None)
            self.run.emit("enter", path=st.visited[start:] or [st.node], why=node["type"])
        if runs and not st.not_sent:
            self._holds_calls(self._calls_anew())
        async for piece in self._tell_passed(messages):
            yield piece
        if st.not_sent:
            # Else the question is the whole reply (_finish), unless the conversation would open with it.
            if not st.questions.now or not self.timing["model_calls"]:
                async for piece in self._model(messages):
                    yield piece
            return
        if entered and st.cur()["type"] in TERMINAL and st.cur().get("say_type", "line") == "prompt":
            # A prompt ending: the model's words already said it, or one more reply says it now.
            if not model_spoke:
                async for piece in self._model(messages):
                    yield piece
            return
        if runs:
            self._ask_ahead()
        # A set line may call it done or failed. When the system never answered it is neither: the model says so.
        unsure = st.no_answer() and (runs or not st.ended)
        # Back from a question answered on the side, the step goes on: said again, the greeting started the call over.
        back = st.node == self.returned and not st.ended and not runs
        fixed = fixed_line(st.cur(), st.channel) if entered and not (unsure or back or st.to_check) else None
        line = render(fixed, st.values()) if fixed else None
        if line:
            # The model said the step's own line before the system step ran: once is enough ("Connecting you
            # now. Connecting you now.", 2026-12-18).
            if not model_spoke and not self.said().strip().endswith(line.strip()):
                if runs and self.also_asked:
                    async for piece in self._answer_first(messages):
                        yield piece
                self._say(line, "ending" if st.ended else "fixed")
                for piece in self._drain():
                    yield piece
        else:
            async for piece in self._model(messages):
                yield piece

    def _ask_ahead(self) -> None:
        """A step that only tells what the system found (a price) and always leads to a request that waits for a yes: its
        question ends this reply. Asked in the next one, callers said yes twice, to the model's "shall we book it?" and
        then to this one, in 6 of 6 bookings (2026-12-31)."""
        st, node = self.run.state, self.run.state.cur()
        if node["type"] != "conversation" or st.to_check or st.no_answer() or st.pending(node) or not node.get("always_edge"):
            return
        step = st.way_out(node, None, after_reply=True)
        if step != node["always_edge"]["to"] or not st.asks_first(step) or st.missing(step):
            return
        tool, args = st.tool(st.nodes[step]["tool"]), fill(st.nodes[step]["args"], st.values())
        if self.runs.done(tool["id"], args) or self.runs.overlapping(tool["id"], args) or card_number_in(args):
            return      # nothing to ask, or something to say first: the step itself sees to it
        st.hop = step
        st.hold(tool, args, step)
        self.run.emit("asked_ahead", tool=tool["id"], args=args)

    async def _answer_first(self, messages: list[dict]) -> AsyncIterator[tuple[str, str]]:
        """What the caller also asked, answered in front of the set line that follows a system step. The line knows nothing
        of it, and the model's own words wait for the step and are dropped: "9 am, and is there anywhere to park?" was
        booked with the parking never mentioned, 6 of 6 times (2026-12-30). Its notes are not applied, and it asks nothing."""
        run, asked, self.also_asked, self.unchecked = self.run, self.also_asked, "", []
        run.emit("also_asked", asked=asked)
        self.timing["model_calls"] += 1
        await run.look_up(messages)
        reply = "".join([delta async for delta in self.stream(
            system_prompt(run.state, recorded=True, said=self.said(), asked=asked), messages + self._said_so_far(), run.model())])
        self._tell(parse_notes(reply)[1])
        for piece in self._drain():
            yield piece

    async def _tell_passed(self, messages: list[dict]) -> AsyncIterator[tuple[str, str]]:
        """What the steps the call went through without a word had to tell the caller (tell_rules)."""
        st = self.run.state
        if st.ended or st.to_check:     # a detail is read back first: it waits for the next reply
            return
        steps, st.passed_over = st.to_tell(), []
        if not steps:
            return
        self.timing["model_calls"] += 1
        heard = messages + self._said_so_far()
        rules = tell_rules(st, steps)
        words = "".join([delta async for delta in self.stream(rules, to_judge(heard), self.run.model())]).strip()
        silent = not words or NOTHING in words.upper() or "?" in words
        st.told |= dict.fromkeys(steps, None if silent else {v: x.value for v, x in st.vars.items() if x.value})
        if silent:
            return
        words = await self._founded(words, [rules, *(m["content"] for m in heard)])
        said = [m["content"] for m in heard if m["role"] == "assistant"]
        if sums.unfounded(words) and not sums.unfounded(words, *said):
            return      # every amount in it has been told them
        self.run.emit("told_passed", steps=steps, said=words)
        self._tell(words)
        for piece in self._drain():
            yield piece

    async def _one_more(self, messages: list[dict], earlier: dict) -> AsyncIterator[tuple[str, str]]:
        """Before a yes is asked for: that what was done before stays, when they may think it changed (one_more_rules)."""
        st = self.run.state
        q = st.questions.open[st.questions.now]
        st.weighed.append([st.questions.now, plain(q["args"])])
        verdict, words = await self._weigh_again(st.tool(st.questions.now), earlier, q["args"], messages)
        if verdict in (ADDS, STAYS):
            self._tell(words)
        for piece in self._drain():
            yield piece

    def _tell(self, words: str) -> None:
        """Say the answer to something they asked on the side. It asks nothing itself: what comes next does."""
        words = words.strip()
        if words and self.spoken and not self.spoken[-1][1].endswith(" "):
            self._say(" ")
        rest = self._shape(words, "ack", "").strip()
        if rest and not rest.endswith("?") and not self._false_handoff(rest):
            self._speak_ack(rest)

    async def _model(self, messages: list[dict], may_call: bool = False, again: bool = True) -> AsyncIterator[tuple[str, str]]:
        """One more reply in the same turn, from the node the call is in now. Its notes are
        not applied: this turn's notes already were, except a detail the caller gave before this step asked for it
        (``_given_early``) and, with ``may_call`` (a move the engine refused) and nothing said yet, a call to one of the
        step's tools, which runs before one last reply. ``again``: words that must not be said may be asked for once
        more."""
        run = self.run
        calls: list[tuple[str, dict]] = []
        tools = run.state.cur().get("tools", []) if may_call and not self.said().strip() else []
        if self.timing["model_calls"]:   # an opening's first request comes through here too
            self.run.emit("second_reply", reason=run.turn_path)
        self.timing["model_calls"] = self.timing.get("model_calls", 0) + 1
        self._mark("second_reply_ms")
        await run.look_up(messages)  # the call may now be in a step with other knowledge bases
        prompt = system_prompt(run.state, recorded=True, said=self.said(), may_call=bool(tools))
        if self.worked_out:      # for the words that were thrown away: these must not guess again
            prompt = f"{prompt}\n\n{sums.again_rules(list(self.worked_out.values()))}"
        said = messages + self._said_so_far()
        stream = self.stream(prompt, said, run.model())
        head, told, speaking, held, moved = "", "", False, False, False
        watched, kept = self._watched() if again else [], []
        async for delta, done in _pieces(self._sums_right(stream, prompt, said)):
            if not speaking:
                head += delta
                if split_notes(head, done or len(head) > NOTES_WINDOW_CHARS) is None:
                    continue
                ops, rest, found = parse_notes(head)
                if run.state.not_among_found({op[1]: op[2] for op in run.state.by_id(ops) if op[0] == "set"}):
                    run.emit("not_among_found", said=rest)
                    held = True             # words for a time there is not
                    break
                if self._checked(ops):      # the call went on. Its words answer what else they asked, before what comes next
                    moved, told = True, rest
                    speaking = True
                    continue
                if self._given_early(ops):  # the call went on, and these words were for this step
                    moved = True
                    break
                elsewhere = self._exit_after_system_step(ops)
                calls += self._calls(ops, run.state.cur()) if tools else []
                if run.state.ended and not again:   # asked once more already, and nothing comes after this
                    elsewhere = False
                if self._holds_calls(calls) or elsewhere:   # and the words that go with it are not said
                    run.emit("second_reply_held", notes=head[:len(head) - len(rest)].strip(), said=rest.strip())
                    calls, held = [], True
                    break
                speaking, delta = True, rest.lstrip()
                if not found and not rest:   # notes never closed: the words are lost in them
                    break
                if not delta:
                    speaking = False
                    head = ""
                    continue
                self._mark("second_first_text_ms")
                if self.spoken and delta and not self.spoken[-1][1].endswith(" "):
                    delta = " " + delta  # after a "one moment" line or a tool's line
            if moved:
                told += delta
                continue
            if watched:      # held until it is read
                kept.append(delta)
                continue
            self._shape(delta, "speak", "")
            for piece in self._drain():
                yield piece
        await _close(stream)
        if kept and not moved:
            words = await self._without_claims("".join(kept), watched, prompt, said)
            self._shape(words, "speak", "")
            for piece in self._drain():
                yield piece
        if moved:
            self._tell(told)
            for piece in self._drain():
                yield piece
            async for piece in self._land(messages, entered=True):
                yield piece
            return
        self._flush_guard()
        for piece in self._drain():
            yield piece
        if held and again and not run.state.questions.now:
            async for piece in self._model(messages, again=False):
                yield piece
        if calls:
            await self._run_calls(calls)
            async for piece in self._model(messages, may_call=False):
                yield piece

    def _watched(self) -> list[str]:
        """What a reply of this turn must not say is done: only in a turn where the system knows something asked for was not
        (a request it held back, a move it refused, a request with everything given and never sent)."""
        st = self.run.state
        known = st.not_sent or st.no_step or st.not_sent_yet()
        return st.undone() if self.claim_check and known else []

    async def _without_claims(self, words: str, undone: list[str], prompt: str, said: list[dict]) -> str:
        """The words as they are, or written once more when they say that something is done which is not (claim_rules)."""
        if not await self._claims(words, undone):
            return words
        self.run.emit("claim_held", said=words)
        self.timing["model_calls"] += 1
        again = "".join([d async for d in self.stream(f"{prompt}\n\n{claimed_rules(words.strip(), undone)}", said, self.run.model())])
        again = parse_notes(again)[1].lstrip()
        if again and not await self._claims(again, undone):
            return again
        self.run.emit("claim_held", said=again, twice=True)    # nothing is better said than that: the caller is asked to say it again
        return ""

    async def _claims(self, words: str, undone: list[str]) -> bool:
        self.timing["model_calls"] += 1
        verdict = "".join([d async for d in self.stream(claim_rules(undone), [{"role": "user", "content": words}], self.claim_check)])
        return verdict.strip().upper().startswith(CLAIMS)

    def _checked(self, ops: list[tuple]) -> bool:
        """Take the model's word on whether what the caller gave earlier fits what was just found
        (CallState.chosen_unseen). Returns whether the call went on with it."""
        st = self.run.state
        fits = next((op[2].lower() for op in ops if op[0] == "set" and op[1] == FITS), None)
        go = next((op[1] for op in st.by_id(ops) if op[0] == "go"), None)
        if fits is None and go in st.nodes and go not in st.exits_after_system_step() and st.all_offered(st.to_check):
            fits = "yes"    # on with it, and it is one of those found: left unsaid, each reply was dropped, and "Sorry, I lost that" said
        if not st.to_check or fits not in ("yes", "no"):
            return False
        details, start = st.to_check, len(st.visited)
        moved = st.judged(fits == "yes", {op[1]: op[2] for op in st.by_id(ops) if op[0] == "set"})
        self.run.moved_this_turn = self.run.moved_this_turn or moved
        self.run.emit("checked", details=details, fits=fits == "yes", path=st.visited[start:] or ([st.node] if moved else []))
        return moved

    def _given_early(self, ops: list[tuple]) -> bool:
        """Keep the details this step collects that the caller gave before it began ("Tuesday, the first time you have"
        in front of the lookup), which the model could note only now. Returns whether that took the call on. Dropped, they
        were asked for again, and the words that went with them were lost: "Which of those times works for you?" was
        asked with no time ever said (2026-12-30)."""
        st = self.run.state
        early = [op for op in st.by_id(ops) if op[0] == "set" and op[1] in st.cur().get("collects", [])
                 and st.vars[op[1]].value is None]
        if not early:
            return False
        before, start = st.node, len(st.visited)
        dest, why = st.transition(early)
        moved = dest != before
        if moved:
            st.passed_over.append(before)       # and what it had to tell is not lost with its words (_tell_passed)
        self.run.moved_this_turn = self.run.moved_this_turn or moved
        self.run.emit("given_early", set=[op[1] for op in early], path=st.visited[start:] or ([dest] if moved else []), why=why)
        return moved

    def _exit_after_system_step(self, ops: list[tuple]) -> bool:
        """The one move a second reply may make: to an ending, a hand-off or a global step
        (CallState.exits_after_system_step). Any other note was already applied this turn. Returns whether the words
        are for a step the call did not go to, so that they would announce what is not happening."""
        st = self.run.state
        go = next((op[1] for op in st.by_id(ops) if op[0] == "go"), None)
        kept, st.then = st.then, None
        ran = {t["id"] for t in self.timing.get("tools", [])}
        if go in st.nodes and st.nodes[go].get("tool") in ran and go not in st.exits_after_system_step():
            # The step that has just run, named once more in front of the words for what it found: "I found your appointment
            # with Dana" was thrown away four times over as a move to a step that runs something, and the caller heard the
            # line for a lost turn (3 of 8, 2027-01-02).
            return False
        if go is None and kept in st.exits_after_system_step() and st.cur()["type"] == "conversation":
            go = kept          # the way the model noted with the caller's yes, now that what they agreed to is sent
        if st.ended and go in st.nodes and st.nodes[go]["type"] in TERMINAL:
            return False   # over already: whatever ending it names, these are the last words, and dropped, the caller heard none
        if go not in st.exits_after_system_step():
            # Not when it only notes where the call goes by itself once they reply: the words are this step's own. Dropped for
            # it four times over, a price went unsaid and the caller heard the line for a lost turn (2027-01-01).
            by_itself = st.cur()["type"] == "conversation" and go == st.way_out(st.cur(), None, after_reply=True)
            return go in st.nodes and go != st.node and _system_step(st.nodes[go], st.channel) and not by_itself
        before, start = st.node, len(st.visited)
        dest, why = st.transition([("go", go)])
        if dest == before:     # it still waits for something, such as a yes: words for the ending would come too soon
            return True
        if st.questions.now:   # asked ahead for the step it leaves: left open, these words were held back for it, and nothing was said
            st.questions.close(st.questions.now)
        self.run.moved_this_turn = True
        self.run.emit("enter", path=st.visited[start:] or [dest], why=f"after a system step ({why}, from {before})")
        return False

    async def _finish(self, messages: list[dict]) -> AsyncIterator[tuple[str, str]]:
        st, run = self.run.state, self.run
        if self.tail:  # a "[" that never closed
            self._say("", final=True)
            for piece in self._drain():
                yield piece
        if self._announced_only():
            # Said a step too early, or with the go left out: the model is asked which it was, once.
            st.announced = True
            async for piece in self._model(messages):
                yield piece
            st.announced = False
        if not (st.ended or st.questions.now or self.asked):
            # The step has told its part and asked nothing, and what follows by itself waits for a yes: "someone will call you
            # within 2 days", "okay, that's all", and the request to stop the lessons was never sent (3 of 3, 2027-01-01).
            self._ask_ahead()
        gap = "" if self.spoken and self.spoken[-1][1].endswith(" ") else " "
        if st.ended:
            node = st.cur()
            action = {"type": node["type"], **({"to": node["destination"]} if node["type"] == "transfer" else {})}
            record = {"id": node["id"], "action": action, "values": st.values()}
            if not run.handoff or run.handoff[-1]["id"] != node["id"]:
                run.handoff.append(record)
                self.ended = record
                run.emit("ended", **record)
        elif st.questions.now:
            if not self.news and (earlier := st.done_before()):     # news: this reply has just told them of it
                async for piece in self._one_more(messages, earlier):
                    yield piece
                gap = "" if self.spoken and self.spoken[-1][1].endswith(" ") else " "
            self._say(gap + st.questions.text(st.questions.now), "step_question")
            for piece in self._drain():
                yield piece
            st.questions.asked()   # only now: cut off while saying it, the caller was not asked
        elif (q := self._question_due() or (question(st, st.cur()) or st.flow["rules"]["lost_turn"] if self._silent() else "")) \
                and not await self._parting(messages):
            self._say(gap + q, "step_question")
            st.pressed = q
            for piece in self._drain():
                yield piece
        self._mark("done_ms")
        handed = st.hand_over(self.asked)
        if handed:
            run.emit("enter", path=[handed], why="moves on once the caller replies")
        if not st.ended:
            run.show_components()
        else:
            run.settle_components(ended=True)
        run.remember(self.said())
        st.note_said_back(self.said())
        run.emit("agent", text=self.said(), parts=[{"source": s, "text": t} for s, t in self.spoken], timing=self.timing)
        logger.info(f"[GRAPH] timing {self.timing}")

    # ---- helpers ---------------------------------------------------------------------------

    async def _parting(self, messages: list[dict]) -> bool:
        """Whether the caller is going (parting_rules), so that the step's question is not put to them after the agent's own
        last words. Read only where the question would be pressed: they gave nothing now, and the last reply asked nothing."""
        st = self.run.state
        pressing = self.gave_nothing and "?" not in st.just_asked and "?" not in st.just_said
        if not (self.second_look and pressing and self.said().strip()) or self.tag or self.owed or self.dropped_handoff:
            return False
        self.timing["model_calls"] += 1
        verdict = "".join([d async for d in self.stream(parting_rules(), to_judge(messages), self.second_look)])
        self.run.emit("parting", verdict=verdict.strip())
        return verdict.strip().upper().startswith(GOING)

    def _announced_only(self) -> bool:
        """Whether the reply told the caller of a transfer that is not happening, and has asked them nothing instead."""
        st = self.run.state
        return (self.dropped_handoff and not (st.ended or self.asked or self.owed or st.questions.now)
                and bool(st.exits_after_system_step()))

    def _question_due(self) -> str:
        """The question code adds to a reply that asked none, while the step still needs something."""
        st = self.run.state
        # An owed read-back is always asked: a value is never left waiting, whatever add_missing_question
        # says (with it off, a reply that skipped the read-back went out with no words at all, 2026-12-12).
        if st.stands_still() and self.said() and not (self.tag or self.owed):    # asked often enough: these words say what is left
            return ""
        if self.asked or not (self.tag or self.owed or self.dropped_handoff or st.nets()["add_missing_question"]):
            return ""
        q = st.flow["read_back_tag"] if self.tag else question(st, st.cur())
        if not q and st.not_sent and st.not_sent["missing"]:
            q = st.var_defs.get(st.not_sent["missing"][0], {}).get("question", "")
        # Added once, not again for as long as the caller gives nothing: "I don't have it to hand" was told that is fine, and
        # then asked for the number again in the same breath, three times over (2026-12-30). Not after a system step: the
        # words may be only "One moment."
        # Nor when the agent has just asked and was told something that is neither a detail nor a question: "7 was the only time
        # that worked" got a goodbye with "Which of those times works better for you?" after it (2026-12-31).
        put_aside = self.gave_nothing and "?" in st.just_asked and "?" not in st.just_said and not self.dropped_handoff
        # Asked again all the same when the last reply asked them nothing either: "I'm setting that up now" went on for as long as
        # the caller said "okay" (12 turns, 2026-12-31), and being told that nothing is running did not stop the model.
        pressed = q == st.pressed and "?" in st.just_asked
        if q and (pressed or put_aside) and self.said() and not (self.tag or self.owed or "tools" in self.timing):
            return ""
        # A dropped hand-off on a step with no question of its own left the caller with silence, turn
        # after turn (2026-12-15): say the agent's held line instead.
        return q or (st.flow["rules"]["handoff_held"] if self.dropped_handoff and not self.said() else "")

    def _silent(self) -> bool:
        """Whether the caller would hear nothing at all: neither the model nor code has anything to say."""
        st = self.run.state
        return not (self.said() or st.ended or st.questions.now or self._question_due())

    def _calls(self, ops: list[tuple], node: dict) -> list[tuple[str, dict | None]]:
        """The calls in the notes to the tools of this step, with what the model left out filled in. None for arguments
        that could not be read."""
        st = self.run.state
        return [(op[1], op[2] if op[2] is None else st.tool_args(st.tool(op[1]), op[2]))
                for op in ops if op[0] == "call" and op[1] in node.get("tools", [])]

    def _calls_anew(self) -> list[tuple[str, dict]]:
        """The model's call that was asked about with a detail that has changed since, with the detail as it is now."""
        st, was = self.run.state, self.run.state.ask_anew
        if was is None or was["talk"] != st.node:
            return []
        st.ask_anew = None
        return [(was["tool"], {**was["args"], **{p: st.vars[p].value or "" for p in was["changed"] if p in was["args"]}})]

    async def _run_calls(self, calls: list[tuple[str, dict]]) -> None:
        for name, args in calls:
            await self._run_tool(self.run.state.tool(name), args)
        self._follow_results()

    def _follow_results(self) -> None:
        """A tool called from a conversation step can settle that step's equation edge (a case reference
        leads to "case opened"): move there now, so the reply after the result is that step's and its
        components show. Without it the call stayed put and the next step was skipped (2026-12-12).
        Only to another conversation step: a system step or an ending needs the caller's next turn."""
        st = self.run.state
        nxt = next((e["to"] for e in st.cur().get("edges", [])
                    if e["condition"]["type"] == "equation" and st.holds(e["condition"])), None)
        if nxt and st.nodes[nxt]["type"] == "conversation":
            st.settle(nxt, walk=False)
            self.run.moved_this_turn = True
            self.run.emit("enter", path=[nxt], why="tool result")

    def _holds_step(self, node: dict) -> bool:
        st = self.run.state
        return node["type"] == "function" and self._hold(st.tool(node["tool"]), fill(node["args"], st.values()), node["id"])

    def _holds_calls(self, calls: list[tuple[str, dict | None]]) -> bool:
        """Whether one of the model's calls must not go out: then none does."""
        st = self.run.state
        for name, args in calls:
            tool = st.tool(name)
            wrong, missing = cannot_take(args, tool["parameters"], [p for p, d in tool["parameters"].items() if not is_optional(d)])
            if wrong or missing:
                st.hold(tool, args or {}, None, missing=missing, wrong=wrong)
                self.run.emit("not_sent", tool=name, args=args or {}, why=wrong or "something is missing")
                return True
            st.questions.agree(name, args)   # the same call again, after its question, is the other way to say yes
            if self._hold(tool, args, None):
                return True
        return False

    def _hold(self, tool: dict, args: dict, step: str | None) -> bool:
        """Whether a request must not go out in this turn: the caller has not said yes to it (asking.py), or an earlier
        one of the same tool with other details is still on its way or was answered only just now, so the caller does
        not know of it yet. Then the call waits in the conversation it came from. ``step``: the function step."""
        st = self.run.state
        if not tool["changes"] or self.runs.done(tool["id"], args) or card_number_in(args):   # nothing would go out
            return False
        agreed = st.questions.may_send(tool["id"], args)
        earlier = agreed and self.runs.overlapping(tool["id"], args) + [
            r for r in self.news if r["tool"] == tool["id"] and plain(r["args"]) != plain(args) and (not failed(r["result"]) or unknown(r["result"]))]
        if (agreed and not earlier) or st.talk is None:
            return False   # with no conversation to wait in, ``_run_tool`` refuses it
        missing = st.missing(step) if step and tool["ask_first"] else []
        st.hold(tool, args, step, missing=missing, earlier=earlier or [])
        self.run.emit("not_sent", tool=tool["id"], args=args,
                      why="an earlier request" if earlier else "something is missing" if missing else
                      "not agreed yet" if st.questions.now else "they said no")
        if step or st.node != self.before:
            self.run.emit("enter", path=[st.node], why="not sent")
        return True

    async def _run_tool(self, tool: dict, args: dict) -> None:
        t0, ask = time.perf_counter(), self.run.state.questions
        if card_number_in(args):
            logger.warning(f"[TOOL] {tool['id']}: a card number in the arguments; refused before the call")
            args, result = without_card_numbers(args), CARD_NUMBER_REFUSAL
        elif not (ask.may_send(tool["id"], args) or self.runs.done(tool["id"], args)):
            result = {"error": "refused: the caller has not agreed to this with the details as they are now"}
        elif not tool["changes"]:
            result = await self.runs.run(tool, args)
        else:
            sent_for = self.run.state.sent_for(args)
            self.run.state.file_result({"tool": tool["id"], "args": args, "result": None, "sent_for": sent_for})
            result = await self.runs.run(tool, args, about=sent_for)
            ask.answer_came(tool["id"], args, result)
            self._record(tool["id"], args, result, tool["response_variables"], t0, sent_for=sent_for)
            return
        self._record(tool["id"], args, result, tool["response_variables"], t0)

    async def _late_answers(self) -> None:
        """What came of the requests the caller cut in on, before the next reply is asked for. A detail changed since
        then: the outside world holds the old one, so the result is kept as what it is, and it fills nothing
        declared to be about the old detail."""
        st = self.run.state
        self.news = await self.runs.settle()
        for late in self.news:
            tool = next((t for t in st.flow["tools"] if t["id"] == late["tool"]), {"response_variables": {}})
            old = {v for detail in st.changed_since({"sent_for": late["about"]}) for v in st.dependents.get(detail, [])}
            fills = {v: path for v, path in tool["response_variables"].items() if v not in old}
            self._record(late["tool"], late["args"], late["result"], fills, time.perf_counter(), sent_for=late["about"])
        unanswered = self.runs.unanswered()
        # The call goes on from the answer, not from a question. One that failed is asked about before another try.
        st.went = st.questions.settle([*self.news, *unanswered])
        if st.went:
            st.held = None
        for waiting in unanswered:   # sent in a turn that was lost: the results do not list it yet
            if not any((r["tool"], r["args"]) == (waiting["tool"], waiting["args"]) for r in st.tool_results):
                st.file_result({"tool": waiting["tool"], "args": waiting["args"], "result": None, "sent_for": waiting["about"]})

    async def _run_code(self, node: dict) -> None:
        t0, values = time.perf_counter(), self.run.state.values()
        result = await run_code(node["code"], values, node["timeout_ms"])
        self._record(node["id"], values, result, node["response_variables"], t0)

    def _record(self, name: str, args: dict, result: dict, response_variables: dict, t0: float,
                sent_for: dict | None = None) -> None:
        """Store what a tool or code node returned, and time it. ``sent_for``: the details a tool that changes
        something outside was sent with; None for any other."""
        st = self.run.state
        st.ran += 1
        self.timing.setdefault("tools", []).append({"id": name, "ms": round((time.perf_counter() - t0) * 1000)})
        self.run.turn_path += f"+tool:{name}"
        news = st.file_result({"tool": name, "args": args, "result": result,
                               **({} if sent_for is None else {"sent_for": sent_for})})
        if not failed(result):
            # What a booking returned stays true when a detail changes later: without its reference the call would book
            # again instead of moving it. An agent that marks no tool may have a booking that looks like a look-up.
            marked = any(t["changes"] for t in st.flow["tools"])
            looked_up_with = list(st.sent_for(args)) if sent_for is None else []
            for var, path in response_variables.items():
                st.store(var, pick(result, path), looked_up_with, lasts=not marked)
        if news:   # a saved result used again is not another call
            self.run.emit("tool", tool=name, args=args, result=result, values=st.values())

    def _said_so_far(self) -> list[dict]:
        said = self.said()
        return [{"role": "assistant", "content": said}] if said else []

    def _begin(self, person_said: str | None = None) -> None:
        self.spoken, self.out, self.asked, self.ended = [], [], False, None
        self.sum_tries, self.worked_out = 0, {}     # the amounts put right in this turn: what was going to be said, and its sum
        self.check, self.held = None, []  # a read-back this reply owes; its questions held until then
        self.tail = ""                      # model text held back while late notes ("[point ...") may be forming
        self.tag = False                    # the read-back added is the short tag
        self.owed = False                   # the reply did not give the read-back it owed
        self.deferred = None                # the model's words held while a quick system step runs
        self.guard_tail = ""                # words held until their sentence ends, to check for a false hand-off
        self.also_asked = ""                # what the caller asked beside what their message had the system do
        self.unchecked = []                 # values the system step ahead is about to check: not said back yet
        self.dropped_handoff = False        # a sentence announcing a transfer that is not happening was dropped
        self.gave_nothing = None            # whether no notes of this turn took anything from the caller or moved the call
        self.tried = False                  # the model was asked once more for notes it left out
        self.foreseen = True                # its words were written for where the call went
        self.run.moved_this_turn, self.run.notes = False, None
        self.run.state.asked_again = self.run.state.not_sent = self.run.state.ask_anew = self.run.state.unsettled = self.run.state.no_step = None
        self.run.state.answered_read_back = False
        self.run.state.found_now, self.run.state.to_check = set(), []
        self.run.state.ran = 0
        self.returned = None                # the step an aside led back to, whose set line was said when it began
        self.run.state.questions.begin(person_said)
        self.run.state.just_said = person_said or ""
        self.news: list[dict] = []          # late answers this reply is the first to know of
        # Per-reply timing, ms from the start of the reply (the turn's commit in the live bot):
        # notes_ms, first_text_ms, second_reply_ms, second_first_text_ms, done_ms, tools, model_calls, mode.
        self.t0, self.timing = time.perf_counter(), {"model_calls": 0, "mode": "speak"}

    def _mark(self, key: str) -> None:
        self.timing.setdefault(key, round((time.perf_counter() - self.t0) * 1000))

    def _shape(self, text: str, mode: str, pending: str) -> str:
        """Speak ``text``. In ack and hold modes only whole sentences that are not questions are
        spoken as they complete; ack drops the questions, hold keeps them for ``_read_back``.
        Returns the unfinished sentence still held back."""
        if mode not in ("ack", "ask", "hold"):
            if text:
                self._guarded(text)
            return pending
        pending += text
        *done, pending = SENTENCE_END.split(pending)
        if mode == "hold" and pending.rstrip().endswith("?"):  # a last question need not wait for the stream to end
            done, pending = [*done, pending], ""
        for i, sentence in enumerate(done):
            sentence = sentence.strip()
            if not sentence:
                continue
            if mode == "hold" and self._reads_back(sentence):
                # The read-back is out: stop holding, and stream the rest of the reply as usual.
                self._say(" ".join([*self.held, sentence]) + " ")
                self.check, self.held = None, []
                rest = " ".join(d.strip() for d in done[i + 1:] if d.strip())
                if rest:
                    self._guarded(rest + " ")
                if pending:
                    self._guarded(pending)
                return ""
            if mode == "hold" and self._false_handoff(sentence):
                continue
            if not sentence.endswith("?"):
                self._speak_ack(sentence)
            elif mode == "hold":
                self.held.append(sentence)
        return pending

    def _checks_handoff(self) -> bool:
        """Whether this reply's sentences are checked for a false hand-off: the call is not at a transfer step
        (where the words announce the real one) and the drop_false_handoff safety net is on. Not used while the
        call moves into a system step (ack mode): a function step may lead to the transfer it announces."""
        st = self.run.state
        return st.cur()["type"] != "transfer" and st.nets()["drop_false_handoff"]

    def _false_handoff(self, sentence: str) -> bool:
        """A sentence announcing a transfer while the call stays out of one: dropped, logged, and the step's
        question asked instead. "Connecting you now." was said with no go in the notes, and no transfer
        happened (2026-12-14)."""
        if not (self._checks_handoff() and claims_handoff(sentence)):
            return False
        self.dropped_handoff = True
        self.run.emit("handoff_claim_dropped", said=sentence.strip())
        logger.warning("[GRAPH] dropped a sentence announcing a hand-off the call is not making")
        return True

    def _held_back(self, sentence: str) -> bool:
        """Whether a sentence must not be said: a false hand-off, a question beside the one code is about to ask (the
        caller answers one question, and it holds the values that would be sent), or one that says the same as it."""
        ask = self.run.state.questions
        return self._false_handoff(sentence) or (ask.now is not None and ("?" in sentence or ask.repeats(sentence)))

    def _guarded(self, text: str) -> None:
        """Speak ``text`` in speak mode. While sentences are checked, words wait until theirs ends, so one that must
        not be said (``_held_back``) never is; a voice reply is spoken sentence by sentence anyway."""
        if not (self._checks_handoff() or self.run.state.questions.now):
            self._say(text)
            return
        # Each sentence keeps the gap before it, not after: a pointer written after the last sentence
        # ("... top right. [point e5]") then goes with its space, as it does unguarded.
        parts = SENTENCE_GAP.split(self.guard_tail + text)
        if len(parts) == 1:
            self.guard_tail = parts[0]
            return
        sentences, gaps = parts[::2], ["", *parts[1::2]]
        self.guard_tail = gaps[-1] + sentences[-1]
        for gap, sentence in zip(gaps, sentences[:-1]):
            if not self._held_back(sentence):
                self._say(gap + sentence)

    def _flush_guard(self) -> None:
        """The reply's stream ended: its last sentence, held by the guard, is checked and said."""
        tail, self.guard_tail = self.guard_tail, ""
        if tail and not self._held_back(tail):
            self._say(tail)

    def _reads_back(self, sentence: str) -> bool:
        """Whether ``sentence`` reads back the value this reply owes: a question with it, or with
        ``implicit_confirm`` any sentence that says it."""
        st = self.run.state
        asks = sentence.endswith("?") or st.flow["implicit_confirm"]
        return asks and spoken(st.vars[self.check].value, sentence)

    def _read_back(self, rest: str) -> None:
        """End of a reply that owed a read-back. If the reply read the value back (in a question,
        or anywhere with ``implicit_confirm``), its held questions are spoken. If not, they are
        dropped and the variable's own read-back question is asked instead (by ``_finish``), so a
        value is never left waiting while the model moves on."""
        if rest.strip():
            (self.held.append if rest.strip().endswith("?") else self._say)(rest.strip())
        st = self.run.state
        # Implicit confirmation needs the value said anywhere; otherwise it must be asked about.
        heard_in = [self.said(), *self.held] if st.flow["implicit_confirm"] else self.held
        if spoken(st.vars[self.check].value, " ".join(heard_in)):
            if self.held:
                gap = " " if self.spoken and not self.spoken[-1][1].endswith(" ") else ""
                self._say(gap + " ".join(self.held))
        else:
            # The reply already said the value ("Thanks, John Doe."): a short tag, not the name twice.
            self.tag = spoken(st.vars[self.check].value, self.said())
            self.owed = True
            self.run.emit("read_back_added", variable=self.check)
        self.held = []

    def _about_to_check(self, node: dict, just_set: set[str]) -> list[str]:
        """The values given on this turn that ``node``, a system step, is about to use. A value too short to
        recognise in a sentence for certain ("no" is in "now") and a choice from a list are left out."""
        st = self.run.state
        if node["type"] not in RUNS_ON_ENTRY:
            return []
        uses = node["code"] if node["type"] == "code" else str(node.get("args", {}))
        return [st.vars[vid].value for vid in just_set & set(st.var_defs)
                if re.search(rf"\b{re.escape(vid)}\b", uses) and st.var_defs[vid].get("type") != "enum"
                and len(norm(st.vars[vid].value or "")) >= UNCHECKED_MIN_CHARS]

    def _speak_ack(self, sentence: str) -> None:
        if self.run.state.questions.repeats(sentence):
            return
        if any(spoken(value, sentence) for value in self.unchecked):
            self.run.emit("unchecked_detail_dropped", said=sentence)
            return
        if self.deferred is not None:
            self.deferred.append(sentence)
        else:
            self._say(sentence + " ")

    def _without_late_notes(self, text: str, final: bool = False) -> str:
        """``text`` without the notes the model wrote among its words ("... top right. [point e11]"). A pointer is
        acted on wherever it is. Anything else came too late to decide this reply, so it is dropped and reported:
        the step still waits for its details and asks again. A bracket that may be notes is held back until it
        closes; one still open at the end of the reply is dropped. "[Settings]" is words."""
        text, self.tail = self.tail + text, ""
        words = ""
        while (start := text.find("[")) >= 0:
            end = closes_at(text, start)
            inside = text[start + 1:end]
            if end is not None and end + 1 == len(text) and not final:
                end = None   # the next character may make it a link: "[Go to billing](https://...)"
            is_link = end is not None and text[end + 1:end + 2] == "("
            if is_link or not (may_be_notes(inside) if end is None else are_notes(inside)):
                words, text = words + text[:start + 1], text[start + 1:]
                continue
            words += text[:start].rstrip()   # the space before it goes with it
            if end is None:
                if not final:
                    self.tail = text[len(text[:start].rstrip()):]
                return words
            ops = note_ops(inside)
            self._point(ops)
            if any(op[0] != "point" for op in ops):
                self.run.emit("late_notes", notes=f"[{inside}]")
            text = text[end + 1:]
        return words + text

    def _say(self, text: str, source: str = "llm", final: bool = False) -> None:
        if source == "llm":
            text = self._without_late_notes(text, final)
        if not self.spoken and not text.strip():
            return
        if not self.spoken:
            text = text.lstrip()
        if text.strip():
            self._mark("first_text_ms")
        self.asked |= "?" in text
        if self.spoken and self.spoken[-1][0] == source:  # one part per source run, not per token
            self.spoken[-1] = (source, self.spoken[-1][1] + text)
        else:
            self.spoken.append((source, text))
        self.out.append((source, text))

    def _drain(self) -> list[tuple[str, str]]:
        out, self.out = self.out, []
        return out


async def _pieces(stream: AsyncIterator[str]) -> AsyncIterator[tuple[str, bool]]:
    """The stream's pieces, each with False, then ("", True) once there are no more."""
    async for piece in stream:
        yield piece, False
    yield "", True
