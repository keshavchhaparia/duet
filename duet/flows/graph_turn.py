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

A tool the model calls (``call TOOL {..}`` in its notes) runs after its short line,
then a second reply speaks with the result. A reply that ends without a question
while the node still needs something gets that node's configured question.
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Awaitable, Callable

from loguru import logger

from .common import env
from .code_node import run_code
from . import page as page_context
from .flow_config import RUNS_ON_ENTRY
from .kb_search import KbSearch
from .graph import DONE, MAX_HOPS, TERMINAL, CallState, component_item, fixed_line, line_after, norm, parse_notes, question, spoken, system_prompt
from .tools import CARD_NUMBER_REFUSAL, call_tool, card_number_in, failed, fill, pick, render, without_card_numbers

# A notes bracket longer than this was never closed: speak the text as it is.
NOTES_WINDOW_CHARS = int(env("FF_NOTES_WINDOW_CHARS", "400"))
# A value shorter than this (letters and digits) is not looked for in a sentence by drop_unchecked_detail.
UNCHECKED_MIN_CHARS = int(env("FF_UNCHECKED_MIN_CHARS", "4"))
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")  # a dot inside an email is not a sentence end
SENTENCE_GAP = re.compile(r"((?<=[.!?])\s+)")  # the same, keeping the gap (a chat reply's line breaks)

# A sentence telling the caller a transfer is happening ("Connecting you now.", "Let me put you through.").
# A question ("Shall I put you through?") or a promise with a condition ("I'll connect you once I have your
# email") is not one. Used by the drop_false_handoff safety net.
# An offer ("I can put you through to sales.") is not one either: only a hand-off said as under way, or about to
# be ("let me", "I'll").
_HAND_OFF = r"(connect|transfer)\s+you|put\s+you\s+through|(pass|hand)\s+you\s+(on|over|along|off|to)"
# Said as already done, it must name a person: "you're connected to the internet" is not a hand-off.
_PERSON = (r"(a|an|the|our|one\s+of\s+our)\s+(\w+\s+)?(person|human|agent|advis[eo]r|specialist|representative|colleague"
           r"|team|teammate)|someone")
_CONNECTED = r"you(\s+are|[’']re|\s+have\s+been|[’']ve\s+been)\s+(now\s+|already\s+)?(connected|transferred|put\s+through)"
HANDOFF_CLAIM = re.compile(
    r"\b((connect|transferr)ing\s+you|putting\s+you\s+through|(passing|handing)\s+you\s+(on|over|along|off|to))\b"
    r"|\b(let\s+me|i[’']ll|i\s+will|i[’']m\s+going\s+to|i\s+am\s+going\s+to)\s+(now\s+|just\s+)?(" + _HAND_OFF + r")\b"
    r"|\bbeing\s+(transferred|connected|put\s+through)\b"
    r"|\b" + _CONNECTED + r"\s+(to|with)\s+(" + _PERSON + r")\b"
    r"|\b(" + _PERSON + r")\s+is\s+(now\s+)?joining\b", re.I)
HANDOFF_CONDITION = re.compile(r"\b(if|once|when|after|before|until|as soon as)\b", re.I)


def claims_handoff(sentence: str) -> bool:
    """Whether a sentence announces a transfer as happening, rather than asking about or promising one."""
    s = sentence.strip()
    return not s.endswith("?") and not HANDOFF_CONDITION.search(s) and bool(HANDOFF_CLAIM.search(s))

Stream = Callable[[str, list[dict], str], AsyncIterator[str]]  # (system, messages, model) -> text deltas
ToolCall = Callable[[dict, dict], Awaitable[dict]]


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
        """File this reply's notes under its spoken text ("[]" when it had none)."""
        if said.strip():
            self.reply_notes[_key(said)] = self.notes or "[]"

    def notes_for(self, spoken: str) -> str:
        """The notes of the reply that said ``spoken``; an interrupted reply's text is a prefix."""
        key = _key(spoken)
        if key in self.reply_notes:
            return self.reply_notes[key]
        return next((n for k, n in self.reply_notes.items() if key and k.startswith(key)), "[]")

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


def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


# Duet: the model sometimes writes its pointer after the words ("... top right. [point e11]") rather than
# in the notes. It is acted on wherever it is and never shown or spoken. A "[" is held back until this
# many characters have passed without a "]", so a bracket split across stream pieces is still caught.
LATE_POINT = re.compile(r"\s*\[\s*point\s+([\w-]+)\s*\]")
LATE_POINT_HOLD = 40

# A second reply sometimes opens with note words but no brackets ("go STEP=Visit type"): never speak them.
BARE_NOTES = re.compile(r"^(?:(?:set|go|confirm|wrong|call|point)\s[^\n]*\n+)+")
NOTE_VERBS = ("set", "go", "confirm", "wrong", "call", "point")


def _maybe_bare_notes(head: str) -> bool:
    """Whether a reply's first words may still turn out to be notes written without brackets
    ("go STEP" on its own line): a verb or part of one, or a verb and its line not yet ended.
    A stream can split right after "go", so a bare verb must be held too."""
    if "\n" in head or len(head) > NOTES_WINDOW_CHARS:
        return False
    return any(v.startswith(head) for v in NOTE_VERBS) or bool(re.match(r"(set|go|confirm|wrong|call|point)\s", head))


def _system_step(node: dict, channel: str = "voice") -> bool:
    """A step the system speaks or acts on: transfer, end, a fixed line, a function or code node."""
    return node["type"] in TERMINAL or node["type"] in RUNS_ON_ENTRY or bool(fixed_line(node, channel))


class Turn:
    """Makes the agent's replies for one call. ``opening`` once, then ``reply`` per caller turn.
    Both yield (source, text) pieces in speaking order: llm, fixed, tool, ending, step_question."""

    def __init__(self, run: CallRun, stream: Stream, tool: ToolCall = call_tool):
        self.run, self.stream, self.tool = run, stream, tool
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
        if st.cur()["type"] in RUNS_ON_ENTRY and self.before:
            # Cut off before a function or code node ran: the call cannot wait there for the caller,
            # so it goes back to where this turn started, with what the notes already recorded
            # (a live call crashed on every turn after this, 2026-12-11).
            self.run.emit("enter", path=[self.before], why="interrupted")
            st.node = self.before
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
        async for piece in self._finish():
            yield piece

    async def reply(self, messages: list[dict], first: AsyncIterator[str] | None = None) -> AsyncIterator[tuple[str, str]]:
        """A reply to the caller's last turn. ``first``: a stream already started (speculation)."""
        self._begin()
        st, run = self.run.state, self.run
        before = self.before = st.node
        await run.look_up(messages)  # a no-op when the pipeline already did it for this turn
        stream = first if first is not None else self.stream(system_prompt(st), messages, run.model())
        self.timing.update(model_calls=1, speculated=first is not None)
        head, mode, calls, pending = "", None, [], ""
        async for delta in stream:
            if mode is None:
                head += delta
                h = head.lstrip()
                if not h:
                    continue
                if not h.startswith("[") or (len(h) > NOTES_WINDOW_CHARS and "]" not in h):
                    logger.warning("[GRAPH] reply had no notes")
                    run.emit("no_notes")
                    mode, text = "speak", h
                elif "]" in h:
                    ops, text, _ = parse_notes(h)
                    run.notes = h[: len(h) - len(text)].strip()
                    self._mark("notes_ms")
                    mode, calls = self._decide(ops, before)
                    if mode == "redo":
                        break
                else:
                    continue
                text = text.lstrip()
            else:
                text = delta
            pending = self._shape(text, "hold" if self.check else mode, pending)
            for piece in self._drain():
                yield piece
        await _close(stream)
        self._flush_guard()
        if self.check:
            self._read_back(pending)
            pending = ""
        if mode is None:  # the stream ended inside an unclosed bracket: nothing to say from it
            run.emit("no_notes")
            mode = "speak"
        if mode == "ack" and pending.strip() and not pending.strip().endswith("?"):
            self._speak_ack(pending.strip())
        for piece in self._drain():
            yield piece

        if calls and mode == "speak":  # the model's short "one moment" line is out: run, then answer
            for name, args in calls:
                tool = st.tool(name)
                await self._run_tool(tool, st.tool_args(tool, args))
            self._follow_results()
            mode = "redo"
        if mode == "redo":
            async for piece in self._model(messages, may_call=True):
                yield piece
        elif mode == "ack":
            async for piece in self._land(messages, entered=True, model_spoke=bool(self.said().strip())):
                yield piece
        async for piece in self._finish():
            yield piece

    # ---- deciding --------------------------------------------------------------------------

    def _decide(self, ops: list[tuple], before: str) -> tuple[str, list]:
        """Apply the notes and choose speak / ack / redo before any word of this reply is spoken."""
        st, run = self.run.state, self.run
        ops = st.by_id(ops)
        node_before = st.nodes[before]
        go = next((op[1] for op in ops if op[0] == "go"), None)
        if go == "back" and st.back:
            go = st.back[-1]
        expected = go if go in st.nodes else before
        calls = [(op[1], op[2]) for op in ops if op[0] == "call" and op[1] in node_before.get("tools", [])]
        visited = len(st.visited)
        dest, why = st.transition(ops)
        run.moved_this_turn = dest != before
        node = st.cur()
        # The model reads back any value it just heard (rule 1 of the reply), wherever that lands the call.
        readback = (st.pending(node) or ("",))[0] == "confirm"
        # The prompt lists each equation edge's next step, so a model that settled the edge without
        # writing "go" still speaks as that step.
        one_hop = expected == before and dest in {e["to"] for e in node_before.get("edges", [])
                                                  if e["condition"]["type"] == "equation"}
        # The model now says a transfer, ending or "checking" in its own words, so words written
        # for a system step the call did not reach would announce something that is not happening.
        promised = expected != before and _system_step(st.nodes[expected], st.channel)
        if run.moved_this_turn and _system_step(node, st.channel):
            mode = "ack"
            if st.nets()["drop_unchecked_detail"]:
                self.unchecked = self._about_to_check(node, {op[1] for op in ops if op[0] == "set"})
            # A fixed line follows the system step at once: the model's words wait, and are said only if
            # the step is slow. Said first, they pre-empted it ("you're all set" twice, 2026-12-11).
            if st.nets(node)["hold_words_before_fixed_line"] and node["type"] in RUNS_ON_ENTRY and line_after(st, node):
                self.deferred = []
        elif promised and dest != expected:
            mode = "redo"
        elif dest == expected or readback or one_hop or why == "implied":
            mode = "speak"
        else:
            mode = "redo"
        # A value awaiting a yes is read back on this turn: hold the reply's questions until it has been.
        owed = mode == "speak" and readback and not calls and st.nets(node)["add_missing_read_back"]
        self.check = st.pending(node)[1] if owed else None
        run.turn_path += f"+{mode}" if mode != "speak" else ""
        self.timing["mode"] = mode
        run.emit("notes", notes=run.notes, before=before, after=dest, why=why, expected=expected, mode=mode,
                 path=st.visited[visited:] or ([dest] if dest != before else []), values=st.values())
        self._point(ops)
        logger.info(f"[GRAPH] notes={run.notes} {before} -> {dest} ({why}) expected={expected} mode={mode}")
        return mode, calls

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
        runs = 0
        while st.cur()["type"] in RUNS_ON_ENTRY:
            node = st.cur()
            # Steps that run something can loop with no one speaking: a tool's reply sends the call to a step
            # whose condition already holds, which leads back to the tool (Pilot study, 2026-12-13: at full
            # CPU, memory growing, until killed). Stop it the way settle() stops a loop of silent steps.
            runs += 1
            if runs > MAX_HOPS:
                raise RuntimeError(f"flow ran {MAX_HOPS} system steps in one turn without speaking, last "
                                   f"{node['id']}: check for a loop")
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
            st.settle(st.after_run(node))
            self.run.emit("enter", path=st.visited[start:] or [st.node], why=node["type"])
        if entered and st.cur()["type"] in TERMINAL and st.cur().get("say_type", "line") == "prompt":
            # A prompt ending: the model's words already said it, or one more reply says it now.
            if not model_spoke:
                async for piece in self._model(messages):
                    yield piece
            return
        fixed = fixed_line(st.cur(), st.channel) if entered else None
        line = render(fixed, st.values()) if fixed else None
        if line:
            # The model said the step's own line before the system step ran: once is enough ("Connecting you
            # now. Connecting you now.", 2026-12-18).
            if not model_spoke and not self.said().strip().endswith(line.strip()):
                self._say(line, "ending" if st.ended else "fixed")
                for piece in self._drain():
                    yield piece
        else:
            async for piece in self._model(messages):
                yield piece

    async def _model(self, messages: list[dict], may_call: bool = False) -> AsyncIterator[tuple[str, str]]:
        """One more reply in the same turn, from the node the call is in now. Its notes are
        not applied: this turn's notes already were, except, with ``may_call`` (a move the engine refused)
        and nothing said yet, a call to one of the step's tools, which runs before one last reply."""
        run = self.run
        calls: list[tuple[str, dict]] = []
        tools = run.state.cur().get("tools", []) if may_call and not self.said().strip() else []
        self.run.emit("second_reply", reason=run.turn_path)
        self.timing["model_calls"] = self.timing.get("model_calls", 0) + 1
        self._mark("second_reply_ms")
        await run.look_up(messages)  # the call may now be in a step with other knowledge bases
        stream = self.stream(system_prompt(run.state, recorded=True, said=self.said(), may_call=bool(tools)),
                             messages + self._said_so_far(), run.model())
        head, speaking = "", False
        async for delta in stream:
            if not speaking:
                head += delta
                h = head.lstrip()
                if not h or (h.startswith("[") and "]" not in h and len(h) <= NOTES_WINDOW_CHARS):
                    continue
                if _maybe_bare_notes(h):
                    continue
                ops, rest, _ = parse_notes(h)
                self._exit_after_system_step(ops)
                calls += [(op[1], op[2]) for op in ops if op[0] == "call" and op[1] in tools]
                speaking, delta = True, BARE_NOTES.sub("", rest.lstrip()).lstrip()
                if not delta:
                    speaking = False
                    head = ""
                    continue
                self._mark("second_first_text_ms")
                if self.spoken and delta and not self.said().endswith(" "):
                    delta = " " + delta  # after a "one moment" line or a tool's line
            self._shape(delta, "speak", "")
            for piece in self._drain():
                yield piece
        await _close(stream)
        self._flush_guard()
        for piece in self._drain():
            yield piece
        if calls:
            st = run.state
            for name, args in calls:
                tool = st.tool(name)
                await self._run_tool(tool, st.tool_args(tool, args))
            self._follow_results()
            async for piece in self._model(messages, may_call=False):
                yield piece

    def _exit_after_system_step(self, ops: list[tuple]) -> None:
        """The one move a second reply may make: to an ending, a hand-off or a global step
        (CallState.exits_after_system_step). Any other note was already applied this turn."""
        st = self.run.state
        go = next((op[1] for op in st.by_id(ops) if op[0] == "go"), None)
        if go not in st.exits_after_system_step():
            return
        before, start = st.node, len(st.visited)
        dest, why = st.transition([("go", go)])
        self.run.moved_this_turn = True
        self.run.emit("enter", path=st.visited[start:] or [dest], why=f"after a system step ({why}, from {before})")

    async def _finish(self) -> AsyncIterator[tuple[str, str]]:
        st, run = self.run.state, self.run
        if self.tail:  # a "[" that never became a pointer: it was part of the words
            self._say("", final=True)
            for piece in self._drain():
                yield piece
        if st.ended:
            node = st.cur()
            action = {"type": node["type"], **({"to": node["destination"]} if node["type"] == "transfer" else {})}
            record = {"id": node["id"], "action": action, "values": st.values()}
            if not run.handoff or run.handoff[-1]["id"] != node["id"]:
                run.handoff.append(record)
                self.ended = record
                run.emit("ended", **record)
        # An owed read-back is always asked: a value is never left waiting, whatever add_missing_question
        # says (with it off, a reply that skipped the read-back went out with no words at all, 2026-12-12).
        elif not self.asked and (self.tag or self.owed or self.dropped_handoff or st.nets()["add_missing_question"]):
            q = st.flow["read_back_tag"] if self.tag else question(st, st.cur())
            # A dropped hand-off on a step with no question of its own left the caller with silence, turn
            # after turn (2026-12-15): say the agent's held line instead.
            if not q and self.dropped_handoff and not self.said().strip():
                q = st.flow["rules"]["handoff_held"]
            if q:
                self._say(f" {q}", "step_question")
                for piece in self._drain():
                    yield piece
        self._mark("done_ms")
        handed = st.hand_over()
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

    async def _run_tool(self, tool: dict, args: dict) -> None:
        t0 = time.perf_counter()
        if card_number_in(args):
            logger.warning(f"[TOOL] {tool['id']}: a card number in the arguments; refused before the call")
            args, result = without_card_numbers(args), CARD_NUMBER_REFUSAL
        else:
            result = await self.tool(tool, args)
        self._record(tool["id"], args, result, tool["response_variables"], t0)

    async def _run_code(self, node: dict) -> None:
        t0, values = time.perf_counter(), self.run.state.values()
        result = await run_code(node["code"], values, node["timeout_ms"])
        self._record(node["id"], values, result, node["response_variables"], t0)

    def _record(self, name: str, args: dict, result: dict, response_variables: dict, t0: float) -> None:
        """Store what a tool or code node returned, and time it."""
        st = self.run.state
        self.timing.setdefault("tools", []).append({"id": name, "ms": round((time.perf_counter() - t0) * 1000)})
        self.run.turn_path += f"+tool:{name}"
        st.tool_results.append({"tool": name, "args": args, "result": result})
        if not failed(result):
            before = st.values()
            for var, path in response_variables.items():
                st.store(var, pick(result, path))
            # A looked-up value that came back different (a new price) takes the yes to the old one with it.
            after = st.values()
            st.drop_dependents({v for v in response_variables if after.get(v) != before.get(v)}, keep=set(response_variables))
        self.run.emit("tool", tool=name, args=args, result=result, values=st.values())

    def _said_so_far(self) -> list[dict]:
        said = self.said()
        return [{"role": "assistant", "content": said}] if said else []

    def _begin(self) -> None:
        self.spoken, self.out, self.asked, self.ended = [], [], False, None
        self.check, self.held = None, []  # a read-back this reply owes; its questions held until then
        self.tail = ""                      # model text held back while a late "[point ..." may be forming
        self.tag = False                    # the read-back added is the short tag
        self.owed = False                   # the reply did not give the read-back it owed
        self.deferred = None                # the model's words held while a quick system step runs
        self.guard_tail = ""                # words held until their sentence ends, to check for a false hand-off
        self.unchecked = []                 # values the system step ahead is about to check: not said back yet
        self.dropped_handoff = False        # a sentence announcing a transfer that is not happening was dropped
        self.run.moved_this_turn, self.run.notes = False, None
        # Per-reply timing, ms from the start of the reply (the turn's commit in the live bot):
        # notes_ms, first_text_ms, second_reply_ms, second_first_text_ms, done_ms, tools, model_calls, mode.
        self.t0, self.timing = time.perf_counter(), {"model_calls": 0, "mode": "speak"}

    def _mark(self, key: str) -> None:
        self.timing.setdefault(key, round((time.perf_counter() - self.t0) * 1000))

    def _shape(self, text: str, mode: str, pending: str) -> str:
        """Speak ``text``. In ack and hold modes only whole sentences that are not questions are
        spoken as they complete; ack drops the questions, hold keeps them for ``_read_back``.
        Returns the unfinished sentence still held back."""
        if mode not in ("ack", "hold"):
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

    def _guarding(self) -> bool:
        """Whether this reply's sentences are checked for a false hand-off: the call is not at a transfer step
        (where the words announce the real one) and the drop_false_handoff safety net is on. Not used while the
        call moves into a system step (ack mode): a function step may lead to the transfer it announces."""
        st = self.run.state
        return st.cur()["type"] != "transfer" and st.nets()["drop_false_handoff"]

    def _false_handoff(self, sentence: str) -> bool:
        """A sentence announcing a transfer while the call stays out of one: dropped, logged, and the step's
        question asked instead. "Connecting you now." was said with no go in the notes, and no transfer
        happened (2026-12-14)."""
        if not (self._guarding() and claims_handoff(sentence)):
            return False
        self.dropped_handoff = True
        self.run.emit("handoff_claim_dropped", said=sentence.strip())
        logger.warning(f"[GRAPH] dropped a hand-off the call is not making: {sentence.strip()!r}")
        return True

    def _guarded(self, text: str) -> None:
        """Speak ``text`` in speak mode. While guarding, words wait until their sentence ends, so one that
        announces a false hand-off is never said; a voice reply is spoken sentence by sentence anyway."""
        if not self._guarding():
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
            if not self._false_handoff(sentence):
                self._say(gap + sentence)

    def _flush_guard(self) -> None:
        """The reply's stream ended: its last sentence, held by the guard, is checked and said."""
        tail, self.guard_tail = self.guard_tail, ""
        if tail and not self._false_handoff(tail):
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
        if any(spoken(value, sentence) for value in self.unchecked):
            self.run.emit("unchecked_detail_dropped", said=sentence)
            return
        if self.deferred is not None:
            self.deferred.append(sentence)
        else:
            self._say(sentence + " ")

    def _late_points(self, text: str, final: bool = False) -> str:
        """``text`` without any pointer written among the words, each one acted on as if in the notes."""
        text, self.tail = self.tail + text, ""
        for ref in LATE_POINT.findall(text):
            self._point([("point", ref)])
        text = LATE_POINT.sub("", text)
        start = text.rfind("[")
        if not final and start >= 0 and "]" not in text[start:] and len(text) - start <= LATE_POINT_HOLD:
            start = len(text[:start].rstrip())  # the space before it goes with it
            text, self.tail = text[:start], text[start:]
        return text

    def _say(self, text: str, source: str = "llm", final: bool = False) -> None:
        if source == "llm":
            text = self._late_points(text, final)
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


# The Responses API refuses a request with no input, and an agent that speaks first with a prompt (not a set
# line) opens with no turns yet. This note stands in for them; it is sent, never stored in the history.
OPENING_INPUT = [{"role": "developer", "content": "The conversation has just started. Open it."}]


def openai_stream(client, extra_body: dict | None = None,
                  options: Callable[[str], dict] = lambda model: {},
                  on_usage: Callable[[object], None] | None = None) -> Stream:
    """A ``Stream`` over the OpenAI Responses API. The live bot and its speculation must
    send identical requests (same ``extra_body``), or a speculated reply is not the same answer.
    ``on_usage`` gets each finished request's token usage (input, cached, output)."""
    def stream(system: str, messages: list[dict], model: str) -> AsyncIterator[str]:
        async def gen():
            turns = [_responses_message(m) for m in messages
                     if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
            resp = await client.responses.create(
                model=model, instructions=system, stream=True, extra_body=extra_body or {}, **options(model),
                input=turns or OPENING_INPUT)
            try:
                async for ev in resp:
                    if ev.type == "response.output_text.delta" and ev.delta:
                        yield ev.delta
                    elif ev.type == "response.completed" and on_usage is not None:
                        on_usage(ev.response.usage)
            finally:
                await resp.close()
        return gen()
    return stream


def _responses_message(m: dict) -> dict:
    """One history message as Responses API input: plain text, or the text and its photos as parts."""
    if not m.get("images"):
        return {"role": m["role"], "content": m["content"]}
    return {"role": m["role"], "content": [{"type": "input_text", "text": m["content"]},
                                           *({"type": "input_image", "image_url": url} for url in m["images"])]}


async def _close(stream) -> None:
    aclose = getattr(stream, "aclose", None)
    if aclose:
        try:
            await aclose()
        except Exception:
            pass
