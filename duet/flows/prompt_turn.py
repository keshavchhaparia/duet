"""One reply of a prompt agent: the model speaks and calls tools natively, and code keeps it honest. No pipecat.

A reply is one or more model requests. Each streams words, tool calls, or both; the words go out sentence by sentence
as they arrive, the calls run together once the request is done, and while there are results the model has not read it
is asked again (at most ``tool_rounds`` times). Ending the conversation, handing it to a person, recording a detail and
pointing at something on the person's page are tools like any other, only code carries them out.

The system prompt and the tool list stay the same for the whole conversation (the tools gain ``point_at`` if a website
page turns up late), and every past turn is sent exactly as it was, so the provider can reuse its work on all of it.
What does change (the page, what the last lookup found) is one message at the very end (``_now``).

The model decides what to do here, where a flow decides for it. What code still guarantees:

* **Only declared tools, with the arguments they declare.** Anything else is not sent; the model reads why.
* **A payment card number goes to no tool** and is never kept with the call that carried it.
* **A question first, where the tool asks for one** (``ask_first``). The first call with some arguments is not sent:
  code asks the question, filled from those same arguments. Only when the person has replied and the model makes the
  very same call again does it go out (asking.py, the same in a flow). Code guarantees that the question was asked,
  heard and answered. Whether that answer meant yes is the model's judgement.
  When an earlier request of that tool went through, the model first reads which, once in a reply, so that the
  question holds only what is new.
  An ending chosen while such a question is still open is held once, for the model to say which of the two they meant.
* **Nothing changed twice, or cancelled half way** (``changes``): those tools go through ToolRuns. That is about the
  very same request. Code cannot tell that two different ones overlap ("the tyre", then "the tyre and the brakes"):
  the model is told beside each result to ask only for what is new, and a business that must be sure gives the agent
  a tool that changes a booking, or refuses the second one itself.
* **No ending or hand-off that is not happening.** A sentence that announces one is held back until the request is
  over, and said only by code, as the ending's own line, when the model really chose that ending. An ending asked for
  together with other tools waits until the model has read their results.
* **Never silence.** A reply with nothing in it becomes the agent's ``fallback_line``.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from dataclasses import dataclass

from loguru import logger

from duet import logs

from . import page as page_context
from .asking import Questions
from .flow_config import is_searched, llm_options
from .graph import _num, CallState, app_events_text, ground_rules, knowledge_text, prompt_text, today_text
from .graph_turn import SENTENCE_GAP, CallRun, claims_handoff
from .history import keep_photos
from .model import LOST_AFTER, OPENING_INPUT, PATIENCE_S, WORKING, _responses_message, guarded_reply, reply_client, whole_items
from .prompt_config import ANSWER, POINT, RECORD
from .tool_runs import ToolRuns, plain
from .tools import CARD_NUMBER_REFUSAL, TEMPLATE, cannot_take, card_number_in, failed, is_optional, log_details, pick, render, without_card_numbers


@dataclass(frozen=True)
class Call:
    """One tool call the model made. ``args``: the JSON it wrote, not read yet."""
    id: str
    name: str
    args: str


@dataclass(frozen=True)
class Request:
    """What one model request needs. ``input``: Responses API input items. ``may_call``: False makes it answer in
    words, with the tools still listed so the request starts the same as every other."""
    system: str
    input: list[dict]
    tools: list[dict]
    model: str
    may_call: bool = True


PromptStream = Callable[[Request], AsyncIterator["str | Call"]]


# ---- what the model is told ------------------------------------------------------------------------

HOW_IT_WORKS = """# How this conversation works
- Your words are said to the person as you write them. Never write notes, tool names or JSON in them.
- To do something, call a tool. Saying it does nothing: never say something is booked, sent, changed or found unless a
  tool's result here says so.
- If a result has an "error", it did not happen: say so plainly and offer another way. If it also has "unknown", the
  system never answered: say you cannot tell yet whether it went through, never that it did or did not.
- When a tool needs something the person has not told you, ask for it. Never make it up.
- Some tools ask the person a question before anything is sent. Call such a tool as soon as you have what it needs:
  the question is asked for you, so never ask them yourself whether to go ahead. Once they clearly say yes, call the
  tool again with exactly the same arguments. If they say no or change something, do not.
- You can do only what your tools do. Never offer or promise anything else, such as asking a colleague, calling back or
  sending something. When you do not know, say so.
- Give a tool a date, a name or any other value in the words the person used ("June 12" stays "June 12"), unless its
  description asks for another form.
- To finish or to pass the person on, call that tool. Its last words are said for you: do not say goodbye or announce
  it yourself."""

NO, SOMETHING_ELSE = "no", "something_else"
JUST_ASKED = """They were asked for you: "{question}" and have replied since. Do what fits their last message:
- they clearly said yes: call {tool} again with exactly the same arguments. Only thanking you or ending the talk is not a yes.
- they changed a detail or added something to it, also beside a yes: call {tool} with that in it.
- they said no, or want to leave it: call their_answer with "no", and say briefly that nothing was sent.
- neither yet, and nothing in the request changes: they asked or said something else. Answer that, and call their_answer with "something_else" in the same
  reply. The question is asked again after your words, so never ask it yourself."""
NOTED = {NO: "Nothing was sent, and they are not asked about it again.",
         SOMETHING_ELSE: "Answer what they said, if you have not yet. The question is asked again after your words."}
# For an agent with several tools that ask first. ``REMOVES`` is an argument of theirs, always listed as needed so that
# the model decides about it; a call without it is taken as "no".
REMOVES = "removes_old"
TOGETHER = ("To change something that already stands when no tool changes it, call the tool that makes the new one and the "
            "one that removes the old one together, in the same reply: they are asked about both in one question.")
REMOVES_OLD = ("true only for a call that itself cancels or deletes something, because they want something else in its place, "
               "such as another time: then call the tool that makes the new one in the same reply. That one, and any other "
               "call, has false.")
ASKED_NEXT = {"sent": False, "note": "Tell them how the other call went. They are asked about this one right after your words, so "
                                     "do not ask them yourself."}
NEW_ONE_TOO = ("Nothing is wrong, this is only a check. You said this call is part of a change. Make the whole change in one "
               "reply: the call that removes the old one, with removes_old true, and the call that makes the new one, with "
               "removes_old false. If nothing comes in its place, make this same call again.")
# Last in the request after a check: without it, the model asked the person in its own words, and code asked them again.
AFTER_A_CHECK = ("Your last call came back for a check, which is between you and the system. The person was asked nothing. Call "
                 "again now, as the check says, without a word to them. Only if you do not know something that the call "
                 "needs, ask them for that and nothing else.")
ONLY_PART = ("not sent: they were asked about {tools} in one question. If they agreed to all of it, call these together again "
             "in one reply, with exactly the same arguments. If they want only this, call it alone again.")
# An optional argument of what makes code say a line of its own.
LANGUAGE = "their_language"
IN_LANGUAGE = 'Leave out when the person speaks the language of this line, which is said for you: "{line}" Otherwise: the ' \
              "language they speak, such as Spanish."
TRANSLATE = """You translate one line that a service says to a person. Reply with the translation only, as one natural spoken
line. Copy every {{name}} exactly as it is, once each, wherever it belongs in the sentence: a value goes there later."""
MAX_TRANSLATED = 500        # lines kept, so that the next conversation in a language does not wait for them

POINT_AT = ("To show them where something on their page is, call point_at with its ref (such as e5) while you tell them "
            "about it. Use only refs listed here, and never say a ref in your words.")
# Added to what the model reads of a tool that asks first, and of a change that went through.
ASKS_FIRST = ("Call it as soon as you have what it needs. Nothing is sent yet: the person is asked for you whether to go ahead, "
              "so never ask them that yourself.")
DONE = ("Unless this result says otherwise, it is done. If they ask for something more, a new request must hold only what is "
        "new, never this again. If they had already asked for another thing that is not done yet, call the tool for it now, "
        "without asking them about it yourself.")
ENDING_NOT_READY = {"error": "not done yet: read the other results first, then call this again if it still fits."}
EARLIER_ONE_FIRST = {"error": "not sent: your earlier call of this tool, with other details, has no answer yet. Tell them you "
                              "are waiting for it, and call this again once its result is shown to you."}
STILL_OPEN = ("not ended yet: they were asked \"{question}\" and nothing was sent. If they said yes, call that tool again now. "
              "Otherwise call this again.")
# A check, not a refusal: worded as an error, the model once took it to mean the addition needed no booking.
NOT_AGAIN = ("Nothing is wrong, this is only a check. {done} went through already and still stands. What they ask for now is "
             "not in it, so it still needs this call: make it again right away, without asking them yourself. Leave out "
             "whatever already went through. If nothing in it did, make the same call. But if they want the earlier one "
             "changed, this call does not change it: it stays, and they would have both. With a tool that removes the "
             "earlier one, call that and this together in one reply. With none, tell them that you cannot.")
ASK_BY_CALLING = ("If they want something that {tools} does and you have what it needs, call it straight away: the person is "
                  "then asked whether to go ahead. Asking them yourself first, or checking what they have just told you, "
                  "makes them answer the same thing twice. If something is still missing, ask only for that.")
CUT_OFF = {"error": "stopped before it finished, because the person spoke."}
STILL_RUNNING = {"pending": True, "note": "sent, and no answer yet. It has not been stopped. If its result comes in it "
                                          "will be shown to you. Until then, never say it is done or that it failed."}


def instructions(st: CallState) -> str:
    """The system prompt. ``st``: the conversation as it was when it started, so this never changes with it."""
    agent = st.flow
    sections = [prompt_text(st, agent["prompt"]), agent["chat_style"] if st.channel == "chat" else agent["style"]]
    # Searched documents change with every turn and go at the end of the request (``_now``).
    if known := whole_knowledge(agent, st.channel):
        sections.append(f"# What you know (answer questions from this; if it is not here, say you are not sure)\n{known}")
    sections.append(today_text(st))
    if st.values():
        sections.append("# Known before the conversation began\n" + "\n".join(
            f"- {st.var_defs[k]['description']}: {v}" for k, v in st.values().items()))
    if in_website(agent):
        sections.append(app_events_text(agent))
    return "\n\n".join([*sections, HOW_IT_WORKS, ground_rules(agent)])


def whole_knowledge(agent: dict, channel: str) -> str:
    """The text of the documents that go into the prompt whole."""
    ids = [k["id"] for k in agent["knowledge_bases"] if not is_searched(k, agent["knowledge_lookup"])]
    return knowledge_text(CallState({**agent, "knowledge_base_ids": ids}, node=agent["start_node_id"], channel=channel))


def in_website(agent: dict) -> bool:
    """Whether the agent was made for a website. One that was not may still be put in one: a page then arrives."""
    return bool(agent["events"] or agent["site_pages"])


def tool_list(agent: dict, page: dict | None) -> list[dict]:
    """The agent's tools, its endings and what every agent can do, as function tools."""
    anything = {"type": ["string", "number", "boolean"]}   # a flow's parameters have a name and a description, no type
    several = len([t for t in agent["tools"] if t["ask_first"]]) > 1
    asks_first = f"{ASKS_FIRST} {TOGETHER}" if several else ASKS_FIRST
    removes = {REMOVES: {"type": "boolean", "description": REMOVES_OLD}} if several else {}
    out = [_function(t["id"], f"{t['description']} {asks_first}" if t["ask_first"] else t["description"],
                     {**({**removes, **_language(t["question"] or agent["rules"]["ask_first"])} if t["ask_first"] else {}),
                      **{p: {**anything, "description": d} for p, d in t["parameters"].items()}},
                     [p for p, d in t["parameters"].items() if not is_optional(d)]
                     + [REMOVES] * bool(t["ask_first"] and removes and REMOVES not in t["parameters"])) for t in agent["tools"]]
    does = {"end": "Ends the conversation.", "transfer": "Passes the person on to someone who can take over."}
    out += [_function(e["id"], f"{does[e['type']]} Use it when {e['when']}.", _language(e["say"]), []) for e in agent["endings"]]
    if any(t["ask_first"] for t in agent["tools"]):
        out.append(_function(ANSWER, "Notes what they answered when they were asked whether to go ahead and it was not a "
                                     "clear yes. They never see this.",
                             {"answer": {"type": "string", "enum": [NO, SOMETHING_ELSE], "description": "no: they do not "
                                         "want it. something_else: they asked or said something that changes nothing in it"}}, ["answer"]))
    if recorded := [d for d in agent["variables"] if d["id"] in {x["id"] for x in agent["details"]}]:
        out.append(_function(RECORD, "Notes down what the person told you, as soon as you know it or it changes. "
                                     "Say your reply in the same turn: they never see this.",
                             {d["id"]: _detail_schema(d) for d in recorded}, []))
    if page or in_website(agent):
        out.append(_function(POINT, "Puts a ring around something on the page the person has open.",
                             {"ref": {"type": "string", "description": "its ref, such as e5"}}, ["ref"]))
    return out


def _language(line: str) -> dict:
    return {LANGUAGE: {"type": "string", "description": IN_LANGUAGE.format(line=line)}} if line.strip() else {}


def _function(name: str, description: str, properties: dict, required: list[str]) -> dict:
    # Not "strict": every call is checked here anyway, with a reason the model can act on.
    return {"type": "function", "name": name, "description": description, "strict": False,
            "parameters": {"type": "object", "properties": properties, "required": required, "additionalProperties": False}}


def _detail_schema(d: dict) -> dict:
    kind = {"number": "number", "boolean": "boolean"}.get(d["type"], "string")
    return {"type": kind, "description": d["description"], **({"enum": d["options"]} if d["type"] == "enum" else {})}


def input_items(messages: list[dict], photos_kept: int) -> list[dict]:
    """The conversation as the model reads it: each past reply's words, calls and results in the order they happened."""
    msgs = [dict(m) for m in messages]
    keep_photos(msgs, photos_kept)
    out: list[dict] = []
    for m in msgs:
        if m["role"] == "user":
            out.append(_responses_message(m))
            continue
        for step in m.get("steps") or [{"text": m["content"]}]:
            if step.get("text", "").strip():
                out.append({"role": "assistant", "content": step["text"].strip()})
            elif "note" in step:
                out.append({"role": "developer", "content": step["note"]})
            out += [{"type": "function_call", "call_id": c["id"], "name": c["name"], "arguments": c["args"]}
                    for c in step.get("calls", [])]
            out += [{"type": "function_call_output", "call_id": c["id"], "output": c["read"]} for c in step.get("calls", [])]
    return out


_translated: dict[tuple[str, str], str] = {}


# ---- the reply ---------------------------------------------------------------------------------------

class PromptTurn:
    """Makes the replies of one conversation. ``steps`` is the reply being made: what was said, called and returned,
    in order, as ``input_items`` sends it back on later turns."""

    def __init__(self, run: CallRun, stream: PromptStream, runs: ToolRuns, system: str, write_phrase=None):
        """``write_phrase``: ``phrasing.write``, None to ask with the phrases there are."""
        self.write_phrase = write_phrase
        self.run, self.stream, self.runs, self.system = run, stream, runs, system
        self.agent = run.state.flow
        self.tools = {t["id"]: t for t in self.agent["tools"]}
        self.endings = {e["id"]: e for e in self.agent["endings"]}
        self.shortened = False
        self.ended: dict | None = None
        self.begin()

    @property
    def questions(self) -> Questions:
        """What was asked before sending (asking.py)."""
        return self.run.state.questions

    def begin(self) -> None:
        self.steps: list[dict] = []
        self.parts: list[dict] = []
        self.ended = None
        self.checked: set[str] = set()      # tools whose earlier requests the model was reminded of in this reply
        self.removing: set[str] = set()     # tools whose call was returned once, for the new one it makes room for
        self.next: list[dict] = []          # what they are asked about once they were told how another call went
        self.again = ""                     # the tool whose question is asked again once they were answered
        self.leaving: dict | None = None    # the ending held back to check an open question
        self.tail, self.held = "", []       # an unfinished sentence; sentences kept back until the calls are known
        self.t0, self.timing = time.perf_counter(), {"model_calls": 0}

    def said(self) -> str:
        return "".join(p["text"] for p in self.parts).strip()

    def open_with(self, line: str) -> str:
        """The agent's first message: code says it, no model."""
        said = self._say(line, "fixed")
        self._finish()
        return said

    async def reply(self, messages: list[dict], shortened: bool = False) -> AsyncIterator[str]:
        """The reply to the person's last message (the end of ``messages``). ``shortened``: older messages were left
        out, so what was written down has to be shown."""
        self.begin()
        self.shortened = shortened
        self.questions.begin(messages[-1]["content"])
        await self._settle()
        await self.run.look_up([{"role": m["role"], "content": m["content"]} for m in messages])
        claimed = ""
        for left in range(self.agent["tool_rounds"], -1, -1):
            calls: list[Call] = []
            before = len(self.said())
            async with aclosing(self.stream(self._request(messages, claimed, may_call=left > 0))) as stream:
                async for item in stream:
                    if isinstance(item, Call):
                        calls.append(item)
                        continue
                    for text in self._hear(item):
                        yield self._say(text)
            for text in self._hear("", last=True):
                yield self._say(text)
            if left == 0:
                self.run.emit("tool_limit", rounds=self.agent["tool_rounds"])
                calls = []
            ending, unread = await self._carry_out(calls)
            if self.leaving and not calls and not any(s.strip().endswith("?") for s in self.held):
                ending = self.leaving       # it looked again, did nothing more and asked nothing: it meant to end
            if self.next and not (unread or self.questions.now):
                await self._ask(self.next)
            if self.again == self.questions.unsettled() and not (ending or unread or self.questions.now) and (
                    self.said() or self.held):
                self.questions.ask_again(self.again)
            claims = [s.strip() for s in self.held if claims_handoff(s)] if not ending else []
            had_claimed, claimed = claimed, claims[-1] if claims else ""
            another = unread or bool(claimed and not had_claimed)   # request, which may end with code's question
            for sentence in self.held:
                asks = sentence.strip().endswith("?") and (ending or another or self.questions.now)
                if not (asks or claims_handoff(sentence) or self.questions.repeats(sentence)):
                    yield self._say(sentence)
            self.held = []
            if claimed:
                self.run.emit("handoff_claim_dropped", said=claimed)
                logger.warning("[PROMPT] dropped a hand-off that is not happening" + (f": {claimed!r}" if log_details() else ""))
            if ending:
                async for text in self._end(ending):
                    yield text
                break
            if self.questions.now:
                yield self._say(self.questions.text(self.questions.now), "tool_question")
                self.questions.asked()      # only now: cut off while saying it, they were not asked
                break
            spoke = len(self.said()) > before
            if another or (calls and not spoke):
                continue
            break
        if not self.said():
            line = self.agent["rules"]["handoff_held"] if claims_handoff(claimed) else self.agent["fallback_line"]
            yield self._say(line, "fallback")
        self._finish()

    def interrupted(self) -> None:
        """The person cut in, or the reply failed. What already happened stays in ``steps``. A call that only read
        was stopped; one that changes something was not, and its result is read on a later turn (``_settle``)."""
        for call in self._open_calls():
            tool = self.tools.get(call["name"])
            self._result(call, STILL_RUNNING if tool and tool["changes"] and call["sent"] else CUT_OFF)
        self.questions.cut_off()
        self.run.emit("interrupted", said=self.said())

    # ---- one request ---------------------------------------------------------------------------------

    def _request(self, messages: list[dict], claimed: str, may_call: bool) -> Request:
        st = self.run.state
        items = input_items([*messages, {"role": "assistant", "content": "", "steps": self.steps}] if self.steps
                            else messages, self.agent["photos_kept"])
        self.timing["model_calls"] += 1
        return Request(self.system, [*(items or OPENING_INPUT), *self._now(claimed)],
                       tool_list(self.agent, st.page), self.run.model(), may_call)

    def _now(self, claimed: str) -> list[dict]:
        """What is true only now, as the last message of the request and never part of the history."""
        st, rules, now = self.run.state, self.agent["rules"], []
        if st.page:
            now.append(f"# On the person's screen now\n{rules['beside_screen']}\n\n{page_context.describe(st.page)}\n\n"
                       f"{POINT_AT}\n{rules['screen_grounding']}")
            if not in_website(self.agent):
                now.append(app_events_text(self.agent))
        if st.quarry_kbs():
            found = knowledge_text(st).removeprefix(whole_knowledge(self.agent, st.channel)).strip()
            now.append(f"# From your documents\n{found}")
        if self.shortened and st.values():
            now.append("# Written down so far\n" + "\n".join(
                f"- {st.var_defs[k]['description']}: {v}" for k, v in st.values().items()))
        asked = self.questions.unsettled() if self.questions.now is None and not self.again else None
        if asked:
            now.append(JUST_ASKED.format(question=self.questions.text(asked),
                                         tool=" and ".join(self.questions.together(asked))))
        asks_first = [t["id"] for t in self.agent["tools"] if t["ask_first"]]
        just_read = {c["name"] for c in self.steps[-1].get("calls", [])} & set(self.tools) if self.steps else set()
        # As the turn begins and after a lookup. Never after a booking, which it could take as a reason to book again.
        begins = not (self.steps or asked)
        if asks_first and (begins or just_read and just_read.isdisjoint(asks_first)):
            now.append(ASK_BY_CALLING.format(tools=" or ".join(asks_first)))
        if self.steps and self.steps[-1].get("checked"):
            now.append(AFTER_A_CHECK)
        if claimed:
            now.append(f'You wrote "{claimed}", but no tool was called, so it was not said and is not happening. '
                       "Call the tool for it now, or answer without announcing it.")
        return [{"role": "developer", "content": "\n\n".join(now)}] if now else []

    # ---- the words -------------------------------------------------------------------------------------

    def _hear(self, delta: str, last: bool = False) -> list[str]:
        """The sentences now complete and safe to say. One that may turn out untrue, or be asked by code instead, is
        kept back with everything after it until the request's calls are known."""
        parts = SENTENCE_GAP.split(self.tail + delta)
        sentences, gaps = parts[::2], ["", *parts[1::2]]
        whole = [gap + s for gap, s in zip(gaps, sentences)]
        self.tail = "" if last else whole.pop()
        out = []
        for sentence in whole:
            if not sentence.strip():
                continue
            if self.held or self._doubtful(sentence):
                self.held.append(sentence)
            else:
                out.append(sentence)
        return out

    def _doubtful(self, sentence: str) -> bool:
        asks = sentence.strip().endswith("?") and any(t["ask_first"] for t in self.agent["tools"])
        open_ = self.questions.unsettled()      # its question may be about to follow
        return asks or claims_handoff(sentence) or bool(open_ and self.questions.repeats(sentence, open_))

    def _say(self, text: str, source: str = "llm") -> str:
        """Record ``text`` as said and return it, spaced from what came before."""
        said = "".join(p["text"] for p in self.parts)
        text = text if said and text[:1].isspace() else (" " if said and not said[-1:].isspace() else "") + text.lstrip()
        self.timing.setdefault("first_text_ms", self._ms())
        if not self.steps or "text" not in self.steps[-1]:
            self.steps.append({"text": ""})
        self.steps[-1]["text"] += text
        self.parts.append({"source": source, "text": text})
        return text

    # ---- the calls ------------------------------------------------------------------------------------

    async def _carry_out(self, calls: list[Call]) -> tuple[dict | None, bool]:
        """Do what the model asked for in one request, together. Returns the ending it chose, if it may happen now,
        and whether there is a result it still has to read."""
        if not calls:
            return None, False
        made = [{"id": c.id, "name": c.name, "args": c.args or "{}", "read": "", "sent": False} for c in calls]
        self.steps.append({"calls": made})
        unread, endings, running, to_ask, how = False, [], {}, [], {}
        for call in sorted(made, key=lambda c: c["name"] != ANSWER):    # first: an ending beside a no may happen
            args, refusal = self._read_args(call)
            language = str(args.pop(LANGUAGE, "")) if self._is_ours(LANGUAGE, call["name"]) else ""
            removes = self._is_ours(REMOVES, call["name"]) and str(args.pop(REMOVES, "")).lower() == "true"
            how[call["id"]] = {"language": language, "removes": removes}
            if refusal:
                self._result(call, refusal)
                unread = True
            elif call["name"] in self.endings:
                endings.append((call, language))
            elif call["name"] == ANSWER:
                unread |= self._answered(call, args)
            elif call["name"] == RECORD:
                unread |= self._record(call, args)
            elif call["name"] == POINT:
                unread |= self._point(call, args)
            elif self.runs.done(call["name"], args):    # nothing goes out, so there is nothing to ask or to fill in
                self._result(call, await self.runs.run(self.tools[call["name"]], args), done=True)
                unread = True
            elif self.runs.overlapping(call["name"], args):
                self._result(call, EARLIER_ONE_FIRST)
                unread = True
            elif not self.questions.agree(call["name"], args):      # the very same call again, once answered, is the yes
                to_ask.append((call, args))
            else:
                # The same call twice in one request is one call.
                running.setdefault(_same(call["name"], args), (args, []))[1].append(call)
        unread |= bool(running or to_ask)
        self._all_or_none(running, to_ask)
        await asyncio.gather(*(self._send_in_turn(linked) for linked in self._linked(running)))
        # Last, because a call that goes out settles its own tool's question.
        changed = any(self.tools[same[0]["name"]]["changes"] for _, same in running.values())
        asks = [{"call": call, "tool": call["name"], "args": args, **how[call["id"]]} for call, args in to_ask]
        if asks and not changed:
            await self._ask(asks)
        elif asks and all("error" not in _read(c) for _, same in running.values() for c in same):
            self.next = asks
            self.checked |= {a["tool"] for a in asks}   # made beside the one that went out, so it is not that one again
            self.removing |= {a["tool"] for a in asks if a["removes"]}      # asked about after the words: no check then
            for ask in asks:
                self._result(ask["call"], ASKED_NEXT)
        else:
            for ask in asks:
                self._result(ask["call"], {"error": "not sent: first tell the person how the other call went. Then call this again."})
        chosen = None
        for call, language in endings:
            if unread or chosen or self.next:
                self._result(call, ENDING_NOT_READY)
                unread = unread or not (chosen or self.next)
            else:
                ending = {**self.endings[call["name"]], "call": call, "language": language}
                if left := self._left_open():
                    self._result(call, left)
                    self.leaving, unread = ending, True
                else:
                    chosen = ending
        return chosen, unread

    def _read_args(self, call: dict) -> tuple[dict, dict | None]:
        """The call's arguments, or why it cannot be made. A card number is taken out of what is kept."""
        name = call["name"]
        schema = next((t["parameters"] for t in tool_list(self.agent, self.run.state.page) if t["name"] == name), None)
        if schema is None:
            return {}, {"error": f"there is no tool called {name}."}
        try:
            args = json.loads(call["args"])
        except ValueError:
            args = None
        wrong, missing = cannot_take(args, schema["properties"], [
            p for p in schema["required"] if p != REMOVES or not self._is_ours(REMOVES, name)])
        if not isinstance(args, dict):
            call["args"] = "{}"
            return {}, {"error": f"not sent: {wrong}. Call it again."}
        args = {k: v for k, v in args.items() if v is not None}
        if card_number_in(args):
            logger.warning(f"[PROMPT] {name}: a card number in the arguments; refused before the call")
            call["args"] = json.dumps(without_card_numbers(args), ensure_ascii=False)
            return {}, CARD_NUMBER_REFUSAL
        problems = [wrong] * bool(wrong) + [f"'{k}' is missing: ask the person if you do not know it" for k in missing]
        return args, {"error": f"not sent: {'; '.join(problems)}."} if problems else None

    def _is_ours(self, argument: str, name: str) -> bool:
        """Whether this argument of a call is one Duet added (``tool_list``). A tool with its own of that name keeps it."""
        tool = self.tools.get(name)
        return name in self.endings or bool(tool and tool["ask_first"] and argument not in tool["parameters"])

    def _all_or_none(self, running: dict, to_ask: list) -> None:
        """A yes to a question about several requests lets all of them go or none. Where the model called only some, or
        changed one, the rest are taken out of ``running``."""
        going = {calls[0]["name"] for _, calls in running.values()}
        for key, (args, calls) in list(running.items()):
            name, linked = calls[0]["name"], set(self.questions.together(calls[0]["name"]))
            if linked <= going:
                continue
            del running[key]
            forgot = self.questions.only_part(name)
            if forgot and linked.isdisjoint(call["name"] for call, _ in to_ask):
                for call in calls:
                    self._result(call, {"error": ONLY_PART.format(tools=" and ".join(self.questions.together(name)))})
            else:
                to_ask += [(call, args) for call in calls]

    def _linked(self, running: dict) -> list[list]:
        """The calls to send, those agreed to in one question together and in its order."""
        by_tool = {calls[0]["name"]: (args, calls) for args, calls in running.values()}
        linked = {tuple(tools) for name in by_tool if len(tools := self.questions.together(name)) > 1}
        joint = {t for tools in linked for t in tools}
        return [[by_tool[t] for t in tools] for tools in linked] + [
            [(args, calls)] for args, calls in running.values() if calls[0]["name"] not in joint]

    async def _send_in_turn(self, linked: list[tuple[dict, list[dict]]]) -> None:
        """Send one after the other, and stop at the first that did not go through: what comes after it relied on it."""
        for i, (args, calls) in enumerate(linked):
            result = await self._send(calls, args)
            if not failed(result):
                continue
            name = calls[0]["name"]
            if done := [earlier[0]["name"] for _, earlier in linked[:i]]:
                for call in calls:
                    self._result(call, {**result, "already_done": done, "note": "tell them exactly what stands now, and "
                                        "offer to put back what is gone."})
            for _, rest in linked[i + 1:]:
                self.questions.close(rest[0]["name"])
                for call in rest:
                    self._result(call, {"error": f"not sent, because {name} did not go through. Nothing changed here."})
            return

    def _answered(self, call: dict, args: dict) -> bool:
        """Note an answer that was not a yes; True when the model has to know that it could not be."""
        what, tool_id = args["answer"], self.questions.unsettled()
        if what not in NOTED or not tool_id:
            self._result(call, {"error": "nothing they were asked is waiting for an answer." if what in NOTED
                                else f"answer must be one of: {', '.join(NOTED)}."})
            return True
        if what == NO:
            self.questions.decline(tool_id)
        else:
            self.again = tool_id
        self._result(call, {"noted": what, "note": NOTED[what]})
        return False

    async def _in_language(self, line: str, language: str) -> str:
        """A line of the agent's in the person's language, its {{names}} kept: what is filled in there is never sent to
        be translated. The line as it is when that fails, because any words are better than none."""
        key = (language.strip().lower(), line)
        if not key[0] or not line.strip():
            return line
        if key not in _translated:
            asked = [{"role": "user", "content": f"Language: {language.strip()[:40]}\nLine: {line}"}]
            try:
                async with asyncio.timeout(LOST_AFTER * PATIENCE_S), aclosing(
                        self.stream(Request(TRANSLATE, asked, [], self.run.model(), may_call=False))) as stream:
                    said = "".join([t async for t in stream if isinstance(t, str)]).strip()
            except Exception as exc:
                logs.raised("[PROMPT] translating a line", exc, log_details())
                return line
            if not said or sorted(TEMPLATE.findall(said)) != sorted(TEMPLATE.findall(line)):
                logger.warning("[PROMPT] a translated line lost or gained a detail; said as it was written")
                return line
            if len(_translated) >= MAX_TRANSLATED:
                _translated.clear()
            _translated[key] = said
        return _translated[key]

    async def _ask(self, asks: list[dict]) -> None:
        """Hold these calls ({"call", "tool", "args", "language", "removes"}) back and have code ask about them, in one
        question at the end of this reply. One request of each tool at a time."""
        self.next, first = [], {}
        for ask in asks:
            if first.setdefault(ask["tool"], ask) is not ask:
                self._result(ask["call"], {"error": "not sent: another question is being asked first. Call it again later."})
        asks = list(first.values())
        if len(asks) == 1 and asks[0]["removes"] and asks[0]["tool"] not in self.removing:
            self.removing.add(asks[0]["tool"])
            self._check(asks[0]["call"], NEW_ONE_TOO)
            return
        asks = _in_order([{**a, "removes": a["removes"] or a["tool"] in self.removing} for a in asks])
        replaces = any(a["removes"] for a in asks) and len(asks) > 1
        again = {} if replaces else {a["tool"]: done for a in asks if a["tool"] not in self.checked
                                     and (done := self.runs.went_through(a["tool"]))}
        if again:
            self.checked |= set(again)
            for a in asks:
                done = again.get(a["tool"])
                if done:
                    self._check(a["call"], NOT_AGAIN.format(done=json.dumps(done, ensure_ascii=False)))
                else:
                    self._result(a["call"], {"error": "not sent: read the other result first, then call this again too."})
            return
        if self.write_phrase:       # almost always written by now, while the conversation started
            needed = [(self.tools[a["tool"]], self.questions.phrase_for(a["tool"], a["args"])) for a in asks]
            await asyncio.gather(*(self.write_phrase(self.agent, tool, names) for tool, names in needed if names is not None))
        lines = await asyncio.gather(*(self._line(a, last=a is asks[-1]) for a in asks))
        self.questions.wait_for_all([{"tool": a["tool"], "args": a["args"], "line": line} for a, line in zip(asks, lines)])
        same = "this" if len(asks) == 1 else " and ".join(a["tool"] for a in asks) + " together"
        for a in asks:
            self._result(a["call"], {"sent": False, "asked": self.questions.text(a["tool"]),
                                     "note": f"If they say yes, call {same} again with exactly the same arguments."})

    def _check(self, call: dict, what: str) -> None:
        """Return a call to the model before the person is asked about it."""
        self._result(call, {"sent": False, "check": what})
        self.steps[-1]["checked"] = True

    async def _line(self, ask: dict, last: bool) -> str | None:
        """What is asked about this call in the person's language, None to ask it as the agent has it."""
        template = self.questions.template(ask["tool"], ask["args"], last) if ask["language"] else None
        return await self._in_language(template, ask["language"]) if template else None

    def _left_open(self) -> dict | None:
        """Why the conversation should not end yet: a question that was answered, with no call since. Said once for each
        question, so a model that means to end does. The person who said yes would leave believing it was done."""
        tool_id = self.questions.unsettled()
        if tool_id is None or self.questions.open[tool_id].get("reminded"):
            return None
        self.questions.open[tool_id]["reminded"] = True
        return {"error": STILL_OPEN.format(question=self.questions.text(tool_id))}

    async def _send(self, calls: list[dict], args: dict):
        tool, t0 = self.tools[calls[0]["name"]], time.perf_counter()
        for call in calls:
            call["sent"] = True
        try:
            result = await self.runs.run(tool, args)
        except Exception as exc:            # a tool that breaks is a result to talk about, not a broken reply
            logs.raised(f"[PROMPT] tool {tool['id']}", exc, log_details())
            result = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        self.timing.setdefault("tools", []).append({"id": tool["id"], "ms": round((time.perf_counter() - t0) * 1000)})
        for call in calls:
            self._result(call, result, done=tool["changes"] and not failed(result))
        self.questions.answer_came(tool["id"], args, result)
        self._done(tool, args, result)
        return result

    def _done(self, tool: dict, args: dict, result) -> None:
        """A call came back: fill in what it was asked for."""
        if not failed(result):
            for detail, path in tool["response_variables"].items():
                self.run.state.store(detail, pick(result, path))
        self.run.emit("tool", tool=tool["id"], args=args, result=result, values=self.run.state.values())

    async def _settle(self) -> None:
        """Calls the model has not read the answer of, because the person cut in or the turn was lost: it reads them
        before it says anything else. Written as a note where it happened, because the history before it must stay as
        it was sent."""
        late_answers = await self.runs.settle()
        self.questions.settle([*late_answers, *self.runs.unanswered()])
        for late in late_answers:
            tool = self.tools[late["tool"]]
            self._done(tool, late["args"], late["result"])
            done = "" if failed(late["result"]) else f"\n{DONE}"
            self.steps.append({"note": f"The {tool['id']} call you made earlier with {json.dumps(late['args'], ensure_ascii=False)} "
                                       f"has now finished. Its result: {self._readable(late['result'])}{done}"})

    def _record(self, call: dict, args: dict) -> bool:
        """Note details down; True when one was not accepted and the model should know."""
        st = self.run.state
        values = {k: str(v).lower() if isinstance(v, bool) else v for k, v in args.items()}
        refused = [k for k, v in values.items() if st.var_defs[k]["type"] == "number" and _num(v) is None]
        refused += st.submit({k: v for k, v in values.items() if k not in refused})
        kept = {k: v for k, v in values.items() if k not in refused}
        self._result(call, {"recorded": kept, **({"error": "not a value it can have: " + ", ".join(refused)} if refused else {})})
        if kept:
            self.run.emit("recorded", recorded=kept, values=st.values())
        return bool(refused)

    def _point(self, call: dict, args: dict) -> bool:
        action = page_context.point_action(self.run.state.page, str(args["ref"]))
        if action is None:
            self.run.emit("page_action_refused", ref=str(args["ref"]))
            self._result(call, {"error": "that is not on the page they have open."})
            return True
        self.run.emit("page_action", **action)
        self._result(call, {"shown": action["name"]})
        return False

    def _result(self, call: dict, result, done: bool = False) -> None:
        call["read"] = self._readable(result) + (f"\n{DONE}" if done else "")

    def _readable(self, result) -> str:
        return json.dumps(result, ensure_ascii=False, default=str)[: self.agent["tool_result_chars"]]

    def _open_calls(self) -> list[dict]:
        return [c for s in self.steps for c in s.get("calls", []) if not c["read"]]

    # ---- the end ------------------------------------------------------------------------------------------

    async def _end(self, ending: dict) -> AsyncIterator[str]:
        """Say the ending's line, then end. In that order: cut off while the line is being said, the conversation goes
        on, as it would between people."""
        st = self.run.state
        line = render(await self._in_language(ending["say"], ending["language"]), st.values()).strip()
        if not self.said().endswith(line):
            yield self._say(line, "ending")
        self._result(ending["call"], {"ok": True})
        st.enter(ending["id"])
        self.run.emit("enter", path=[ending["id"]], why="prompt")
        action = {"type": ending["type"], **({"to": ending["destination"]} if ending["type"] == "transfer" else {})}
        self.ended = {"id": ending["id"], "action": action, "values": st.values()}
        self.run.handoff.append(self.ended)
        self.run.emit("ended", **self.ended)

    def _finish(self) -> None:
        self.timing["done_ms"] = self._ms()
        self.run.emit("agent", text=self.said(), parts=self.parts, timing=self.timing)
        logger.info(f"[PROMPT] timing {self.timing}")

    def _ms(self) -> int:
        return round((time.perf_counter() - self.t0) * 1000)


def _read(call: dict) -> dict:
    """The result of a call as the model reads it."""
    try:
        read = json.JSONDecoder().raw_decode(call["read"])[0]
    except ValueError:      # cut to the length the model reads, or no JSON
        return {}
    return read if isinstance(read, dict) else {}


def _in_order(asks: list[dict]) -> list[dict]:
    """The order to send them in: as the model made them, but what removes the old one last, so that a new one that
    fails costs the person nothing. Unless every value it has fits the new one too: then the system it goes to could not
    tell them apart, and it has to go before there is a new one."""
    def values(ask: dict) -> set[str]:
        return {str(v).lower() for v in plain(ask["args"]).values()}

    new = [a for a in asks if not a["removes"]] or asks      # all said to remove: one of them is the new one
    first = [a for a in asks if a["removes"] and any(values(a) < values(n) or (a not in new and values(a) == values(n)) for n in new)]
    middle = [a for a in new if a not in first]
    return first + middle + [a for a in asks if a not in first and a not in middle]


def _same(name: str, args: dict) -> str:
    """One name for a call however its arguments are ordered or typed."""
    return json.dumps([name, plain(args)], sort_keys=True)


# ---- the model -----------------------------------------------------------------------------------------

def responses_stream(agent: dict, cache_key: str = "", on_event: Callable[[dict], None] = lambda e: None,
                     client=None) -> PromptStream:
    """A ``PromptStream`` over the OpenAI Responses API, guarded like a flow's (model.py). ``cache_key`` keeps one
    conversation's requests together, so each finds the last one's prompt already read."""
    client = client or reply_client()

    def options(model: str) -> dict:
        return llm_options(agent, model)

    def stream(request: Request) -> AsyncIterator[str | Call]:
        async def open_(model: str):
            resp = await client.responses.create(
                model=model, instructions=request.system, input=request.input, stream=True, prompt_cache_key=cache_key,
                **({"tools": request.tools, "tool_choice": "auto" if request.may_call else "none"} if request.tools else {}),
                **options(model))
            async with aclosing(whole_items(resp)) as events:
                async for ev in events:
                    if ev.type == "response.output_text.delta" and ev.delta:
                        yield ev.delta
                    elif ev.type == "response.function_call_arguments.delta":
                        yield WORKING       # long arguments are not a model that went quiet
                    elif ev.type == "response.output_item.done" and ev.item.type == "function_call":
                        yield Call(ev.item.call_id, ev.item.name, ev.item.arguments)
                    elif ev.type in ("response.failed", "error"):
                        raise RuntimeError(f"the model reported {ev.type}")
        return guarded_reply(open_, request.model, options, on_event)
    return stream
