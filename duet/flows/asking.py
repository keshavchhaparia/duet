"""The one switch on a tool that needs the customer's yes: ``"ask_first": true``. The same for flows and prompt agents.

Such a tool is not sent the first time it is reached. Code asks the person, with the very arguments it is about to send,
and it goes out only once they have said yes to exactly those. Other arguments are another question. So whatever the
model says or skips, and whatever route led to the tool, nothing is sent that the person was not asked about.

A yes answers only the question they have just heard: it counts in their very next turn. After anything else ("is there
parking?") the question is asked again, because a yes by then may be to something the agent said since.

Code knows whether the question was asked, heard to its end and answered since (``agree``). Whether that answer means
yes is the model's judgement, and it says so in one way: a prompt agent's model calls the tool again with the same
arguments (and notes anything else with ``their_answer``), and a flow's model notes it like any other detail, ``set
TOOL=yes`` (or ``no``, or ``open`` when they said something else). When its notes say nothing of the kind, it is asked for them once more. No words are matched.

Several tools may share one question, because the person decides about them as one thing: moving a booking is a new one
and a cancellation. They then say yes or no to all of it.

The question is the tool's ``question`` ("Shall I book {{service}} for {{day}}?", its own arguments in it), or one made
from the arguments when it has none, or when one it names was left out: with the phrase written for it (phrasing.py), or
by naming each argument until there is one.
"""

from __future__ import annotations

import copy
import re
from datetime import date

from . import phrasing
from .flow_config import DEFAULTS
from .text import letters, says
from .tool_runs import plain, unknown
from .tools import TEMPLATE, failed, render

APP_EVENT = "App event:"                # how conversation.event writes what the website reported: not the person speaking


ISO_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
SENTENCES = re.compile(r"(?<=[.!?\u0964\u3002\uff01\uff1f])\s*")


def _given(args: dict) -> dict:
    return {name: str(value) for name, value in plain(args).items() if str(value).strip()}


def _as_said(given: dict) -> dict:
    """The arguments with a date written the way people say it. A person was asked about "2027-03-14" (2026-12-31)."""
    def said(value: str) -> str:
        try:
            day = date.fromisoformat(value) if ISO_DAY.fullmatch(value) else None
        except ValueError:
            day = None
        return f"{day:%A, %B} {day.day}, {day.year}" if day else value
    return {name: said(value) for name, value in given.items()}


def _own_line(tool: dict, given: dict) -> str | None:
    """The tool's own question, when every argument it names is given. One left out right in front of another that is given goes
    without a trace: "book Fig the {{size}} {{pet}}" for a cat, which has no size."""
    line = re.sub(r"\{\{\s*(\w+)\s*\}\}\s+(?=\{\{\s*(\w+)\s*\}\})", lambda m: m[0] if m[1] in given or m[2] not in given else "",
                  tool["question"].strip())
    return line if line and all(name in given for name in TEMPLATE.findall(line)) else None


def line_for(tool: dict, args: dict, rule: str, show=lambda name, value: value) -> str:
    """The question for a call with these arguments, not filled in when it is the tool's own. ``rule``: the agent's
    ``rules.ask_first``, for a tool with none. ``show``: how an argument appears in a question made from them."""
    given = _given(args)
    if own := _own_line(tool, given):
        return own
    details = ", ".join(f"{name.replace('_', ' ')} {show(name, value)}" for name, value in given.items())
    request = tool["id"].replace("_", " ").capitalize() + (f": {details}" if details else "")
    return rule.replace("{request}", request)


def wording(tool: dict, args: dict, rule: str, given: dict | None = None) -> str:
    """The question as it is asked. ``given``: the arguments as they appear in it, when not as they are."""
    given = given or _given(args)
    line = line_for(tool, args, rule, lambda name, value: given[name])
    return render(line, given).strip() if line == _own_line(tool, given) else line


MORE = "{request}."      # a request with others after it in the same question


class Questions:
    """What one conversation has asked before sending. ``open``: tool -> {"args", "asked_at", "yes", ...}, the last
    question of each tool until it is sent; ``asked_at`` counts the person's turns by then, None while it has not been
    heard. ``action``: the phrase its question is made with, None without one; kept, so that a question already asked does
    not change when a phrase is written later. ``line``: the question in the person's language, with its arguments still
    to be filled in, None for the agent's own. ``with``: the tools asked about in the same question, itself included, in
    the order they are sent. ``no_at``: the turn they said no in, None while they have not. The question is kept then, so
    that it is not asked again until something in it changes or they ask for it. What else ``wait`` is given is kept with
    it."""

    def __init__(self, agent: dict):
        self.tools = {t["id"]: t for t in agent["tools"]}
        self.rule = agent["rules"]["ask_first"]
        own_rule = self.rule != DEFAULTS["flow"]["rules"]["ask_first"]
        self.english = not own_rule     # an agent in another language has a rule of its own
        self.action_rule = None if own_rule else agent["rules"]["ask_first_action"]
        self.open: dict[str, dict] = {}
        self.turns = 0
        self.now: str | None = None     # the tool whose question ends the reply being made, or ended the last one

    def begin(self, person_said: str | None) -> None:
        """A reply starts, to what the person said (None: to nothing)."""
        self.now = None
        self.turns += person_said is not None and not person_said.startswith(APP_EVENT)

    def wait(self, tool_id: str, args: dict, **more) -> None:
        """Hold this call back: its question ends this reply."""
        more = {"action": self.action(tool_id, args), **more}
        self.open[tool_id] = {**more, "args": copy.deepcopy(args), "asked_at": None, "yes": False, "no_at": None}
        self.now = tool_id

    def action(self, tool_id: str, args: dict) -> str | None:
        """The phrase for this call, its values still to be filled in, when its question is to be made with one."""
        names = self.phrase_for(tool_id, args)
        return phrasing.phrase(self.tools[tool_id], names) if names is not None else None

    def phrase_for(self, tool_id: str, args: dict) -> list[str] | None:
        """The arguments the question needs a phrase for. None when it takes none: the tool's own question serves, the
        agent has a rule of its own, or an argument is not one the tool lists."""
        tool, given = self.tools[tool_id], _given(args)
        own = tool["question"].strip() and all(name in given for name in TEMPLATE.findall(tool["question"]))
        return None if own or not self.action_rule or set(given) - set(tool["parameters"]) else list(given)

    def wait_for_all(self, requests: list[dict]) -> None:
        """Hold these calls ({"tool", "args", "line"}) back, in the order they are to be sent: one question about all of
        them ends this reply. What was asked about together with one of them before is no longer asked about."""
        tools = [r["tool"] for r in requests]
        for tool_id in {t for r in requests for t in self.together(r["tool"])} - set(tools):
            self.close(tool_id)
        actions = [r["action"] if r.get("action") else self.action(r["tool"], r["args"]) for r in requests]
        if not all(actions):        # one way of asking in one question
            actions = [None] * len(requests)
        requests = [{**r, "action": action} for r, action in zip(requests, actions)]
        for r in requests:
            self.wait(r["tool"], r["args"], **{k: v for k, v in r.items() if k not in ("tool", "args")}, **{"with": tools})

    def together(self, tool_id: str) -> list[str]:
        """The tools the question of this one is about, those already settled left out."""
        return [t for t in self.open.get(tool_id, {}).get("with", []) if t in self.open] or [tool_id]

    def _shown(self, args: dict, translated: bool = False) -> dict:
        given = _given(args)
        return _as_said(given) if self.english and not translated else given

    def words(self, tool_id: str, args: dict, last: bool = True) -> str:
        return wording(self.tools[tool_id], args, self.rule if last else MORE, self._shown(args))

    def text(self, tool_id: str) -> str:
        """The whole question this tool's request is asked about in."""
        tools = self.together(tool_id)
        questions = [self.open[t] for t in tools]
        if all(q.get("action") and not q.get("line") for q in questions):       # as one sentence
            return self._with_actions(", and ".join(render(q["action"], self._shown(q["args"])) for q in questions))
        return " ".join(self._part(t, last=t == tools[-1]) for t in tools)

    def _part(self, tool_id: str, last: bool) -> str:
        q = self.open[tool_id]
        line = q.get("line") or (self._with_actions(q["action"]) if q.get("action") else None)
        return render(line, self._shown(q["args"], translated=bool(q.get("line")))).strip() if line else self.words(tool_id, q["args"], last)

    def _with_actions(self, actions: str) -> str:
        return self.action_rule.replace("{action}", actions)

    def template(self, tool_id: str, args: dict, last: bool = True) -> str | None:
        """The question with {{name}} where each argument goes, to be translated without them. None when it cannot be
        written so (an argument whose name is not one a template can hold)."""
        if action := self.action(tool_id, args):
            return self._with_actions(action)
        line = line_for(self.tools[tool_id], args, self.rule if last else MORE, lambda name, value: "{{" + name + "}}")
        return line if render(line, self._shown(args)).strip() == self.words(tool_id, args, last) else None

    def asked(self) -> None:
        """The question of this reply is out."""
        for tool_id in self.together(self.now):
            self.open[tool_id]["asked_at"] = self.turns

    def about(self, tool_id: str, args: dict) -> bool:
        """Whether the tool's open question is about exactly these arguments."""
        return tool_id in self.open and plain(self.open[tool_id]["args"]) == plain(args)

    def answered(self, tool_id: str) -> bool:
        """Whether what the person said last is their answer to the question: they had just heard it."""
        at = self.open.get(tool_id, {}).get("asked_at")
        return at is not None and self.turns == at + 1

    def passed(self, tool_id: str) -> bool:
        """Whether the person heard the question and has spoken since, about it or not."""
        at = self.open.get(tool_id, {}).get("asked_at")
        return at is not None and self.turns > at

    def unsettled(self) -> str | None:
        """The tool whose question they heard last, when they have spoken since and neither a yes nor a no came of it."""
        left = [t for t, q in self.open.items() if self.passed(t) and not q["yes"] and not self.declined(t)]
        return max(left, key=lambda t: self.open[t]["asked_at"], default=None)

    def ask_again(self, tool_id: str) -> None:
        """They said something else, which was answered: the same question ends this reply too."""
        self.wait_for_all([{"tool": t, "args": self.open[t]["args"], "line": self.open[t].get("line"),
                            "action": self.open[t].get("action")}
                           for t in self.together(tool_id)])

    def only_part(self, tool_id: str) -> bool:
        """The model called this one alone, though they were asked about more: that is no yes yet. True the first time,
        when the model may simply have left the others out."""
        q = self.open[tool_id]
        first, q["yes"], q["alone"] = not q.get("alone"), False, True
        return first

    def agree(self, tool_id: str, args: dict) -> bool:
        """The model says the person agreed to this call. It counts only as an answer to its own question."""
        if self.about(tool_id, args) and self.answered(tool_id) and not self.declined(tool_id):
            self.open[tool_id]["yes"] = True
        return self.may_send(tool_id, args)

    def may_send(self, tool_id: str, args: dict) -> bool:
        return not self.tools[tool_id]["ask_first"] or (self.about(tool_id, args) and self.open[tool_id]["yes"])

    def settle(self, went: list[dict]) -> list[str]:
        """These requests ({"tool", "args", "result"}) went out in a turn that was cut off or lost, so they were agreed
        to: unless one was refused since, it is not asked about again. Returns the tools whose open question was about
        one that was not left without an answer."""
        about = []
        for r in went:
            if failed(r["result"]):
                self.answer_came(r["tool"], r["args"], r["result"])
            if self.about(r["tool"], r["args"]) and not self.declined(r["tool"]):
                self.open[r["tool"]]["yes"] = True
                about += [r["tool"]] * (not failed(r["result"]))
        return about

    def declined(self, tool_id: str) -> bool:
        return self.open.get(tool_id, {}).get("no_at") is not None

    def decline(self, tool_id: str) -> None:
        """The person said no: this request is not sent, nor asked about again by itself."""
        for t in self.together(tool_id):
            if t in self.open:
                self.open[t].update(yes=False, no_at=self.turns)

    def want_again(self, tool_id: str) -> bool:
        """The model says the person asks for what they said no to. Not in the turn of that no. Returns whether it may
        be asked about once more."""
        if not self.declined(tool_id) or self.open[tool_id]["no_at"] == self.turns:
            return False
        self.close(tool_id)
        return True

    def close(self, tool_id: str) -> None:
        """The question no longer stands: the next such call is asked about anew."""
        self.open.pop(tool_id, None)
        if self.now == tool_id:
            self.now = None

    def answer_came(self, tool_id: str, args: dict, result) -> None:
        """The request was answered. Done or refused, its yes is used up: another try is asked about again. With no
        answer it stands, so the same request can go out again."""
        if self.about(tool_id, args) and not unknown(result):
            self.close(tool_id)

    def cut_off(self) -> None:
        """The reply was stopped: its question was not asked, and a yes it had only just read counts for nothing, unless
        the request is out (``settle``). They cut in, so it may be to take that yes back."""
        self._not_asked()
        for tool_id, q in self.open.items():
            q["yes"] = q["yes"] and not self.answered(tool_id)

    def _not_asked(self) -> None:
        if self.now in self.open:
            for tool_id in self.together(self.now):
                self.open[tool_id].update(asked_at=None, yes=False)

    def heard_only(self, heard: str) -> None:
        """The person heard only this much of the last reply: a question cut short was not asked."""
        if self.now in self.open and letters(self.text(self.now)) not in letters(heard):
            self._not_asked()

    def repeats(self, sentence: str, tool_id: str | None = None) -> bool:
        """Whether a sentence of the model says what the question right after it says (or this tool's open one): a part
        of the question, or the request it names and more."""
        tool_id = tool_id or self.now
        if tool_id is None:
            return False
        asked, values = self.text(tool_id), [
            v for t in self.together(tool_id) for v in self._shown(self.open[t]["args"], bool(self.open[t].get("line"))).values()]
        requests = [s for s in SENTENCES.split(asked) if any(says(s, v) for v in values)]
        return says(asked, sentence) or any(says(sentence, s) for s in requests)

    def snapshot(self) -> dict:
        return copy.deepcopy({"open": self.open, "turns": self.turns, "now": self.now})

    def load(self, saved: dict | None) -> None:
        saved = copy.deepcopy(saved or {"open": {}, "turns": 0, "now": None})
        # A tool the agent no longer has is not asked about.
        self.open = {t: q for t, q in saved["open"].items() if t in self.tools}
        self.turns, self.now = saved["turns"], saved["now"]
