"""The simulated user: one class for every mode, with each mode's wording in one place (``CHANNEL``).

    voice   a phone call: the user can only speak.
    chat    a web chat: the user types, and may tap buttons or fill forms shown in the chat.
    screen  a phone call with the agent's page open on the user's phone. The user starts as a plain caller
            and does not know about the page until the agent mentions it (``HarnessConfig.screen_mention``);
            from then on it sees the page and may use it.

The prompt gives the channel first and the test's script after it, with a note on reading the script in
that channel. The quick POC gave the script first and the channel as an afterthought, and a chat user whose
script waited for a voice read-back filled the whole form instead, skipping the correction its script asked
for. Each reply also says what the script asks for at this moment (``script_now``) before choosing an
action, so the choice is made against the script.

An agent embedded in a website may declare app events ("project_created"): the website reports what the person
did there. The simulated user can then ``do`` one of them, which the loop sends as that app event, so a case
whose script has the person create a project reaches the step that waits for it.

An agent may also carry its website's pages (``site_pages``, captured by the embed). The user then reads the
page it has open under the conversation, the same text the agent gets, and can ``open`` another one. Without
pages the user is told the website simply works, and the agent sees no page: it had nothing to read where a
button sits, and its guesses ("the Billing tab at the top") failed as unsupported (2026-12-13). Shown the page,
users first tried to click its buttons with "use", meant for the agent's own components, and were refused
until they gave up (59 of 127 conversations), hence the line that website clicks take no action.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Protocol

from ..agents import is_prompt
from ..page import describe, page_key
from ..store import first_sentence
from .llm import JsonModel
from .persona import persona_text

MODES = ("voice", "chat", "screen")

CHANNEL = {
    "voice": "You are on a phone call with {name}. You can only speak; there is no screen.",
    "chat": ("You are in a web chat with {name}. You type short messages. Buttons, pickers or forms may appear "
             "in the chat. What you type or pick arrives exactly as you gave it, so the agent often does not "
             "read it back."),
    "screen": "You are on a phone call with {name}. You can only speak.",
}

# Added to a screen-mode user's prompt once the agent has mentioned the page.
SCREEN_KNOWN = ("The agent has pointed you to a page, and it is open on your phone. Buttons, pickers or forms may "
                "show there. You are still on the call and mostly talk; you may also tap or fill what the page "
                "shows. What you tap arrives exactly, so the agent may not read it back.")

SCRIPT_FIT = ("Your script may have been written with another channel in mind. Do what it asks, at the moment it "
              "describes. If it waits for something that does not happen here (such as a read-back of a detail "
              "you typed or tapped), take the agent moving on as that moment passing.")

# Only for a user who can see components.
USE_RULE = ("Use a button, picker or form only to give what your script has you give at this moment: never to "
            "give a detail early, and never in place of something your script has you say first (a correction, "
            "a question, a change of mind). When your script has you say something now, say it in words. When you do use "
            "a form, fill in every field on it: it is sent whole.")

# Only for an agent in a website (app events or pages): the website, with no pages to show (False) or with them.
SITE_RULE = {
    False: ("You are also using the website this agent is part of. You do not get a picture of it, and it works: "
            "whatever the agent says is on it (a menu, a button, a dialog, a form) is there, and you can type, "
            "pick and click in it as your script has you, so never say you cannot see it."),
    True: ("You are also using the website this agent is part of. The page you have open is shown after the "
           "conversation, as text: what it says, what you can use on it and where (header, nav, main). What a "
           "button on it opens (a dialog, a form) is there once you click it, and you can type, pick and click "
           "in it as your script has you. A dialog that a button opens is listed below as its own page, named "
           "by the page and the dialog: when you click that button, open it. Clicking and typing on the website "
           "take no other action of their own: the "
           "\"use\" action is only for the agent's own buttons and forms, never the website's. Filling in a "
           "form of the website's is typing there, with no action; submitting it is the \"do\" for what it "
           "gets done, if it is one of the things you can do. Go to another "
           "page with the \"open\" action, when the agent guides you there or your script says so; say in words "
           "what you did or see. If the agent tells you about something your page does not have, say so. "
           "Its pages:\n{pages}"),
}
# Only for an agent that declares app events: what the user can do in the website, and when.
DO_RULE = ("When something you do in the website gets one of these things done, do it with the \"do\" action "
           "(the website tells the agent) rather than only saying you did; do it when the agent has guided you "
           "to it or your script says so, not before:\n{events}")
# Said to a website user whose "use" had nothing of the agent's to use: almost always the website's own form.
WEBSITE_USE = ("\"use\" is only for the agent's own buttons and forms. The website's forms you fill in by typing, "
               "which takes no action: when you submit one and it gets something done, use \"do\" for it. "
               "Otherwise answer in words.")
# What the user's screen shows is the agent's own buttons and forms; with a website, they are not the website.
SCREEN_LABEL = {False: "On your screen now:", True: "The agent's own buttons and forms (not the website):"}
PAGE_LABEL = "The website page you have open:"

RULES = ("One short turn at a time, in your own words. Give only what you are asked for unless your script says "
         "otherwise. If the agent reads back something right, confirm it; if it is wrong, correct it. If the agent "
         "says goodbye or that it is transferring you, end. If the conversation seems over but the agent has not "
         "said goodbye, say a short goodbye yourself.")

ACTIONS = {
    "say": '{"script_now": "<what your script has you do now, a few words>", "action": "say", "text": "<your words>"}',
    "use": '{"script_now": "...", "action": "use", "values": {"<field id>": "<value>"}}   tap or fill what is shown',
    "do": '{"script_now": "...", "action": "do", "event": "<one of the things you can do>"}   do it in the website',
    "open": '{"script_now": "...", "action": "open", "path": "<one of the website\'s pages>"}   go to that page',
    "end": '{"script_now": "...", "action": "end"}   the agent has ended the conversation or is transferring you',
}

# Said to a user that ended while the agent had not: a silent hang-up leaves the call with no outcome, which
# fails the test though the agent did nothing wrong.
SAY_GOODBYE = "The agent has not ended the conversation. Reply with what you say next; if you are done, say goodbye in words."


@dataclass
class Action:
    kind: str                      # say | use | do | open | end
    text: str = ""
    values: dict = field(default_factory=dict)
    script_now: str = ""
    event: str = ""                # do: the app event id
    path: str = ""                 # open: the page's path

    @classmethod
    def parse(cls, reply: dict) -> Action:
        kind = reply.get("action")
        text = str(reply.get("text") or "").strip()
        values = reply.get("values") if isinstance(reply.get("values"), dict) else {}
        event = str(reply.get("event") or "").strip()
        path = str(reply.get("path") or "").strip()
        if kind not in ("say", "use", "do", "open", "end") or (kind == "do" and not event) or (kind == "open" and not path):
            kind = "say" if text else "end"
        return cls(kind, text, values, str(reply.get("script_now") or ""), event, path)


@dataclass
class UserView:
    """What the user has to go on: the conversation so far, the components it can see (None when it has
    no screen, or does not know about one yet), the website page it has open (None without site pages) and an
    optional nudge from the harness."""
    transcript: list[dict]
    screen: list[dict] | None = None
    nudge: str = ""
    page: dict | None = None


class User(Protocol):
    async def act(self, view: UserView) -> Action: ...


def screen_text(items: list[dict]) -> str:
    """Components as the user reads them: what each one is and which field ids it fills."""
    if not items:
        return "(nothing to tap or fill right now)"
    out = []
    for c in items:
        if c["type"] == "buttons":
            out.append(f"buttons '{c['title']}' for field {c['fields'][0]['id']}: {' | '.join(c['options'] or [])}")
        elif c["type"] in ("date", "form"):
            fields = ", ".join(f"{f['id']} ({f['label']}{'; one of ' + '/'.join(f['options']) if f['options'] else ''})"
                               for f in c["fields"])
            out.append(f"{c['type']} '{c['title']}' with fields: {fields}")
        else:
            out.append(f"{c['type']}: {c['title'] or c['text'] or c['url']}")
    return "\n".join(f"- {x}" for x in out)


def brief(agent: dict) -> str:
    """What the pretend person may know of the agent. A prompt agent's prompt is its whole script, so only the line
    that says what it is: a customer who has read the script asks for each thing by its name."""
    return first_sentence(agent["prompt"]) if is_prompt(agent) else agent["global_prompt"]


class SimulatedUser:
    """An LLM playing one test's user in one mode."""

    def __init__(self, agent: dict, test: dict, mode: str, *, llm: JsonModel, model: str, effort: str):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        self.agent, self.test, self.mode = agent, test, mode
        self.llm, self.model, self.effort = llm, model, effort
        self.persona = " ".join(x for x in (persona_text(test.get("persona")), test.get("personality", "")) if x)
        self.events = agent.get("events") or []
        self.pages = agent.get("site_pages") or []

    def system(self, sees_screen: bool) -> str:
        channel = CHANNEL[self.mode].format(name=self.agent["name"])
        if self.mode == "screen" and sees_screen:
            channel += " " + SCREEN_KNOWN
        fit = SCRIPT_FIT + (" " + USE_RULE if sees_screen else "")
        actions = ([ACTIONS["say"]] + ([ACTIONS["use"]] if sees_screen else []) + ([ACTIONS["do"]] if self.events else [])
                   + ([ACTIONS["open"]] if self.pages else []) + [ACTIONS["end"]])
        site = [SITE_RULE[bool(self.pages)].format(
            pages="\n".join(f"- {page_key(p)}: {p.get('title') or ''}" for p in self.pages))] if self.in_site else []
        if self.events:
            site.append(DO_RULE.format(events="\n".join(f"- {e['id']}: {e['description']}" for e in self.events)))
        can_do = " ".join(site)
        return "\n".join([
            channel,
            "",
            f"Who you are: a customer of {self.agent['name']}. {self.persona}",
            f"The agent's brief, for context only: {brief(self.agent)}",
            f"Your details (give them when asked, in your own words): {json.dumps(self.test.get('facts', {}))}",
            f"Your script: {self.test['caller']}",
            fit,
            *([can_do] if can_do else []),
            RULES,
            "Reply with JSON only, one of:",
            *actions,
        ])

    @property
    def in_site(self) -> bool:
        return bool(self.events or self.pages)

    async def act(self, view: UserView) -> Action:
        sees_screen = view.screen is not None
        msgs = [{"role": "system", "content": self.system(sees_screen)}]
        # The user model plays the assistant: the agent's words are its "user" turns.
        msgs += [{"role": "user" if m["role"] == "agent" else "assistant", "content": m["text"]} for m in view.transcript]
        if sees_screen:
            msgs.append({"role": "system", "content": f"{SCREEN_LABEL[self.in_site]}\n{screen_text(view.screen)}"})
        if view.page:
            msgs.append({"role": "system", "content": f"{PAGE_LABEL}\n{describe(view.page)}"})
        if view.nudge:
            msgs.append({"role": "system", "content": view.nudge})
        return Action.parse(await self.llm(self.model, msgs, self.effort))


class ScriptedUser:
    """A user that plays fixed actions in order, then ends. For tests and replays; records what it saw."""

    def __init__(self, actions: list[Action | dict]):
        self.actions = [a if isinstance(a, Action) else Action.parse(a) for a in actions]
        self.seen: list[UserView] = []

    async def act(self, view: UserView) -> Action:
        self.seen.append(view)
        return self.actions.pop(0) if self.actions else Action("end")
