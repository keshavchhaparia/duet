"""A flow agent's whole configuration: one JSON file per agent under ``agents/``.

The shape is a conversation flow: a canvas of nodes joined by edges, with settings
for the whole flow and settings per node. Everything a customer sets lives here;
the engine (``graph.py``) hard-codes no behaviour.

    {"id", "name",
     "global_prompt",                 who the agent is, rules for every node
     "style",                         how spoken replies sound (default: short spoken replies)
     "chat_style",                    how written chat replies sound (Duet)
     "channels": ["voice"|"chat"],    where the agent runs; each conversation uses one (Duet, default ["voice"])
     "screen": bool,                  a voice call may open a page next to the call and show components there (Duet)
     "llm": {"model", "reasoning_effort"},
                                      reasoning_effort: "" leaves the model's own default; set it
                                      (e.g. "low") for reasoning models, ignored for gpt-4.x
     "voice": {"voice_id"},
     "timezone",                      IANA zone for {{current_time}} (default UTC); {{current_time_<Area/City>}} names its own
     "start_speaker": "agent" | "user",
     "implicit_confirm": bool,        a read-back the caller lets pass counts as a yes (default false)
     "read_back_tag",                 the short question added when a reply said a value but did not ask about it
     "filler_after_ms",               a node's "say while it runs" line plays only if it runs longer than this
     "silence": {"check_in_after_s", "check_ins"},
                                      a caller who says nothing: asked whether they are still there after this many
                                      seconds (default 10; 0: never), at most check_ins times (default 2), each time after
                                      a longer wait (10, 20). With still no answer (30 more) the agent says goodbye and
                                      hangs up. Calls only. While something to fill in is open on their screen it waits
     "messages_kept",                 how many of the latest messages (theirs and the agent's) the model reads each turn
                                      (default 60). Older ones are left out, but every detail stays: details are kept
                                      as state, not read from the conversation. What was only said, and is in no
                                      variable, is forgotten then
     "photos_kept",                   photos the person sent from the page that the model still sees (the latest
                                      ones); older ones become a line saying a photo was there (default 3)
     "component_inputs": {"one_at_a_time", "max_chars"},
                                      (Duet) a step's input components show one at a time, in the step's order:
                                      the next appears once the last is answered (default true); a submitted
                                      text is at most max_chars long (default 500)
     "rules": {before_system_step, system_step_hint, also_asked, before_handoff, read_back, say_back, ask_first,
                                                 ask_first_action, in_step,
               manner, after_system_step, tool_failed, tool_unknown, handoff_held, lost_turn,
               check_in, quiet_goodbye,
               beside_screen, point_at_screen, screen_grounding, app_events, components_chat, components_screen}
                                      how the agent speaks, rule by rule (defaults below)
     "safety_nets": {add_missing_read_back, add_missing_question, hold_words_before_fixed_line,
                     drop_false_handoff, drop_unchecked_detail}
                                      what code may add to or hold back from the model's words
     "start_node_id",
     "events": [{"id", "description", "sets": {variable: value}}]   app events: what the website the agent
                                      is embedded in reports (window.duet.event("id")). An event sets its
                                      values (the website may send more) and the flow moves on from them.
     "site_pages": [PAGE]             the website's pages as its embed captures them (page.py), for
                                      simulations only: a simulated user starts on the first and can open
                                      the others, and the agent sees each as it would live. A page with a
                                      dialog open is a page of its own (page.page_key)
     "variables": [{"id", "description", "type": "text"|"number"|"enum"|"boolean",
                    "options": [..] (enum), "question", "confirm": bool, "start_value",
                    "confirm_question": "... {value} ...",
                    "depends_on": [variable ids]}],   what this value was given or looked up for: when one of those
                                      changes, this value is dropped and asked for or looked up again (a time picked
                                      for Friday is not one for Monday). Default none. Never needed for what a tool or
                                      code step returned, nor for what the caller picks in a step that names it: both
                                      are out of date once what it was looked up with changes
     "knowledge_bases": [{"id", "title", "text", "quarry_kb_id"}],   quarry_kb_id: its collection in Quarry
     "knowledge_base_ids": [..],      used by every node
     "knowledge_lookup": "whole"|"search"   for a base that has both text and a quarry_kb_id: whole puts
                                      the text in the prompt, search looks each caller turn up in Quarry
                                      (kb_search.py). A base with only one of them is used that way.
     "tools": [{"id", "description", "url", "method", "headers", "parameters": {name: description},
                "response_variables": {variable: "path.in.response"}, "timeout_ms",
                "ask_first": bool,        ask the customer first (asking.py). Whatever edge, step or call by the model
                                      leads to this tool, code asks them, with what is about to be sent, and it goes
                                      out only on their yes to exactly that; then the conversation carries on along
                                      the flow. Until then it waits in the step it came from. A detail that is missing
                                      is asked for first. Asking first implies "changes"
                "question": "Shall I book {{service}} for {{day}}?",   what is asked, naming the tool's own parameters.
                                      Empty: made from what is about to be sent (rules.ask_first)
                "changes": bool,          it changes something outside without asking first: a note, a ticket (default
                                      false: a lookup). It is then sent once: the same arguments again in one
                                      conversation use the first answer, the caller cutting in does not cancel it, and
                                      it carries an Idempotency-Key header. If no answer comes it is neither done nor
                                      failed: the step's failure_edge is taken, a set line there is not said, and the
                                      agent says it cannot tell (rules.tool_unknown). Trying again is safe if the
                                      system honours the key. Refuse with an HTTP error: a polite 200 ({"status":
                                      "full"}) counts as done, and is not sent again. Nor is Monday, Friday, then
                                      Monday again (tool_runs.py). A second request with other details waits until the
                                      caller knows what became of the first
                "mock"}],                 mock (optional): the reply simulations use instead of calling the url,
                                      never used on a real call. The reply itself, or {"cases": [{"when":
                                      {arg: text}, "reply"}], "default", "delay_ms"} (as a mocks/ file)
     "nodes": [NODE],
     "tests": [{"id", "caller", "facts": {variable: value},
                "expect": {"outcome": END_NODE_ID, "values": {variable: value}, "max_turns"}}]}

    NODE (all types): {"id", "type", "name", "position": {"x", "y"},
                       "global": {"condition", "go_back_when"} | null}
      conversation: "instruction": {"type": "prompt" | "static_text", "text"},
                    "collects": [variable ids], "knowledge_base_ids": [..], "tools": [tool ids],
                    "model": null | "<model>", "edges", "else_edge", "always_edge",
                    "voice": {"instruction"} | "chat": {"instruction"}   (Duet) replaces "instruction" in that channel,
                    "components": [COMPONENT]   (Duet) shown when the call enters the node, in chat or on the screen,
                    "safety_nets": {..}   (Duet) the flow's safety nets, overridden for this step only
      function:     "tool", "args": {param: "{{variable}}" or text}, "speak_during", "edges", "else_edge",
                    "failure_edge" (where a failed call goes; unset: the edges and else_edge as usual)
      code:         "code" (Python; reads `values`, sets `result` to a dict), "response_variables":
                    {variable: path in result}, "speak_during", "timeout_ms", "edges", "else_edge", "failure_edge"
      extract:      "variables": [variable ids the call needs settled here], "edges", "else_edge"
      logic_split:  "edges", "else_edge"
      transfer:     "say", "say_type", "destination"; "voice"/"chat": {"say"} replaces "say" in that channel (Duet)
      end:          "say", "say_type"
                    say_type "line": the model says the moment in its own words with "say" as its guide,
                    and code says "say" word for word if the model said nothing; "prompt": "say" is an
                    instruction and the model always writes what is said

    COMPONENT (Duet) = {"id", "type": "buttons"|"date"|"form"|"card"|"link", "fills": [variable ids],
                 "options": [..] or "{{variable}}" (buttons; default: the variable's enum options), "title", "text" ({{variable}}
                 allowed), "url" (link), "on": "chat"|"screen"|"both", "spoken": what a voice call says instead}
                 Input components (buttons, date, form) fill their variables when submitted, with no model call.

    edge = {"id", "to", "condition": {"type": "prompt", "text"}
                               | {"type": "equation", "match": "all"|"any", "rules": [[variable, op, value]]}}
    else_edge / always_edge / failure_edge = {"to"} | null
                 A conversation step's else_edge is taken after a reply only once what it collects is settled.

``load_flow`` fills the defaults and refuses a flow with errors, so the engine never guesses.
"""

from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from . import page as page_context
from .model import LOST_LINE
from .tools import TEMPLATE, URL_RULE, valid_url

# Duet: the POC agents live in experiments/flows/agents (FF_AGENTS_DIR overrides).
AGENTS_DIR = Path(os.getenv("FF_AGENTS_DIR", Path(__file__).resolve().parents[2] / "experiments" / "flows" / "agents"))
# The agent a new call talks to when FF_AGENT is not set: the builder's "Talk to it" writes it.
ACTIVE_FILE = Path(os.getenv("FF_ACTIVE_AGENT_FILE", AGENTS_DIR.parent / "data" / "active_agent"))
DEFAULT_AGENT = "paylane_intake"
ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")

NODE_TYPES = ("conversation", "function", "code", "extract", "logic_split", "transfer", "end")
TERMINAL = ("transfer", "end")
RUNS_ON_ENTRY = ("function", "code")    # the system runs something there, with no model call
PASS_THROUGH = ("extract", "logic_split")  # the system picks the next step there at once
NO_SPEECH = RUNS_ON_ENTRY + PASS_THROUGH  # need an else edge and equation-only edges
NODE_LABELS = {"conversation": "conversation", "function": "function", "code": "code", "extract": "Extract Variable",
               "logic_split": "logic split", "transfer": "transfer", "end": "end"}
VAR_TYPES = ("text", "number", "enum", "boolean")
CHANNELS = ("voice", "chat")
COMPONENT_TYPES = ("buttons", "date", "form", "card", "link")
INPUT_COMPONENTS = ("buttons", "date", "form")   # they fill variables
SHOWN_ON = ("chat", "screen", "both")
# Equation operators. Rules see only settled values (given, and read back if required).
OPS = ("==", "!=", ">", ">=", "<", "<=", "contains", "not_contains", "exists", "not_exists")
UNARY_OPS = ("exists", "not_exists")

# The one place defaults live. A customer overrides any of them in the agent file.
DEFAULTS = {
    "flow": {
        "style": ("Your replies are spoken aloud on a phone call: one or two short sentences, "
                  "plain words, no lists or markdown, ask one thing at a time. Sound like a person, "
                  "not a form: use contractions, vary your wording, say the caller's name at most "
                  "once in the call, and don't repeat back what they just said unless you are "
                  "confirming it. End sentences with a full stop, rarely an exclamation mark: "
                  "the voice reads it as excitement."),
        "chat_style": ("You are chatting in a web chat window: short written replies, plain words, no headings. "
                       "Ask one thing at a time. When something is on the caller's screen (buttons, a picker, "
                       "a form, a card), don't repeat it or explain how to use it: they can see it. If they ask what is on it, tell them."),
        "channels": ["voice"],
        "screen": False,
        "llm": {"model": "gpt-4.1", "reasoning_effort": ""},
        "timezone": "UTC",
        "voice": {"voice_id": "63ff761f-c1e8-414b-b969-d1833d1c870c"},
        # How the agent speaks, rule by rule: what each reply does in each situation. The engine adds
        # only the notes format and its fixed ground rules (graph.ground_rules); everything here is the
        # agent's to change in the builder.
        "rules": {
            # Rule 2, the call moves to a step where the system runs something (a lookup, a booking).
            "before_system_step": (
                "say ONLY a short reaction in your own words, the way a person would, and ask nothing. "
                "The system speaks straight after you, so say nothing about what happens next: no \"I've got "
                "you down\", \"you're all set\", \"one moment\", \"let me check\" or \"let me book that\". If the "
                "caller also said something you are not asking about (a remark, a question, another detail), "
                "answer it in a few words too. Never repeat, spell out or read back the detail they just gave: "
                "the system has not checked it yet, and may reject it. Never say or hint at its result (found, available, booked, "
                "\"all set\"): it has not run yet, and may fail"),
            # Shown on a system step in "where the call goes", next to the rule it repeats.
            "system_step_hint": "you only react to what the caller just said, in a few words of your own, without "
                                 "repeating the detail they gave",
            # Rule 2, the call moves to a step that transfers it, ends it or says a set line.
            "before_handoff": ("acknowledge what the caller just said, then say in your own words what happens "
                               "now (that step's line shows what to convey), and ask nothing"),
            # Rule 1, a detail that needs a read-back was just given or changed (implicit_confirm off / on).
            "read_back": "read it back and ask if it is right (never ask for anything else while a read-back is pending)",
            # Only details marked for a read-back: told to read back anything hard to hear "(an email, a
            # number)", a model read back an email that had no read-back (2026-12-14).
            "say_back": ("say that detail back, exactly as you heard it, the way a person would (\"Thanks, Sarah "
                         "Kim.\"); you may go on to the next question in the same reply. If that detail is hard to "
                         "hear right (a spelling, a long number), read it back and ask if it is right instead. Never "
                         "say back or spell a detail marked \"no read-back\", however hard to hear"),
            # Asked by code before a tool with "ask_first" is sent, when it has no question of its own. {request} is
            # the tool's name and what it would be sent: "Book repair: service puncture, day Friday".
            "ask_first": "{request}. Shall I go ahead?",
            # The same once a phrase for it was written (phrasing.py), which is almost always. {action} is that phrase:
            # "book a table for 3 on Thursday at 8pm". Not used by an agent that has an ask_first rule of its own.
            "ask_first_action": "Shall I {action}?",
            # Rule 3, otherwise.
            "in_step": ("follow that step's instructions. Your words belong to ONE step: if they ask for what "
                        "another step collects, your notes must go to that step"),
            # Every reply.
            "manner": ("If the caller asked a question, answer it in one short sentence first, or say you don't know, then do the above. "
                       "React to what the caller said the way a person would, briefly, and vary it: don't open "
                       "every reply with thanks, and skip the reaction when the next question follows naturally. "
                       "Ask one thing at a time. Never say again a question or sentence you already said in this "
                       "call: if the caller did not answer it, put it differently or let it go."),
            # The rest of a reply after a system step ran in the middle of it.
            "after_system_step": (
                "Carry straight on from those words, as the next sentence of the same reply: never repeat, "
                "rephrase or re-acknowledge anything you just said, and never say again that you are checking, "
                "looking up or booking something. Only what a result above shows is done: a time or thing they picked is not booked, "
                "held or put down for them until a result says so. Say what this step needs now (its "
                "instructions above, using any results), then ask its question. Ask one thing at a time."),
            # A few words in front of a step's set line, when the caller also asked something ("9 am, and can I park there?").
            "also_asked": (
                "answer only that, in a sentence, from what you know and the results above; if they do not say, tell them you are "
                "not sure. Ask nothing, and say nothing of what was booked, set up or changed. Saying you will check is no answer: give it "
                "now. Only if your words so far hold the answer itself, write [] alone."),
            # Said as written when drop_false_handoff dropped the whole reply and the step has no question of
            # its own to ask instead: without it the caller heard nothing (2026-12-15).
            "handoff_held": "Sorry, I can't put you through just yet. Could you tell me once more what you need?",
            # Shown when the latest system call (a function or code step) failed.
            "tool_failed": (
                "It did not work, so there is no result: never say or suggest one (no times, no \"fully booked\", "
                "no \"you're booked\"), even where the step you are in assumes one. Tell the caller plainly that "
                "the system isn't responding right now, then offer what the step allows, such as another try, "
                "taking a message or passing them to a person."),
            # Shown when the latest system call changes something outside and got no answer (tool "changes").
            "tool_unknown": (
                "The request was sent but nothing came back, so it may or may not have gone through. Say exactly that in "
                "plain words. Never say or suggest that it is done, and never say that it failed or that nothing "
                "happened, even where the step you are in does. Then offer what the step allows, such as trying again "
                "or passing them to a person who can check."),
            # Shown in a step that follows a system step's work: a second thing asked for earlier was called done there, and
            # nothing had been sent for it (2027-01-01).
            "after_a_job": (
                "People ask for two things at once. If the caller asked for something else earlier in the call that has not "
                "been done yet, say that it comes next and write the note that leads to it. It is done only when its own "
                "step has run: until then never say or suggest that it is done, logged, booked or passed on."),
            # Said as written when no model answered (model.py): an agent in another language needs its own.
            "lost_turn": LOST_LINE,
            # Said as written on a call when the caller says nothing ("silence" below), and before it is ended for that.
            "check_in": "Are you still there?",
            "quiet_goodbye": "I can't hear you, so I'll end the call here. You're welcome to call back any time. Goodbye.",
            # Shown when the website can report what the person does (the agent has app events, or a page).
            "app_events": (
                "Lines starting with \"App event:\" are not the person talking: the website is telling you "
                "what they just did. React briefly, the way a person watching would (\"Nice, that worked.\"), "
                "then give the next step. Never ask them to confirm what an app event already reported."),
            # The rest apply only when the agent is embedded in a website and a page is sent (page.py),
            # shown with the person's screen. Above the page: how to guide someone beside their screen.
            "beside_screen": (
                "You are beside them while they use this website: below is a summary of the page they have "
                "open. You cannot click, type or fill anything in for them: tell them what to do, one small "
                "step at a time, say where the thing is (\"in the left menu\", \"top right\") and wait for "
                "them. Never ask for or repeat personal details (emails, names, card numbers): they type "
                "those into the page themselves. If what they need is on another page, take them there through "
                "the navigation first."),
            # Below the page: how to point at it.
            "point_at_screen": (
                "To show them where something is, add point REF to your notes (for example [point e5]): it "
                "puts a ring around it on their screen and scrolls to it. Whenever your words tell them to use "
                "something on this page, point at it in the same notes, also when you write go: one thing, the "
                "one they should use next. Use only what is listed above. Never say or write a ref like e5 in "
                "your words: point at the thing instead."),
            # What is on the person's screen in a chat, or beside a call (components_text). The model is
            # told what shows and what it fills; these say how to speak around it.
            "components_chat": (
                "The person sees this under your reply and can tap it or type the answer. Ask for what it "
                "collects in a few plain words (a form: everything on it, together). Do not read out its "
                "choices, and do not explain how to use it (\"tap or type below\"): they can see it. When they ask "
                "what the choices are, or ask about them again, say them in words. Ask only "
                "for what it collects: anything else this step needs comes after, one at a time. A line "
                "starting with \"Submitted:\" is what they chose there: it is settled, so take it in a few "
                "words and go on, without reading it back or asking them to confirm it."),
            "components_screen": (
                "They still hear you: ask for it out loud as usual, and mention the screen in a few words "
                "(\"it's on your screen too\"). A form is filled in whole: ask for everything on "
                "it. Ask only for what it collects: anything else this step needs comes after, one at a time. A "
                "line starting with \"Submitted:\" is what they tapped: it is settled, so take it in a few words "
                "and go on, without reading it back."),
            # Every reply: what the agent may state as fact or promise, one of the ground rules. The most
            # common failure the test suite's judges found across agents (2026-12-13): invented prices,
            # how-to steps, screen positions, and promised callbacks nothing in the call arranged.
            "grounding": (
                "Say as fact only what is written above (your instructions, this step, your knowledge), what a "
                "tool returned, or what the caller said. That covers prices, fees, times, opening days, policies, how-to steps "
                "and menu paths, where something is on a screen, and what the company or its team can or will "
                "do. If you don't have it, say you're not sure and offer what you can do here; never fill the "
                "gap with what is usually true. Never say something is done or will happen (booked, sent, "
                "logged, a callback, a case opened) unless this call does it in a step or a tool. Nobody reads this "
                "conversation afterwards: unless a step, a tool or your instructions do exactly that, you cannot make a note, "
                "take a message, or tell or pass anything on to anyone, so say plainly that you can't do that here."),
            # What the agent may state about the product.
            "screen_grounding": (
                "Say only what you know (above) or their screen shows, including the text on it. If a detail "
                "is in neither, say you are not sure rather than guess."),
        },
        # Things code does to what the model says. Each is on by default; an agent can turn one off.
        "safety_nets": {
            # The model owed a read-back and did not ask: code adds the variable's confirm question.
            "add_missing_read_back": True,
            # A reply that asks nothing while the call waits on the caller: code adds the step's question.
            "add_missing_question": True,
            # A quick system step followed by a fixed line: the model's words wait and are said only if
            # the step is slow, so the line is not pre-empted.
            "hold_words_before_fixed_line": True,
            # A sentence announcing a transfer ("Connecting you now.") in a reply that leaves the call where it
            # is: code drops it and asks the step's question, so the caller is never told of a hand-off that is
            # not happening.
            "drop_false_handoff": True,
            # A reply that repeats a detail the next step is about to check: code drops that sentence, so a value
            # the check rejects is never read back first as if accepted.
            "drop_unchecked_detail": True,
        },
        "start_speaker": "agent",
        # On: a value that needs a read-back counts as confirmed once the agent has said it back and the
        # caller carried on without correcting it. Off by default: a spelling ("Sara" / "Sarah") cannot
        # be heard, so only a spoken yes to a read-back question confirms it.
        "implicit_confirm": False,
        # Asked when a reply said a value back but did not ask about it ("Thanks, John Doe.").
        "read_back_tag": "Did I get that right?",
        # A function or code node's "say while it runs" line plays only if it is still running after this long.
        "filler_after_ms": 800,
        # Long enough to look something up or think, short enough that a dead line is not kept open for minutes: with
        # these a call nobody answers ends after about a minute.
        "silence": {"check_in_after_s": 10, "check_ins": 2},
        # Every turn sends the conversation again, so an endless one costs more each time and in the end no longer
        # fits. 30 turns each way is longer than most calls; what a call must remember is a variable.
        "messages_kept": 60,
        # Each photo the model sees costs input tokens on every later request, so only the latest stay attached.
        "photos_kept": 3,
        # A step asks one thing at a time, so its buttons, pickers and forms show one at a time too (a step
        # showing two sets of buttons at once read as one question, live 2026-12-13).
        "component_inputs": {"one_at_a_time": True, "max_chars": 500},
        "variables": [], "knowledge_bases": [], "knowledge_base_ids": [], "tools": [], "tests": [],
        "knowledge_lookup": "whole", "events": [], "site_pages": [],
    },
    "event": {"description": "", "sets": {}},
    "variable": {"type": "text", "options": None, "question": "", "confirm": False,
                 "confirm_question": "Just to confirm, is it {value}?",
                 "depends_on": [],
                 # Known before the call starts (dynamic variables, e.g. from a caller id or a CRM): settled, never asked for.
                 # A call's own start values (its request's "values") replace these.
                 "start_value": ""},
    "component": {"fills": [], "options": None, "title": "", "text": "", "url": "", "on": "both", "spoken": ""},
    "tool": {"method": "POST", "headers": {}, "parameters": {}, "response_variables": {}, "timeout_ms": 5000,
             "ask_first": False, "question": "", "changes": False},
    "node": {
        "name": "", "position": {"x": 0, "y": 0}, "global": None,
        "conversation": {"instruction": {"type": "prompt", "text": ""}, "collects": [], "knowledge_base_ids": [],
                         "tools": [], "model": None, "edges": [], "else_edge": None, "always_edge": None,
                         "voice": {"instruction": None}, "chat": {"instruction": None}, "components": [],
                         "safety_nets": {}},
        "function": {"args": {}, "speak_during": "", "edges": [], "else_edge": None, "failure_edge": None},
        "code": {"code": "", "response_variables": {}, "speak_during": "", "timeout_ms": 3000,
                 "edges": [], "else_edge": None, "failure_edge": None},
        "extract": {"variables": [], "edges": [], "else_edge": None},
        "logic_split": {"edges": [], "else_edge": None},
        "transfer": {"say_type": "line"},
        "end": {"say_type": "line"},
    },
}


class ConfigError(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def _merged(defaults: dict, given: dict | None) -> dict:
    out = copy.deepcopy(defaults)
    for k, v in (given or {}).items():
        out[k] = _merged(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def is_searched(kb: dict, lookup: str) -> bool:
    """Whether a knowledge base is looked up in Quarry each turn (else its text goes into the prompt whole).
    Decided per base, so an agent can mix pasted text with bases from the Knowledge page."""
    in_quarry = bool(str(kb.get("quarry_kb_id") or "").strip())
    return in_quarry and (lookup == "search" or not str(kb.get("text") or "").strip())


def _site_page_errors(pages) -> list[str]:
    """Site pages: each one a page the embed could have sent (page.clean takes it), one per path and dialog."""
    if not isinstance(pages, list):
        return ["site_pages must be a list of pages"]
    errors, seen = [], set()
    for i, raw in enumerate(pages):
        cleaned = page_context.clean(raw)
        if cleaned is None or not str(raw.get("path") or "").strip():
            errors.append(f"site page {i + 1}: must be a page with a path, as the embed captures it")
        elif page_context.page_key(cleaned) in seen:
            errors.append(f"site page {page_context.page_key(cleaned)}: duplicate page (same path and dialog)")
        else:
            seen.add(page_context.page_key(cleaned))
    return errors


def _depends_on_errors(variables: dict) -> list[str]:
    """What each variable depends on: a list of other variables of this flow."""
    errors = []
    for vid, v in variables.items():
        if not isinstance(v["depends_on"], list):
            errors.append(f"variable {vid}: depends_on must be a list of variable ids")
            continue
        for source in v["depends_on"]:
            if source == vid:
                errors.append(f"variable {vid}: depends_on names itself")
            elif source not in variables:
                errors.append(f"variable {vid}: depends_on names unknown variable '{source}'")
    return errors


def _asks_too_early(cfg: dict, nodes: dict) -> list[str]:
    """A tool that asks first waits for the answer in a conversation step, so the call must have been in one."""
    asks = {t.get("id") for t in cfg["tools"] if t["ask_first"]}
    seen, todo, errors = set(), [cfg.get("start_node_id")], []
    while todo:
        node = nodes.get(todo.pop())
        if node is None or node["id"] in seen or node.get("type") == "conversation":
            continue
        seen.add(node["id"])
        if node.get("tool") in asks:
            errors.append(f"node {node['id']}: it asks the customer first, so put a conversation step before it")
        todo += [e.get("to") for _, e in edges_of(node)]
    return errors


def _event_errors(events: list, variables: dict) -> list[str]:
    """App events: a unique lower_snake_case id, a description, and values for known variables."""
    errors, seen = [], set()
    for i, e in enumerate(events):
        where = f"app event {e.get('id') or i + 1}"
        if not ID_RE.match(str(e.get("id", ""))):
            errors.append(f"{where}: id must be lower_snake_case")
        elif e["id"] in seen:
            errors.append(f"{where}: duplicate id")
        seen.add(e.get("id"))
        if not str(e.get("description", "")).strip():
            errors.append(f"{where}: 'description' is required")
        if not isinstance(e.get("sets"), dict):
            errors.append(f"{where}: 'sets' must map variables to values")
            continue
        for var, value in e["sets"].items():
            v = variables.get(var)
            if v is None:
                errors.append(f"{where}: sets unknown variable '{var}'")
            elif v["type"] == "enum" and value not in (v["options"] or []):
                errors.append(f"{where}: {value!r} is not one of {var}'s options")
    return errors


def global_as_text(node: dict) -> dict:
    """The node with its global condition as a sentence. Pilot wrote it in the shape of an edge's ({"type": "prompt", "text"}) in
    2 of 6 agents: the model was shown the dict, and the builder "[object Object]" (2026-12-31)."""
    when = (node.get("global") or {}).get("condition")
    return {**node, "global": {**node["global"], "condition": str(when.get("text") or "")}} if isinstance(when, dict) else node


def with_defaults(raw: dict) -> dict:
    cfg = _merged(DEFAULTS["flow"], raw)
    cfg.pop("memory", None)   # summary settings of agents saved before 2026-12-29; nothing ever read them
    cfg["variables"] = [_merged(DEFAULTS["variable"], v) for v in cfg["variables"]]
    cfg["tools"] = [_merged(DEFAULTS["tool"], t) for t in cfg["tools"]]
    for t in cfg["tools"]:   # nobody is asked about a lookup
        t["changes"] = True if t["ask_first"] is True else t["changes"]
    cfg["events"] = [_merged(DEFAULTS["event"], e) for e in cfg["events"]]
    if isinstance(cfg["site_pages"], list):   # stored as a live page is used: checked, redacted, trimmed
        # A page with no path of its own is left as it is, for validation to name (clean would default it to /).
        cfg["site_pages"] = [(page_context.clean(p) if isinstance(p, dict) and str(p.get("path") or "").strip() else None)
                             or p for p in cfg["site_pages"]]
    nodes = []
    for n in cfg.get("nodes", []):
        base = {k: v for k, v in DEFAULTS["node"].items() if k not in NODE_TYPES}
        node = global_as_text(_merged({**base, **DEFAULTS["node"].get(n.get("type"), {})}, n))
        if "components" in node:
            node["components"] = [_merged(DEFAULTS["component"], c) for c in node["components"]]
        if node.get("failure_edge") is not None and not str(node["failure_edge"].get("to") or "").strip():
            node["failure_edge"] = None   # not connected (the builder's open "If the call fails" row)
        nodes.append(node)
    cfg["nodes"] = nodes
    return cfg


def edges_of(node: dict) -> list[tuple[str, dict]]:
    """Every way out of a node, in evaluation order: (kind, edge). A failure edge is taken only right after
    the node's call failed (CallState.after_run), ahead of the rest."""
    out = [("failure", node["failure_edge"])] if node.get("failure_edge") else []
    out += [("always", node["always_edge"])] if node.get("always_edge") else []
    out += [("edge", e) for e in node.get("edges", [])]
    if node.get("else_edge"):
        out.append(("else", node["else_edge"]))
    return out


REASONING_EFFORTS = ("", "none", "minimal", "low", "medium", "high", "xhigh")


def llm_options(flow: dict, model: str) -> dict:
    """Extra Responses API options for a model call: the agent's reasoning effort, if it set one.
    gpt-4.x has no reasoning, so the setting is left out for it (a node may override the model)."""
    effort = flow["llm"].get("reasoning_effort") or ""
    return {"reasoning": {"effort": effort}} if effort and not model.startswith("gpt-4") else {}


def _channel_errors(cfg: dict) -> list[str]:
    """Duet: the agent's channels and every node's components."""
    errors = []
    channels = cfg["channels"]
    if not channels or any(c not in CHANNELS for c in channels):
        errors.append(f"channels must be a non-empty list of {', '.join(CHANNELS)}")
    if cfg["screen"] and "voice" not in channels:
        errors.append("screen needs the voice channel: it is a page opened next to a call")
    var_defs = {v["id"]: v for v in cfg["variables"]}
    for n in cfg["nodes"]:
        for c in n.get("components", []):
            where = f"node {n['id']} component {c.get('id', '?')}"
            if c.get("type") not in COMPONENT_TYPES:
                errors.append(f"{where}: type must be one of {', '.join(COMPONENT_TYPES)}")
                continue
            if c["on"] not in SHOWN_ON:
                errors.append(f"{where}: on must be one of {', '.join(SHOWN_ON)}")
            missing = [v for v in c["fills"] if v not in var_defs]
            if missing:
                errors.append(f"{where}: fills unknown variables {', '.join(missing)}")
            if c["type"] in INPUT_COMPONENTS and not c["fills"]:
                errors.append(f"{where}: a {c['type']} must fill at least one variable")
            if c["options"] is not None and not isinstance(c["options"], (list, str)):
                errors.append(f"{where}: options must be a list, or a {{{{variable}}}} text of comma-separated choices")
            if c["type"] == "buttons" and not (c["options"] or (c["fills"] and var_defs.get(c["fills"][0], {}).get("options"))):
                errors.append(f"{where}: buttons need options, or must fill a variable that has options")
            if c["type"] == "link" and not c["url"]:
                errors.append(f"{where}: a link needs a url")
            if c["type"] in ("buttons", "date") and len(c["fills"]) > 1:
                errors.append(f"{where}: a {c['type']} fills one variable")
            if isinstance(c["options"], list) and (not c["options"] or not all(isinstance(o, str) and o.strip() for o in c["options"])):
                errors.append(f"{where}: options must be a non-empty list of choices")
            if c["type"] == "date" and any(var_defs.get(v, {}).get("type") not in (None, "text") for v in c["fills"]):
                errors.append(f"{where}: a date fills a text variable (it is sent as YYYY-MM-DD)")
        # Two inputs asking for the same thing in one step: one would stay open after the other answered it.
        filled = [v for c in n.get("components", []) if c.get("type") in INPUT_COMPONENTS for v in c.get("fills", [])]
        twice = sorted({v for v in filled if filled.count(v) > 1})
        if twice:
            errors.append(f"node {n['id']}: more than one component fills {', '.join(twice)}")
    inputs = cfg["component_inputs"]
    if not isinstance(inputs, dict) or not isinstance(inputs.get("one_at_a_time"), bool):
        errors.append("component_inputs.one_at_a_time must be true or false")
    elif not isinstance(inputs.get("max_chars"), int) or isinstance(inputs["max_chars"], bool) or inputs["max_chars"] < 1:
        errors.append("component_inputs.max_chars must be a whole number, 1 or more")
    return errors


def _silence_errors(silence) -> list[str]:
    if not isinstance(silence, dict):
        return ["silence must be an object"]
    after, times = silence.get("check_in_after_s"), silence.get("check_ins")
    errors = []
    if isinstance(after, bool) or not isinstance(after, (int, float)) or after < 0:
        errors.append("silence.check_in_after_s must be a number of seconds, 0 or more")
    if isinstance(times, bool) or not isinstance(times, int) or times < 0:
        errors.append("silence.check_ins must be a whole number, 0 or more")
    return errors


def _nets_errors(nets, where: str) -> list[str]:
    """Safety nets, for the whole flow or one step: names the engine knows, each true or false."""
    if not isinstance(nets, dict):
        return [f"{where} must be an object"]
    known = DEFAULTS["flow"]["safety_nets"]
    return [f"{where}.{key} must be one of {sorted(known)}, true or false"
            for key, on in nets.items() if key not in known or not isinstance(on, bool)]


def validate(cfg: dict) -> list[str]:
    """Everything that would make the engine misbehave, as plain sentences naming where."""
    errors: list[str] = []
    for key in ("id", "name", "global_prompt"):
        if not str(cfg.get(key, "")).strip():
            errors.append(f"'{key}' is required")
    errors += _channel_errors(cfg)
    if cfg["start_speaker"] not in ("agent", "user"):
        errors.append("start_speaker must be 'agent' or 'user'")
    for key, text in cfg["rules"].items():
        if key not in DEFAULTS["flow"]["rules"]:
            errors.append(f"rules.{key} is not a rule the engine knows")
        elif not str(text).strip():
            errors.append(f"rules.{key} is empty")
    errors += _nets_errors(cfg["safety_nets"], "safety_nets")
    errors += _silence_errors(cfg["silence"])
    if not isinstance(cfg["filler_after_ms"], int) or cfg["filler_after_ms"] < 0:
        errors.append("filler_after_ms must be a whole number of milliseconds, 0 or more")
    if not isinstance(cfg["photos_kept"], int) or isinstance(cfg["photos_kept"], bool) or cfg["photos_kept"] < 0:
        errors.append("photos_kept must be a whole number, 0 or more")
    if type(cfg["messages_kept"]) is not int or cfg["messages_kept"] < 2:
        errors.append("messages_kept must be a whole number, 2 or more")
    if not str(cfg["read_back_tag"]).strip():
        errors.append("read_back_tag is required")
    if not isinstance(cfg["implicit_confirm"], bool):
        errors.append("implicit_confirm must be true or false")
    try:
        ZoneInfo(str(cfg.get("timezone") or ""))
    except (ZoneInfoNotFoundError, ValueError):
        errors.append(f"timezone '{cfg.get('timezone')}' is not a known time zone (e.g. Europe/London)")
    if cfg["llm"].get("reasoning_effort", "") not in REASONING_EFFORTS:
        errors.append(f"llm.reasoning_effort must be one of: {', '.join(e or '(model default)' for e in REASONING_EFFORTS)}")

    variables: dict[str, dict] = {}
    for i, v in enumerate(cfg["variables"]):
        where = f"variable {v.get('id') or i + 1}"
        if not ID_RE.match(v.get("id", "")):
            errors.append(f"{where}: id must be lower_snake_case")
        elif v["id"] in variables:
            errors.append(f"{where}: duplicate id")
        if not str(v.get("description", "")).strip():
            errors.append(f"{where}: 'description' is required")
        if v["type"] not in VAR_TYPES:
            errors.append(f"{where}: type must be one of {VAR_TYPES}")
        if v["type"] == "enum" and not (isinstance(v["options"], list) and v["options"]):
            errors.append(f"{where}: an enum needs a non-empty 'options' list")
        elif v["type"] == "enum" and v["start_value"] and v["start_value"] not in v["options"]:
            errors.append(f"{where}: start_value {v['start_value']!r} is not one of its options")
        if not isinstance(v["confirm"], (bool, type(None))):   # "never" is a word, so it would mean yes
            errors.append(f"{where}: confirm must be true or false")
        if v["confirm"] and "{value}" not in v["confirm_question"]:
            errors.append(f"{where}: confirm_question must contain {{value}}")
        variables[v.get("id", "")] = v
    errors += _depends_on_errors(variables)

    errors += _event_errors(cfg["events"], variables)
    errors += _site_page_errors(cfg["site_pages"])

    kbs = {k.get("id") for k in cfg["knowledge_bases"]}
    # A knowledge base is pasted text, a Quarry collection (quarry_kb_id, from the Knowledge page), or both.
    for k in cfg["knowledge_bases"]:
        has_text, in_quarry = bool(str(k.get("text", "")).strip()), bool(str(k.get("quarry_kb_id") or "").strip())
        if not ID_RE.match(k.get("id", "")) or not (has_text or in_quarry):
            errors.append(f"knowledge base {k.get('id') or '(no id)'}: needs a lower_snake_case id and text or a quarry_kb_id")
    if cfg["knowledge_lookup"] not in ("whole", "search"):
        errors.append("knowledge_lookup must be whole or search")
    tools = {t.get("id") for t in cfg["tools"]}
    for t in cfg["tools"]:
        where = f"tool {t.get('id') or '(no id)'}"
        if not ID_RE.match(t.get("id", "")):
            errors.append(f"{where}: id must be lower_snake_case")
        if not valid_url(t.get("url")):
            errors.append(f"{where}: {URL_RULE}")
        if not str(t.get("description", "")).strip():
            errors.append(f"{where}: 'description' is required (the model reads it)")
        for key in ("ask_first", "changes"):
            if not isinstance(t[key], bool):
                errors.append(f"{where}: {key} must be true or false")
        sent = {*t["parameters"], *(p for n in cfg["nodes"] if n.get("tool") == t.get("id") for p in n.get("args") or {})}
        for name in dict.fromkeys(TEMPLATE.findall(str(t["question"]))):
            if name not in sent:
                errors.append(f"{where}: its question mentions {{{{{name}}}}}, which is not something the tool is sent")
        for var in t["response_variables"]:
            if var not in variables:
                errors.append(f"{where}: response_variables names unknown variable '{var}'")
        mock = t.get("mock")
        if mock is not None and not isinstance(mock, (dict, list)):
            errors.append(f"{where}: mock must be a JSON object or list (the reply simulations use)")
        elif isinstance(mock, dict) and "default" in mock and not isinstance(mock.get("cases", []), list):
            errors.append(f"{where}: mock cases must be a list of {{when, reply}}")
    for kb in cfg["knowledge_base_ids"]:
        if kb not in kbs:
            errors.append(f"knowledge_base_ids names unknown knowledge base '{kb}'")

    nodes = {n.get("id"): n for n in cfg["nodes"]}
    if len(nodes) != len(cfg["nodes"]):
        errors.append("two nodes share an id")
    if cfg.get("start_node_id") not in nodes:
        errors.append("start_node_id must name a node")
    for n in cfg["nodes"]:
        errors += _node_errors(n, nodes, variables, kbs, tools)

    # Every node must be reachable from the start or be global, or it is dead weight.
    reach, todo = set(), [cfg.get("start_node_id")] + [n["id"] for n in cfg["nodes"] if n.get("global")]
    while todo:
        nid = todo.pop()
        if nid in reach or nid not in nodes:
            continue
        reach.add(nid)
        todo += [e["to"] for _, e in edges_of(nodes[nid])]
    for nid in nodes:
        if nid not in reach:
            errors.append(f"node {nid}: nothing leads to it (connect it, or make it global)")
    errors += _asks_too_early(cfg, nodes)

    ends = {n["id"] for n in cfg["nodes"] if n.get("type") in TERMINAL}
    for t in cfg["tests"]:
        tid = t.get("id", "(no id)")
        if t.get("expect", {}).get("outcome") not in ends:
            errors.append(f"test {tid}: expect.outcome must be a transfer or end node")
        for k in list(t.get("facts", {})) + list(t.get("expect", {}).get("values", {})):
            if k not in variables:
                errors.append(f"test {tid}: unknown variable '{k}'")
    return errors


def _node_errors(n: dict, nodes: dict, variables: dict, kbs: set, tools: set) -> list[str]:
    errors: list[str] = []
    where = f"node {n.get('id') or '(no id)'}"
    kind = n.get("type")
    if not ID_RE.match(n.get("id", "")):
        errors.append(f"{where}: id must be lower_snake_case")
    if kind not in NODE_TYPES:
        return errors + [f"{where}: type must be one of {NODE_TYPES}"]
    if n.get("global") and not str(n["global"].get("condition", "")).strip():
        errors.append(f"{where}: a global node needs global.condition (when to jump here)")
    if kind in TERMINAL:
        if not str(n.get("say", "")).strip():
            errors.append(f"{where}: 'say' (the line spoken before the call ends or moves) is required")
        if n.get("say_type", "line") not in ("line", "prompt"):
            errors.append(f"{where}: say_type must be 'line' or 'prompt'")
        if kind == "transfer" and not str(n.get("destination", "")).strip():
            errors.append(f"{where}: a transfer needs 'destination'")
        if any(n.get(k) for k in ("edges", "else_edge", "always_edge", "failure_edge")):
            errors.append(f"{where}: a {kind} node ends the flow and cannot have edges")
        return errors
    if kind == "conversation":
        ins = n["instruction"]
        if ins.get("type") not in ("prompt", "static_text") or not str(ins.get("text", "")).strip():
            errors.append(f"{where}: instruction needs type 'prompt' or 'static_text' and text")
        for v in n["collects"]:
            if v not in variables:
                errors.append(f"{where}: collects unknown variable '{v}'")
        for kb in n["knowledge_base_ids"]:
            if kb not in kbs:
                errors.append(f"{where}: unknown knowledge base '{kb}'")
        for t in n["tools"]:
            if t not in tools:
                errors.append(f"{where}: unknown tool '{t}'")
        errors += _nets_errors(n["safety_nets"], f"{where}: safety_nets")
        if n.get("global", {}) and n["global"].get("go_back_when") is not None and not n["global"]["go_back_when"].strip():
            errors.append(f"{where}: global.go_back_when, when set, needs text")
    if kind == "function":
        if n.get("tool") not in tools:
            errors.append(f"{where}: 'tool' must name a tool")
    if kind == "code" and not str(n.get("code", "")).strip():
        errors.append(f"{where}: a code node needs code")
    for v in list(n.get("response_variables", {}) if kind == "code" else []) + list(n.get("variables", [])):
        if v not in variables:
            errors.append(f"{where}: unknown variable '{v}'")
    if n.get("failure_edge") and kind not in RUNS_ON_ENTRY:
        errors.append(f"{where}: only a function or code node can have a failure_edge")
    if kind in NO_SPEECH:
        if not n.get("else_edge"):
            errors.append(f"{where}: a {NODE_LABELS[kind]} node needs an else_edge, so the call can never get stuck")
        for e in n.get("edges", []):
            if e.get("condition", {}).get("type") != "equation":
                errors.append(f"{where}: edge {e.get('id')}: a {NODE_LABELS[kind]} node can only use equation conditions")
    for kind_, e in edges_of(n):
        ewhere = f"{where}: edge {e.get('id', kind_)}"
        if e.get("to") not in nodes:
            errors.append(f"{ewhere}: 'to' must name a node")
        if kind_ != "edge":
            continue
        cond = e.get("condition") or {}
        if cond.get("type") == "prompt":
            if not str(cond.get("text", "")).strip():
                errors.append(f"{ewhere}: a prompt condition needs text")
        elif cond.get("type") == "equation":
            if cond.get("match", "all") not in ("all", "any") or not cond.get("rules"):
                errors.append(f"{ewhere}: an equation needs match 'all'|'any' and at least one rule")
            for rule in cond.get("rules", []):
                if not isinstance(rule, list) or len(rule) not in (2, 3):
                    errors.append(f"{ewhere}: each rule is [variable, operator, value]")
                    continue
                var, op = rule[0], rule[1]
                if var not in variables:
                    errors.append(f"{ewhere}: unknown variable '{var}'")
                if op not in OPS:
                    errors.append(f"{ewhere}: operator must be one of {OPS}")
                elif op not in UNARY_OPS and len(rule) != 3:
                    errors.append(f"{ewhere}: operator '{op}' needs a value")
                elif (var in variables and variables[var]["type"] == "enum" and op in ("==", "!=")
                      and rule[2] not in variables[var]["options"]):
                    errors.append(f"{ewhere}: '{rule[2]}' is not one of {var}'s options")
        else:
            errors.append(f"{ewhere}: condition type must be 'prompt' or 'equation'")
    return errors


def load_flow(source: str | Path | dict) -> dict:
    """A validated flow with every default filled in. Raises ConfigError."""
    raw = source if isinstance(source, dict) else json.loads(Path(source).read_text())
    cfg = with_defaults(raw)
    errors = validate(cfg)
    if errors:
        raise ConfigError(errors)
    return cfg


def resolve(source: str | None = None) -> Path:
    """A flow's file from a path or an id. No source: FF_AGENT, else the active agent."""
    source = source or os.getenv("FF_AGENT") or (ACTIVE_FILE.read_text().strip() if ACTIVE_FILE.exists() else DEFAULT_AGENT)
    return Path(source) if source.endswith(".json") else agent_path(source)


def agent_path(agent_id: str) -> Path:
    if not ID_RE.match(agent_id.replace("-", "_")):
        raise ValueError(f"bad agent id {agent_id!r}")
    return AGENTS_DIR / f"{agent_id}.json"
