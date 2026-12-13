"""What the person sees on the website a flow agent is embedded in, and pointing at it.

The embed script (web/embed/duet-embed.js) reads the page's accessibility tree, strips personal data and
trims it to a token budget in the browser, then sends it with each turn (and on route changes, since a
single-page app changes pages without a reload). This module is the server's side of that:

    clean(raw)            the page context checked again: shape, sizes, the same redaction, the budget.
                          The browser is not trusted to have done it.
    page_key(page)        a page's name in a simulation: its path, and its open dialog if any
    describe(page)        the page as text: what it says, what can be used on it and where
    render(page)          that with the agent's screen rules: a section of the turn's prompt
    point_action(page, r) the action for "point REF" in a reply's notes: a ring around that element and a
                          scroll to it, or None when REF is not on the page the person has open

    PAGE = {"path": "/projects", "title", "headings": [..], "dialog": "Create project" | "",
            "errors": [..], "text": [..], "elements": [ELEMENT], "omitted": int, "visual": bool}

``text`` is short visible text of the main region or an open dialog ("No invoices yet."), so the agent
does not guess what a page says. Names in running text cannot be caught by a pattern: the embed skips the
header and anything marked data-duet-private, and a site marks the rest.
    ELEMENT = {"ref": "e12", "role": "button", "name": "New project", "where": "main",
               "state": ["disabled", ...]}

Version 1 only points. Clicking, typing or filling in the person's details is deliberately not an
action: the agent tells them what to do.

The redaction patterns and the trimming order are mirrored in web/embed/page-context.js; keep the two in
step (tests/test_flows_page.py runs both on the same cases).
"""

from __future__ import annotations

import json
import re

from .common import env

# The page section's size in the prompt, estimated as characters / CHARS_PER_TOKEN. The embed reads the
# same budget from /api/embed/config, so the browser trims to it before sending.
TOKEN_BUDGET = int(env("DUET_PAGE_CONTEXT_TOKENS", "1200"))
CHARS_PER_TOKEN = 4

MAX_TEXT = 80          # one name, heading or error, in characters
MAX_HEADINGS = 8
MAX_ERRORS = 5
MAX_TEXTS = 8          # short pieces of visible text
MAX_ELEMENTS = 200     # before trimming to the budget; a page with more is cut here first

ROLES = ("link", "button", "textbox", "searchbox", "checkbox", "radio", "switch", "combobox", "listbox",
         "option", "tab", "menuitem", "slider", "spinbutton")
WHERE = ("dialog", "nav", "main", "header", "aside", "page")
STATES = ("current", "selected", "disabled", "required", "invalid", "filled", "empty", "checked",
          "expanded", "collapsed")
# Trimming drops elements from the end of the least useful region first: an open dialog is what the person
# is doing now, and the navigation is how the agent finds its way to anything not on this page.
KEEP_ORDER = ("dialog", "nav", "main", "header", "aside", "page")
REF = re.compile(r"^e\d{1,6}$")

# Personal data that can appear in visible text. Field values are never captured at all.
EMAIL = re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.IGNORECASE)
NUMBER = re.compile(r"\+?\d[\d\s().-]{5,}\d")  # phone, card, account and other long numbers


def redact(text) -> str:
    """Emails and long numbers out of a piece of visible text, cut to MAX_TEXT."""
    out = NUMBER.sub("[number]", EMAIL.sub("[email]", str(text or "")))
    return " ".join(out.split())[:MAX_TEXT]


def estimate_tokens(page: dict) -> int:
    return len(json.dumps(page, separators=(",", ":"))) // CHARS_PER_TOKEN


def trim(page: dict, budget: int = TOKEN_BUDGET) -> dict:
    """Drop elements until the page fits the budget: the last ones of the least useful region first."""
    page = {**page, "elements": list(page["elements"])}
    rank = {w: i for i, w in enumerate(KEEP_ORDER)}
    while page["elements"] and estimate_tokens(page) > budget:
        worst = max(range(len(page["elements"])),
                    key=lambda i: (rank[page["elements"][i]["where"]], i))
        page["elements"].pop(worst)
        page["omitted"] += 1
    return page


def _texts(raw, limit: int) -> list[str]:
    if not isinstance(raw, list):
        return []
    return [t for t in (redact(x) for x in raw[:limit] if isinstance(x, str)) if t]


def _element(raw) -> dict | None:
    if not isinstance(raw, dict) or not REF.match(str(raw.get("ref", ""))) or raw.get("role") not in ROLES:
        return None
    states = raw.get("state") if isinstance(raw.get("state"), list) else []
    return {"ref": raw["ref"], "role": raw["role"], "name": redact(raw.get("name")),
            "where": raw.get("where") if raw.get("where") in WHERE else "page",
            "state": [s for s in STATES if s in states]}


def clean(raw, budget: int = TOKEN_BUDGET) -> dict | None:
    """A page context from the browser, made safe to put in a prompt; None when it is not one."""
    if not isinstance(raw, dict):
        return None
    elements = [e for e in (_element(x) for x in (raw.get("elements") or [])[:MAX_ELEMENTS]) if e]
    path = str(raw.get("path") or "/").split("?")[0].split("#")[0]  # a query string can carry anything
    omitted = raw.get("omitted") if isinstance(raw.get("omitted"), int) and raw["omitted"] >= 0 else 0
    page = {"path": redact(path) or "/", "title": redact(raw.get("title")),
            "headings": _texts(raw.get("headings"), MAX_HEADINGS), "dialog": redact(raw.get("dialog")),
            "errors": _texts(raw.get("errors"), MAX_ERRORS), "text": _texts(raw.get("text"), MAX_TEXTS),
            "elements": elements,
            "omitted": omitted + max(0, len(raw.get("elements") or []) - len(elements)),
            "visual": raw.get("visual") is True}
    return trim(page, budget)


def _element_line(e: dict) -> str:
    detail = ", ".join([e["where"], *e["state"]])
    return f'- {e["ref"]} {e["role"]} "{e["name"]}" ({detail})'


# The agent's rules shown with the page, in order: before the page, then after it. rules.app_events has
# its own section (graph.app_events_text), since a website may report events without sending a page.
RULES_BEFORE = ("beside_screen",)
RULES_AFTER = ("point_at_screen", "screen_grounding")


def page_key(page: dict) -> str:
    """How a simulation names a page: its path, and the dialog open on it if any ("/projects (New project)").
    A dialog is a state of a page, not a page of its own, yet it is where a form is filled."""
    return f'{page["path"]} ({page["dialog"]})' if page.get("dialog") else page["path"]


def describe(page: dict) -> str:
    """The page as text: what it says and what can be used on it, and where. The agent reads this in its
    prompt (``render``); a simulated website user reads the same, so both see one page."""
    lines = [f'Page: {page["title"] or "(untitled)"} ({page["path"]})']
    if page["headings"]:
        lines.append("Headings: " + " | ".join(page["headings"]))
    if page["dialog"]:
        lines.append(f'Open dialog: {page["dialog"]}')
    if page["errors"]:
        lines.append("Errors shown: " + " | ".join(page["errors"]))
    if page["text"]:
        lines.append("Text shown: " + " | ".join(page["text"]))
    if page["elements"]:
        lines.append("What they can use (ref, what it is, where):")
        lines += [_element_line(e) for e in page["elements"]]
    if page["omitted"]:
        lines.append(f'({page["omitted"]} more left out to keep this short)')
    if page["visual"]:
        lines.append("Most of this page is drawn as pictures, so this list may miss what they see.")
    return "\n".join(lines)


def render(page: dict, rules: dict) -> str:
    """The page as a prompt section, with the agent's screen rules around it (``rules``: the flow's
    ``rules``). They live here, not in each agent's prompt, so every embedded agent behaves the same
    unless it changes one."""
    before = "\n".join(rules[k] for k in RULES_BEFORE)
    after = "\n".join(rules[k] for k in RULES_AFTER)
    return f"# On the person's screen now\n{before}\n\n{describe(page)}\n\n{after}"


def point_action(page: dict | None, ref: str) -> dict | None:
    """The page action for ``point REF``, or None when REF is not an element of the page now open."""
    element = next((e for e in (page or {}).get("elements", []) if e["ref"] == ref), None)
    if element is None:
        return None
    return {"action": "highlight", "ref": ref, "name": element["name"], "path": page["path"]}


EVENT_NAME = re.compile(r"[^a-z0-9_]+")


def event_name(name) -> str:
    """An app event's name as the flow reads it: lower_snake_case, at most 40 characters."""
    return EVENT_NAME.sub("_", str(name or "").strip().lower()).strip("_")[:40]
