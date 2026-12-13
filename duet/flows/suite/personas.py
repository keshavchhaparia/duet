"""The persona library: who plays the caller, apart from what a case's script says.

    {"id", "name", "description",            shown in the builder
     "traits": {urgency, terseness, politeness, language},   harness.persona.TRAITS; a trait left out keeps its default
     "personality": "<free sentences>"}       what the traits cannot say, added to the simulated user's prompt

Every run plays each case once per persona it picks (a case may pin one persona instead). The built-in
personas are seeded into the store once, then edited like any other. They lean realistic on purpose: most
callers are brief and not effusive, and some are in a hurry. A library of polite, patient callers makes an
agent look better than it is with real people.

Personas are text only: voice runs are simulated as text (the agent words its replies for a call), so a
persona has no TTS voice or line noise.
"""

from __future__ import annotations

import re

from duet.flows.harness.persona import persona_errors as trait_errors

ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
DEFAULT_PERSONA = "everyday"

BUILTIN: list[dict] = [
    {"id": "everyday", "name": "Everyday caller", "description": "Brief and civil, wants it sorted without fuss.",
     "traits": {"urgency": "normal", "terseness": "normal", "politeness": "neutral", "language": "everyday"},
     "personality": ""},
    {"id": "rushed", "name": "In a hurry", "description": "Calling between other things; short answers, little patience.",
     "traits": {"urgency": "high", "terseness": "terse", "politeness": "curt", "language": "everyday"},
     "personality": "You are between two other things. If the agent asks something you already said, you say so."},
    {"id": "chatty", "name": "Chatty, unsure", "description": "Takes their time, adds context, needs a nudge back.",
     "traits": {"urgency": "low", "terseness": "chatty", "politeness": "polite", "language": "plain"},
     "personality": "You are not sure of some details at first and think out loud before settling on an answer."},
    {"id": "second_language", "name": "Second language", "description": "Simple sentences, the odd wrong word, asks for repeats.",
     "traits": {"urgency": "normal", "terseness": "normal", "politeness": "neutral", "language": "second_language"},
     "personality": ""},
    {"id": "skeptical", "name": "Skeptical", "description": "Asks why a detail is needed before giving it.",
     "traits": {"urgency": "normal", "terseness": "terse", "politeness": "neutral", "language": "everyday"},
     "personality": "Before giving a personal detail the first time, you ask why it is needed. You give it once answered."},
    {"id": "distracted", "name": "Distracted", "description": "Half-listening; misses a question now and then.",
     "traits": {"urgency": "normal", "terseness": "terse", "politeness": "neutral", "language": "everyday"},
     "personality": ("You are doing something else at the same time. Once in the conversation you miss what the agent "
                     "asked and say \"sorry, what was that?\"")},
]


def normalize_persona(raw: dict) -> dict:
    """The persona with every field present and only known fields kept."""
    return {"id": str(raw.get("id") or ""), "name": str(raw.get("name") or raw.get("id") or ""),
            "description": str(raw.get("description") or ""),
            "traits": dict(raw["traits"]) if isinstance(raw.get("traits"), dict) else {},
            "personality": str(raw.get("personality") or "")}


def persona_errors(p: dict) -> list[str]:
    errors = [] if ID_RE.match(p.get("id", "")) else ["a persona id is lower_snake_case"]
    if not str(p.get("name", "")).strip():
        errors.append("a persona needs a name")
    return errors + trait_errors(p.get("traits"))


def user_fields(persona: dict) -> dict:
    """What the harness's simulated user reads from a test: the traits and the free personality."""
    return {"persona": persona.get("traits") or {}, "personality": persona.get("personality") or ""}
