"""How a simulated user behaves, apart from what their script says: a few traits, each set per test.

A test may carry ``"persona": {"urgency": "high", "terseness": "terse"}``; a trait it leaves out keeps its
default. A test may also carry ``"personality"``: free sentences added after the traits (the suite's persona
library uses it for what the traits cannot say, such as "you push back when asked why something is needed"). The defaults describe an ordinary caller: brief, civil, not overly polite. Simulated users left to
themselves thank the agent on every turn, which makes agents look smoother than they are with real people.
"""

from __future__ import annotations

TRAITS: dict[str, dict[str, str]] = {
    "urgency": {
        "low": "You are in no hurry.",
        "normal": "You want this sorted, without fuss.",
        "high": "You are in a hurry. If the agent repeats itself or stalls, you get short with it.",
    },
    "terseness": {
        "terse": "You answer in as few words as you can, often fragments.",
        "normal": "You answer in a few words or one short sentence, the way most people do.",
        "chatty": "Now and then you add a bit of context or small talk.",
    },
    "politeness": {
        "curt": "You skip pleasantries altogether.",
        "neutral": ("You are civil but not effusive: you rarely say thanks, never \"thank you so much\", "
                    "and you don't apologise for nothing."),
        "polite": "You are warm and thank the agent often.",
    },
    "language": {
        "plain": "You use short, everyday words and simple sentences.",
        "everyday": "You talk the way most people do on the phone.",
        "second_language": ("English is not your first language: simple sentences, the odd wrong word or "
                            "word order, and now and then you ask the agent to say something again."),
    },
}

DEFAULT = {"urgency": "normal", "terseness": "normal", "politeness": "neutral", "language": "everyday"}


def persona_errors(spec: dict | None) -> list[str]:
    errors = []
    for trait, value in (spec or {}).items():
        if trait not in TRAITS:
            errors.append(f"persona trait '{trait}' is not one of {', '.join(TRAITS)}")
        elif value not in TRAITS[trait]:
            errors.append(f"persona {trait} '{value}' is not one of {', '.join(TRAITS[trait])}")
    return errors


def persona_text(spec: dict | None) -> str:
    """The traits as plain sentences for the user's prompt. Raises ValueError on an unknown trait or value."""
    errors = persona_errors(spec)
    if errors:
        raise ValueError("; ".join(errors))
    chosen = {**DEFAULT, **(spec or {})}
    return " ".join(TRAITS[trait][chosen[trait]] for trait in TRAITS)
