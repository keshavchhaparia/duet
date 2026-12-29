"""Duet's two kinds of agent behind one door: everything that loads, checks or runs an agent comes through here, and
nothing else needs to know which kind it has.

    "flow"    steps on a canvas (flow_config.py, conversation.py). What an agent is when its ``kind`` is not set
    "prompt"  one prompt with tools (prompt_config.py, prompt_conversation.py)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from collections.abc import Callable
from pathlib import Path

from .conversation import FlowConversation
from .flow_config import load_flow, validate, with_defaults
from .prompt_config import compiled, load_prompt_agent, prompt_errors
from .prompt_conversation import PromptConversation


@dataclass(frozen=True)
class Kind:
    load: Callable[[dict], dict]            # the agent ready to run; ConfigError when it cannot
    errors: Callable[[dict], list[str]]     # what is wrong with a draft
    fill: Callable[[dict], dict]            # a draft with its defaults and its steps, mistakes and all
    conversation: type[FlowConversation]


KINDS = {"flow": Kind(load_flow, lambda raw: validate(with_defaults(raw)), with_defaults, FlowConversation),
         "prompt": Kind(load_prompt_agent, prompt_errors, compiled, PromptConversation)}


def kind_of(doc: dict) -> str:
    return doc.get("kind") or "flow"


def is_prompt(doc: dict) -> bool:
    return kind_of(doc) == "prompt"


def _kind(doc: dict) -> Kind:
    if kind_of(doc) not in KINDS:
        raise ValueError(f"an agent's kind must be one of {', '.join(KINDS)}")
    return KINDS[kind_of(doc)]


def load_agent(source: str | Path | dict) -> dict:
    """An agent of either kind, from its document or its file, checked and with every default filled in."""
    raw = source if isinstance(source, dict) else json.loads(Path(source).read_text())
    return _kind(raw).load(raw)


def errors(raw: dict) -> list[str]:
    """Everything wrong with a document, as plain sentences; empty when it can run."""
    if kind_of(raw) not in KINDS:
        return [f"An agent's kind must be one of {', '.join(KINDS)}."]
    return _kind(raw).errors(raw)


def filled(raw: dict) -> dict:
    """A draft with its defaults and steps, for showing it: it may still have mistakes."""
    return _kind(raw).fill(raw)


def drawn(doc: dict) -> dict:
    """A saved document as the agents page draws it: with its steps. One that cannot be read is drawn as it is."""
    if not is_prompt(doc):
        return doc
    try:
        return filled(doc)
    except Exception:       # a file dropped in the agents folder may hold anything
        return doc


def conversation(agent: dict, channel: str, **kwargs) -> FlowConversation:
    """A new conversation with a loaded agent. ``kwargs``: as FlowConversation takes them."""
    return _kind(agent).conversation(agent, channel, **kwargs)


def restore(agent: dict, saved: dict, **kwargs) -> FlowConversation:
    """A conversation carried on from its ``snapshot``."""
    return _kind(agent).conversation.restore(agent, saved, **kwargs)
