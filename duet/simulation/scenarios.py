"""Scenarios for simulated calls: who the caller is and what they want, one YAML file each.

    title      shown in the scenario picker
    agent      the agent's name this scenario is written for (optional; the page filters on it)
    caption    one line on the caller's situation: the title card and the first caption (optional)
    watch      a few short beats to look out for, shown on the title card (optional)
    caller     the caller's first name, shown on the demo page (optional)
    caller_role  who they are, in a few words, e.g. "café owner" (optional)
    voice      the caller's Cartesia voice id (optional; DUET_CALLER_VOICE_ID otherwise)
    eot_threshold, eot_timeout_ms
               how soon the caller decides the agent has finished (Flux, 0.5-0.9 and ms; optional,
               the DUET_FLUX_* settings otherwise). Lower cuts in sooner: an impatient caller
               talks over the agent's pauses, and the agent stops to listen.
    photo      a picture in <scenarios dir>/photos the caller can send from the page when asked
               (optional; the persona says what it shows)
    persona    the caller's situation and goal, appended to prompts/caller.md
"""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel


class Scenario(BaseModel):
    id: str
    title: str
    persona: str
    agent: str = ""
    caption: str = ""
    watch: list[str] = []
    caller: str = ""
    caller_role: str = ""
    voice: str = ""
    photo: str = ""
    eot_threshold: float | None = None
    eot_timeout_ms: int | None = None


def load_scenarios(directory: Path) -> dict[str, Scenario]:
    """Every scenario in ``directory``, keyed by file name without the extension."""
    if not directory.is_dir():
        return {}
    return {p.stem: Scenario(id=p.stem, **yaml.safe_load(p.read_text()))
            for p in sorted(directory.glob("*.yaml"))}
