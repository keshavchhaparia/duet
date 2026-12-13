"""The harness's settings, each read from the environment with a default. ``HarnessConfig.from_env()``
reads them once; nothing else in the package reads the environment, so a caller (the builder, a test) can
pass its own config.

    FF_CALLER_MODEL          gpt-5.4-mini         the simulated user's model
    FF_CALLER_EFFORT         low                  its reasoning effort
    FF_JUDGE_MODEL           gpt-5.4              the blind judge and the channel judge (duet.flows.common)
    FF_JUDGE_EFFORT          medium               the blind judge's reasoning effort
    FF_CHANNEL_JUDGE_EFFORT  low                  the channel judge's reasoning effort
    FF_SIM_MAX_TURNS         16                   user turns before a conversation is cut off
    FF_SIM_CONCURRENCY       8                    conversations run at once
    FF_HARNESS_DIR           data/flows_harness   where run files go (one JSONL per run), from the repo root
    FF_SCREEN_MENTION        (see SCREEN_MENTION) a regex over the agent's words: once one matches, a user in
                                                  screen mode learns that a page is open on their phone
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from duet.flows.common import JUDGE_MODEL

REPO_ROOT = Path(__file__).resolve().parents[3]

# Words an agent uses when it points a caller at the page. A screen-mode user starts as a plain caller
# and only looks at the page once the agent has said one of these, as a real caller would.
SCREEN_MENTION = r"\b(screen|page|tap|link|button|buttons|form|on your phone)\b"


@dataclass(frozen=True)
class HarnessConfig:
    user_model: str = "gpt-5.4-mini"
    user_effort: str = "low"
    judge_model: str = JUDGE_MODEL
    judge_effort: str = "medium"
    channel_judge_effort: str = "low"
    max_turns: int = 16
    concurrency: int = 8
    data_dir: Path = REPO_ROOT / "data" / "flows_harness"
    screen_mention: str = SCREEN_MENTION

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> HarnessConfig:
        d = cls()
        data_dir = Path(env.get("FF_HARNESS_DIR", str(d.data_dir)))
        return cls(user_model=env.get("FF_CALLER_MODEL", d.user_model),
                   user_effort=env.get("FF_CALLER_EFFORT", d.user_effort),
                   judge_model=env.get("FF_JUDGE_MODEL", d.judge_model),
                   judge_effort=env.get("FF_JUDGE_EFFORT", d.judge_effort),
                   channel_judge_effort=env.get("FF_CHANNEL_JUDGE_EFFORT", d.channel_judge_effort),
                   max_turns=int(env.get("FF_SIM_MAX_TURNS", d.max_turns)),
                   concurrency=int(env.get("FF_SIM_CONCURRENCY", d.concurrency)),
                   data_dir=data_dir if data_dir.is_absolute() else REPO_ROOT / data_dir,
                   screen_mention=env.get("FF_SCREEN_MENTION", d.screen_mention))
