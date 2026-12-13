"""The assistant's settings, each read from the environment with a default. ``AssistantConfig.from_env()``
reads them once; nothing else in the package reads the environment, so a test can pass its own config.

    DUET_FLOWS_ASSISTANT_MODEL               openai:gpt-5.4        provider:model for the assistant itself
    DUET_FLOWS_ASSISTANT_EFFORT              medium                its reasoning effort ("" for none, e.g. gpt-4.1)
    DUET_FLOWS_ASSISTANT_MAX_STEPS           150                   graph steps per stretch of a turn; past it the turn
                                                                   carries on (a status line says so) until
    DUET_FLOWS_ASSISTANT_TURN_MAX_SECONDS    14400                 a turn's whole budget: a long test-and-fix loop
                                                                   runs for hours, then stops and says why
    DUET_FLOWS_ASSISTANT_RETRIES             6                     transient model errors in a row (rate limit, lost
                                                                   connection, timeout, server error) it waits out
    DUET_FLOWS_ASSISTANT_RETRY_WAIT_SECONDS  10                    the first wait; it doubles each time, up to
    DUET_FLOWS_ASSISTANT_RETRY_WAIT_MAX_SECONDS 300
    DUET_FLOWS_ASSISTANT_DIR                 data/flows_assistant  one JSON file per session, from the repo root
    DUET_FLOWS_ASSISTANT_SKILLS_DIR          (the package's skills/) the skills library, mounted read only
    DUET_FLOWS_ASSISTANT_SIM_TIMEOUT_SECONDS 900                   one simulate call gives up after this long
    DUET_FLOWS_ASSISTANT_SIM_TRANSCRIPT_TURNS 40                   transcript lines per simulated conversation shown
    DUET_FLOWS_ASSISTANT_KB_READ_CHARS       6000                  characters of a knowledge base one read returns
    DUET_FLOWS_ASSISTANT_DOCUMENT_PASSAGES   5                     passages one search_document returns
    DUET_FLOWS_ASSISTANT_PREVIEW_CHARS       240                   tool arguments and results in the event stream
    DUET_FLOWS_ASSISTANT_KEEPALIVE_SECONDS   15                    a quiet event stream sends a keepalive this often
    DUET_FLOWS_ASSISTANT_PLACEHOLDER_URL     https://example.invalid/replace-me/{tool}
                                                                   the url a new tool gets until the person gives
                                                                   the real one (.invalid never resolves)
    DUET_FLOWS_ASSISTANT_NAME                Pilot                 what it calls itself (the builder's HELPER says the same)
    DUET_FLOWS_ASSISTANT_RUNS_LISTED         10                    simulations and test-suite runs listed per agent
    DUET_FLOWS_ASSISTANT_RUN_WAIT_SECONDS    900                   read_test_run waits this long for a running run
    DUET_FLOWS_ASSISTANT_RUN_POLL_SECONDS    5                     and reads it this often meanwhile
    DUET_FLOWS_ASSISTANT_ASK_OPTIONS         4                     answers a question to the person offers to tap
    DUET_FLOWS_ASSISTANT_ASK_OPTION_CHARS    80                    the longest an answer to tap may be

How many conversations a simulation runs at once, and the simulated user and judge models, are the
harness's settings (duet/flows/harness/config.py: FF_SIM_CONCURRENCY, FF_CALLER_MODEL, FF_JUDGE_MODEL).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PACKAGE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class AssistantConfig:
    model: str = "openai:gpt-5.4"
    effort: str = "medium"
    max_steps: int = 150          # graph steps per stretch of a turn
    turn_max_s: float = 14400.0   # a turn's whole budget, across stretches and waits
    retries: int = 6              # transient model errors in a row it waits out
    retry_wait_s: float = 10.0    # the first wait, doubling
    retry_wait_max_s: float = 300.0
    sessions_dir: Path = REPO_ROOT / "data" / "flows_assistant"
    skills_dir: Path = PACKAGE / "skills"
    sim_timeout_s: float = 900.0
    sim_transcript_turns: int = 40
    kb_read_chars: int = 6000
    document_passages: int = 5
    preview_chars: int = 240
    keepalive_s: float = 15.0
    placeholder_url: str = "https://example.invalid/replace-me/{tool}"
    name: str = "Pilot"           # what the assistant is called (the builder's HELPER says the same)
    runs_listed: int = 10         # stored runs listed per agent (simulations and test-suite runs)
    run_wait_s: float = 900.0     # read_test_run waits this long for a running test run
    run_poll_s: float = 5.0       # and reads it this often meanwhile
    ask_options: int = 4          # answers a question to the person offers to tap
    ask_option_chars: int = 80    # the longest an answer to tap may be

    @property
    def threads_path(self) -> Path:
        """The model's saved conversation threads, one SQLite file beside the session files."""
        return Path(self.sessions_dir) / "threads.sqlite"

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> AssistantConfig:
        d = cls()

        def path(key: str, default: Path) -> Path:
            p = Path(env.get(key, str(default)))
            return p if p.is_absolute() else REPO_ROOT / p

        return cls(model=env.get("DUET_FLOWS_ASSISTANT_MODEL", d.model),
                   effort=env.get("DUET_FLOWS_ASSISTANT_EFFORT", d.effort),
                   max_steps=int(env.get("DUET_FLOWS_ASSISTANT_MAX_STEPS", d.max_steps)),
                   turn_max_s=float(env.get("DUET_FLOWS_ASSISTANT_TURN_MAX_SECONDS", d.turn_max_s)),
                   retries=int(env.get("DUET_FLOWS_ASSISTANT_RETRIES", d.retries)),
                   retry_wait_s=float(env.get("DUET_FLOWS_ASSISTANT_RETRY_WAIT_SECONDS", d.retry_wait_s)),
                   retry_wait_max_s=float(env.get("DUET_FLOWS_ASSISTANT_RETRY_WAIT_MAX_SECONDS", d.retry_wait_max_s)),
                   sessions_dir=path("DUET_FLOWS_ASSISTANT_DIR", d.sessions_dir),
                   skills_dir=path("DUET_FLOWS_ASSISTANT_SKILLS_DIR", d.skills_dir),
                   sim_timeout_s=float(env.get("DUET_FLOWS_ASSISTANT_SIM_TIMEOUT_SECONDS", d.sim_timeout_s)),
                   sim_transcript_turns=int(env.get("DUET_FLOWS_ASSISTANT_SIM_TRANSCRIPT_TURNS", d.sim_transcript_turns)),
                   kb_read_chars=int(env.get("DUET_FLOWS_ASSISTANT_KB_READ_CHARS", d.kb_read_chars)),
                   document_passages=int(env.get("DUET_FLOWS_ASSISTANT_DOCUMENT_PASSAGES", d.document_passages)),
                   preview_chars=int(env.get("DUET_FLOWS_ASSISTANT_PREVIEW_CHARS", d.preview_chars)),
                   keepalive_s=float(env.get("DUET_FLOWS_ASSISTANT_KEEPALIVE_SECONDS", d.keepalive_s)),
                   name=env.get("DUET_FLOWS_ASSISTANT_NAME", d.name),
                   runs_listed=int(env.get("DUET_FLOWS_ASSISTANT_RUNS_LISTED", d.runs_listed)),
                   run_wait_s=float(env.get("DUET_FLOWS_ASSISTANT_RUN_WAIT_SECONDS", d.run_wait_s)),
                   run_poll_s=float(env.get("DUET_FLOWS_ASSISTANT_RUN_POLL_SECONDS", d.run_poll_s)),
                   ask_options=int(env.get("DUET_FLOWS_ASSISTANT_ASK_OPTIONS", d.ask_options)),
                   ask_option_chars=int(env.get("DUET_FLOWS_ASSISTANT_ASK_OPTION_CHARS", d.ask_option_chars)),
                   placeholder_url=env.get("DUET_FLOWS_ASSISTANT_PLACEHOLDER_URL", d.placeholder_url))
