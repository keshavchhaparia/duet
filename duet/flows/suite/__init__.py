"""The flow agents' test suite: test sets as data, generated cases, a persona library, eval runs over sets x
personas x modes x runs, graded by code and by a judge, scored and compared. Built on the harness
(``duet.flows.harness``), which plays and checks each conversation.

    cases.py      a case's shape, its checks against the agent, the agent file's own tests as cases
    personas.py   the persona library and its built-in personas
    generate.py   cases written from an agent, by kind (happy, edge, tool_failure, adversarial, channel)
    grading.py    the judged score (success / watch-outs / expected flow) and the agent's failure modes
    campaign.py   plan and play one eval run
    scores.py     a run's scores per mode, persona, set and case; two runs compared
    store.py      SQLite: sets (versioned), personas, per-agent settings, runs and their rows
    config.py     settings, from the environment, with defaults
    library.py    ``Suite``, the one API the builder's routes and the build assistant use
"""

from .config import SuiteConfig
from .generate import GEN_KINDS
from .library import (Suite, SuiteError, compare_runs, default_suite, generate_cases, run_summary, save_set,
                      start_run, use_suite)
from .store import SuiteStore

__all__ = ["GEN_KINDS", "Suite", "SuiteConfig", "SuiteError", "SuiteStore", "compare_runs", "default_suite",
           "generate_cases", "run_summary", "save_set", "start_run", "use_suite"]
