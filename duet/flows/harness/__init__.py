"""The flow agents' test harness: an agent's own tests, played by a simulated user in voice, chat and
screen mode (a voice call with the page open), checked, measured and stored.

    config.py         settings, from the environment, with defaults
    user.py           the simulated user (one class, every mode's wording in one place) and a scripted one
    persona.py        per-test traits of the user (urgency, terseness, politeness)
    loop.py           one conversation, driving the engine's FlowConversation (or any factory like it)
    checks.py         outcome and values (code truth), the blind judge, the channel judge
    metrics.py        a run's numbers per mode
    store.py          one JSONL file per run: metadata, then a row per conversation
    compare.py        two runs side by side: per-mode deltas and per-test flips
    single_prompt.py  a plain single-prompt agent as a one-node flow, for flow vs single-prompt runs
    runner.py         run_tests, the stable entry point
    cli.py            python -m duet.flows.harness run | compare | runs
"""

from .config import HarnessConfig
from .runner import RunSummary, load_agent, run_tests
from .single_prompt import single_prompt_agent
from .store import ResultsStore
from .user import MODES, Action, ScriptedUser, SimulatedUser

__all__ = ["MODES", "Action", "HarnessConfig", "ResultsStore", "RunSummary", "ScriptedUser", "SimulatedUser",
           "load_agent", "run_tests", "single_prompt_agent"]
