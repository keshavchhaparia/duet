"""The suite's settings, each read from the environment with a default. ``SuiteConfig.from_env()`` reads
them once; nothing else in the package reads the environment, so a caller (the builder, a test) can pass
its own. The harness's own settings (models of the simulated user and judges, turns, concurrency) stay in
``harness.config.HarnessConfig`` and are carried here as ``harness``, with the suite's own models put in: a suite run plays and judges many
conversations, so it defaults to cheaper models than the harness (gpt-6.1-sol judges as steadily as
gpt-5.4 for less, and gpt-6-luna plays a caller at a fraction of gpt-5.4-mini's price).

    FF_SUITE_WEIGHTS         0.60,0.25,0.15  how a judged score is made: success criteria, watch-outs, expected flow
    FF_SUITE_PASS_SCORE      0.8             a conversation passes only with at least this judged score
    FF_SUITE_REQUIRE_SUCCESS 1               every success criterion must be met to pass (0: only the score counts)
    FF_SUITE_REQUIRE_WATCH   1               no watch-out may happen to pass (0: only the score counts)
    FF_SUITE_GEN_MODEL       gpt-6.1-sol     the model that writes generated cases
    FF_SUITE_GEN_EFFORT      medium          its reasoning effort
    FF_SUITE_JUDGE_MODEL     gpt-6.1-sol     the judges of a suite run (blind, channel, criteria)
    FF_SUITE_JUDGE_EFFORT    low             their reasoning effort (the channel judge keeps the harness's)
    FF_SUITE_PLAY_SESSIONS   20            conversations a person plays that are kept at once (oldest dropped)
    FF_SUITE_JUDGE_TOOL_CHARS  600           each tool call's arguments and reply shown to the criteria judge, cut at this
    FF_SUITE_REPLAYS           1             times a conversation the model provider failed (overloaded, cut off) is
                                             played again before it counts as an error
    FF_SUITE_JUDGE_CONTEXT_CHARS  120000     the agent's prompt, steps and knowledge shown to the criteria judge, each cut at
                                             this; large enough for pasted knowledge whole, which the agent sees whole
    FF_SUITE_CALLER_MODEL    gpt-6-luna      the simulated caller of a suite run
    FF_SUITE_CALLER_EFFORT   low             its reasoning effort
    FF_SUITE_GEN_PER_KIND    6               cases per twist kind (edge, adversarial, channel)
    FF_SUITE_GEN_MAX_TARGETS 12              cases per coverage kind at most (happy, branch, values, knowledge, tool_failure)
    FF_SUITE_GEN_CRITIC      1               review every written case in a second call and fix it (0: off)
    FF_SUITE_GEN_CRITIC_EFFORT  low          the review's reasoning effort
    FF_SUITE_GEN_CONTEXT_CHARS  4000         knowledge text and each tool's mock reply shown to the generator, cut at this
    FF_SUITE_MAX_RUNS        5              runs of each case one eval run may ask for
    FF_SUITE_MAX_CONVERSATIONS  400          conversations one eval run may hold (cases x personas x modes x runs)
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from duet.flows.harness.config import HarnessConfig


def _weights(text: str) -> tuple[float, float, float]:
    parts = [float(x) for x in text.split(",")]
    if len(parts) != 3 or any(p < 0 for p in parts) or not sum(parts):
        raise ValueError("FF_SUITE_WEIGHTS must be three non-negative numbers, e.g. 0.60,0.25,0.15")
    return parts[0], parts[1], parts[2]


@dataclass(frozen=True)
class SuiteConfig:
    weights: tuple[float, float, float] = (0.60, 0.25, 0.15)   # success, watch_out_for, expected_flow
    pass_score: float = 0.8
    require_success: bool = True
    require_watch: bool = True
    gen_model: str = "gpt-6.1-sol"
    gen_effort: str = "medium"
    judge_model: str = "gpt-6.1-sol"
    judge_effort: str = "low"
    judge_tool_chars: int = 600
    replays: int = 1
    play_sessions: int = 20
    # At 6000 the judge missed prices in a 33,600-character knowledge base and failed them as unsupported (2026-12-13).
    judge_context_chars: int = 120000
    caller_model: str = "gpt-6-luna"
    caller_effort: str = "low"
    gen_per_kind: int = 6
    gen_max_targets: int = 12
    gen_critic: bool = True
    gen_critic_effort: str = "low"
    gen_context_chars: int = 4000
    max_runs: int = 5
    max_conversations: int = 400
    harness: HarnessConfig = field(default_factory=HarnessConfig)

    @property
    def generator_model(self) -> str:
        return self.gen_model or self.judge_model

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> SuiteConfig:
        d = cls()
        judge_model = env.get("FF_SUITE_JUDGE_MODEL", d.judge_model)
        judge_effort = env.get("FF_SUITE_JUDGE_EFFORT", d.judge_effort)
        caller_model = env.get("FF_SUITE_CALLER_MODEL", d.caller_model)
        caller_effort = env.get("FF_SUITE_CALLER_EFFORT", d.caller_effort)
        harness = replace(HarnessConfig.from_env(env), judge_model=judge_model, judge_effort=judge_effort,
                          user_model=caller_model, user_effort=caller_effort)
        return cls(weights=_weights(env["FF_SUITE_WEIGHTS"]) if env.get("FF_SUITE_WEIGHTS") else d.weights,
                   pass_score=float(env.get("FF_SUITE_PASS_SCORE", d.pass_score)),
                   require_success=env.get("FF_SUITE_REQUIRE_SUCCESS", "1" if d.require_success else "0") != "0",
                   require_watch=env.get("FF_SUITE_REQUIRE_WATCH", "1" if d.require_watch else "0") != "0",
                   gen_model=env.get("FF_SUITE_GEN_MODEL", d.gen_model),
                   gen_effort=env.get("FF_SUITE_GEN_EFFORT", d.gen_effort),
                   gen_per_kind=int(env.get("FF_SUITE_GEN_PER_KIND", d.gen_per_kind)),
                   gen_max_targets=int(env.get("FF_SUITE_GEN_MAX_TARGETS", d.gen_max_targets)),
                   gen_critic=env.get("FF_SUITE_GEN_CRITIC", "1" if d.gen_critic else "0") != "0",
                   gen_critic_effort=env.get("FF_SUITE_GEN_CRITIC_EFFORT", d.gen_critic_effort),
                   gen_context_chars=int(env.get("FF_SUITE_GEN_CONTEXT_CHARS", d.gen_context_chars)),
                   max_runs=int(env.get("FF_SUITE_MAX_RUNS", d.max_runs)),
                   max_conversations=int(env.get("FF_SUITE_MAX_CONVERSATIONS", d.max_conversations)),
                   judge_model=judge_model, judge_effort=judge_effort, caller_model=caller_model,
                   judge_tool_chars=int(env.get("FF_SUITE_JUDGE_TOOL_CHARS", d.judge_tool_chars)),
                   replays=int(env.get("FF_SUITE_REPLAYS", d.replays)),
                   play_sessions=int(env.get("FF_SUITE_PLAY_SESSIONS", d.play_sessions)),
                   judge_context_chars=int(env.get("FF_SUITE_JUDGE_CONTEXT_CHARS", d.judge_context_chars)),
                   caller_effort=caller_effort, harness=harness)
