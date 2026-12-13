"""The flow builder's assistant: a chat in the builder that builds, edits, tests and explains flow agents.

In Duet every agent is a flow; someone with a single prompt asks the assistant to turn it into one. The
assistant is a Deep Agents agent with no shell, editing the agent only through typed operations (ops.py), checked by
the validator and a linter (lint.py), with best practice in a skills library (skills/). Duet runs it in
process: it reads and saves through the builder's store, validates with ``flow_config.validate`` and
simulates with the test harness, with no HTTP between them. When a turn ends with a draft that validates,
the draft is saved as a new version, so Undo is a revert.

    config.py    settings from the environment, with defaults
    ops.py       the typed edit operations
    lint.py      design problems the validator allows
    session.py   one session: base, proposed operations, events; one JSON file each
    tools.py     what the model can do (plain Python)
    service.py   sessions, background turns, catching up with saves, auto-apply
    agent.py     the Deep Agents agent and the turn's event stream (optional dependencies)
    api.py       the router under /api/flows/builder/assistant, with server-sent events

The model library is an optional dependency group, so the rest of Duet runs without it:
``uv sync --extra assistant``.
"""

from __future__ import annotations

from importlib.util import find_spec

INSTALL_HINT = "The build assistant needs its optional dependencies: run `uv sync --extra assistant` and restart."
REQUIRED = ("deepagents", "langchain_openai")


def available() -> bool:
    """Whether the optional dependencies the model side needs are installed."""
    return all(find_spec(name) is not None for name in REQUIRED)
