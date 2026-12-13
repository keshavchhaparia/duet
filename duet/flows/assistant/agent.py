"""The model side: a Deep Agents agent with the session's tools, our prompt, the skills library, and no shell.

Deep Agents brings planning (a todo list), a scratch filesystem kept in the agent's state, sub-agents with
their own context, and summarising of long threads. We add the tools (tools.py), a short system prompt
(prompts/system.md), the agent document's shape (flow_config's docstring, the one place that defines it),
and the skills library (skills/<topic>/SKILL.md): best practice the model sees listed by name and
description and opens only when a task needs it, so the prompt stays small and the library can grow.
Skills are mounted read only at /skills/; the rest of the filesystem is scratch in the agent's state. The
shell tool is excluded, so the assistant can only do what its tools allow.

This module needs the optional dependencies: ``uv sync --extra assistant``.
"""

from __future__ import annotations

import asyncio
import functools
import json
import time

from deepagents import FilesystemPermission, HarnessProfile, create_deep_agent, register_harness_profile
from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend
from langchain.agents.middleware import TodoListMiddleware
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphRecursionError
from loguru import logger

from duet.flows import builder_api, flow_config

from .config import PACKAGE, AssistantConfig
from .session import Session
from .tools import Toolbox

SKILLS_MOUNT = "/skills/"

# No shell for any provider, whatever backend a later change picks.
for _provider in ("anthropic", "openai"):
    register_harness_profile(_provider, HarnessProfile(excluded_tools=frozenset({"execute"})))

# The model's conversation thread per session, saved after every step in one SQLite file beside the session
# files: a turn that stops part-way (a step cap, a lost connection) carries on from its last step, and after a
# restart the model still has the whole conversation. Opened for a turn and closed after it: the driver's worker
# thread would otherwise keep the process from exiting.


def _transient_errors() -> tuple[type[BaseException], ...]:
    """Model errors worth waiting out (by type: a rate limit, a lost connection, a timeout, a server error),
    from whichever provider libraries are installed."""
    import httpx
    kinds: list[type[BaseException]] = [httpx.TransportError, asyncio.TimeoutError]
    for module in ("openai", "anthropic"):
        try:
            lib = __import__(module)
        except ImportError:
            continue
        kinds += [getattr(lib, n) for n in ("RateLimitError", "APIConnectionError", "InternalServerError") if hasattr(lib, n)]
    return tuple(kinds)


TRANSIENT = _transient_errors()


def chat_model(config: AssistantConfig):
    provider = config.model.split(":", 1)[0]
    if provider == "openai" and config.effort:
        return init_chat_model(config.model, reasoning={"effort": config.effort})
    if provider == "anthropic" and config.effort:
        return init_chat_model(config.model, max_tokens=32000, thinking={"type": "adaptive"},
                               output_config={"effort": config.effort})
    return init_chat_model(config.model)


def system_prompt(config: AssistantConfig) -> str:
    """The same text every turn, so the provider can cache it."""
    text = (PACKAGE / "prompts" / "system.md").read_text()
    text = (text.replace("{placeholder_url}", config.placeholder_url).replace("{models}", ", ".join(builder_api.MODELS))
            .replace("{name}", config.name))
    return text + "\n\n## The agent document\n" + (flow_config.__doc__ or "")


def backend(config: AssistantConfig) -> CompositeBackend:
    """Scratch notes in the agent's state; the skills library from disk, under /skills/."""
    return CompositeBackend(default=StateBackend(),
                            routes={SKILLS_MOUNT: FilesystemBackend(root_dir=config.skills_dir, virtual_mode=True)})


def guarded(box: Toolbox, name: str):
    """The tool's method, answering "open an agent first" while none is open, unless it works anywhere."""
    method = getattr(box, name)
    anywhere = name in Toolbox.ANYWHERE

    @functools.wraps(method)
    async def call(*args, **kwargs):
        if not anywhere and (closed := box.no_agent()):
            return closed
        try:
            return await method(*args, **kwargs)
        except Exception as e:  # the model hears it and carries on; a long loop is not ended by one tool
            logger.exception(f"[ASSISTANT] tool {name} raised")
            return f"The {name} tool failed: {type(e).__name__}: {e}. Try again, or another way."
    return call


def model_tools(box: Toolbox) -> list[StructuredTool]:
    """Each Toolbox method as a tool; its docstring is what the model reads."""
    return [StructuredTool.from_function(coroutine=guarded(box, name), name=name,
                                         description=getattr(Toolbox, name).__doc__)
            for name in Toolbox.TOOLS]


def build(config: AssistantConfig, box: Toolbox, checkpointer, model=None):
    return create_deep_agent(
        model=model or chat_model(config), tools=model_tools(box), system_prompt=system_prompt(config),
        backend=backend(config), skills=[SKILLS_MOUNT],
        permissions=[FilesystemPermission(operations=["write"], paths=[SKILLS_MOUNT + "**"], mode="deny")],
        # Deep Agents stopped adding the todo tool by default (0.7); the person's checklist is drawn from it.
        middleware=[TodoListMiddleware()],
        checkpointer=checkpointer, name="duet_flows_assistant")


def short(value, limit: int) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + "..."


def result_preview(m: ToolMessage, limit: int) -> str:
    """A tool result for the drawer. A failed call's message starts with the whole arguments, so show its
    error instead, and log it in full (the arguments are long and the model sees them anyway)."""
    text = m.content if isinstance(m.content, str) else json.dumps(m.content, ensure_ascii=False)
    if m.status == "error" or text.startswith("Error invoking tool"):
        logger.warning(f"[ASSISTANT] tool {m.name} failed: {text[-2000:]}")
        error = text.rsplit(" with error:", 1)[-1].strip()
        return short("Failed: " + error, limit)
    return short(text, limit)


def plan_items(args: dict) -> list[dict]:
    """The todo tool's list as [{text, status}], status pending | in_progress | completed."""
    return [{"text": str(t.get("content", "")), "status": str(t.get("status", "pending"))}
            for t in (args or {}).get("todos") or [] if isinstance(t, dict)]


class TurnBudgetSpent(Exception):
    """The turn ran for its whole budget (DUET_FLOWS_ASSISTANT_TURN_MAX_SECONDS)."""


def make_runner(config: AssistantConfig, model=None, sleep=asyncio.sleep, clock=time.monotonic):
    """A runner for the service: streams one turn, turning what the agent does into the drawer's events.

    A turn is driven in stretches of ``max_steps`` graph steps. One that reaches the end of a stretch, or
    meets a transient model error, carries on from its last saved step (the thread's checkpoint: astream
    with no new input), so a test-and-fix loop can run for hours. It stops when the model is done, when
    ``turn_max_s`` is spent, or after ``retries`` transient errors in a row."""

    async def run(s: Session, box: Toolbox, message: str) -> None:
        config.threads_path.parent.mkdir(parents=True, exist_ok=True)
        async with AsyncSqliteSaver.from_conn_string(str(config.threads_path)) as saver:
            await drive(build(config, box, saver, model), s, message)

    async def drive(agent, s: Session, message: str) -> None:
        run_config = {"configurable": {"thread_id": s.id}, "recursion_limit": config.max_steps}
        deadline = clock() + config.turn_max_s
        step_input: dict | None = {"messages": [{"role": "user", "content": message}]}
        stretches, failures = 1, 0
        while True:
            try:
                await stream(agent, step_input, run_config, s)
                return
            except GraphRecursionError:
                failures = 0
                if clock() >= deadline:
                    raise TurnBudgetSpent(_spent(config))
                stretches += 1
                s.emit("status", text=f"Still working (stretch {stretches})")
            except TRANSIENT as e:
                failures += 1
                wait = min(config.retry_wait_s * 2 ** (failures - 1), config.retry_wait_max_s)
                if failures > config.retries or clock() + wait >= deadline:
                    raise
                logger.warning(f"[ASSISTANT] {type(e).__name__} in session {s.id}, retry {failures} in {wait:.0f}s")
                s.emit("status", text=f"The model is not answering ({type(e).__name__}); trying again in {wait:.0f}s")
                await sleep(wait)
            step_input = None   # carry on from the last saved step

    async def stream(agent, step_input, run_config, s: Session) -> None:
        async for mode, data in agent.astream(step_input, run_config, stream_mode=["messages", "updates"]):
            if mode == "messages":
                chunk, meta = data
                # A sub-agent's words are its own working; only the main agent talks to the person.
                if isinstance(chunk, AIMessageChunk) and chunk.text and not meta.get("lc_agent_name", "").startswith("task"):
                    s.emit("text", delta=chunk.text, msg=chunk.id)   # msg: which message, so two read as two paragraphs
                continue
            for update in (data or {}).values():
                for m in (update or {}).get("messages", []) if isinstance(update, dict) else []:
                    if isinstance(m, AIMessage):
                        for call in m.tool_calls:
                            s.emit("tool", name=call["name"], args=short(call["args"], config.preview_chars))
                            if call["name"] == "write_todos":   # the plan, whole, for the checklist the person watches
                                s.emit("plan", items=plan_items(call["args"]))
                    elif isinstance(m, ToolMessage):
                        s.emit("tool_result", name=m.name, preview=result_preview(m, config.preview_chars))

    return run


def _spent(config: AssistantConfig) -> str:
    hours = config.turn_max_s / 3600
    return (f"This turn has worked for its whole budget ({hours:g} h, DUET_FLOWS_ASSISTANT_TURN_MAX_SECONDS). "
            "Ask me to carry on to keep going from here.")
