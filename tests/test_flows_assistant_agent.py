"""The assistant's model side (duet/flows/assistant/agent.py) with a scripted chat model: the skills library
loads through Deep Agents' own parser, the shell is gone, and one turn streams its steps and saves the draft.
Skipped when the optional dependencies are not installed (uv sync --extra assistant)."""

import pytest

pytest.importorskip("deepagents")
pytest.importorskip("langchain_openai")

from deepagents.middleware.skills import _list_skills_with_errors  # noqa: E402
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel  # noqa: E402
from langchain_core.messages import AIMessage, ToolMessage  # noqa: E402

from duet.flows.assistant import agent  # noqa: E402
from duet.flows.assistant.config import AssistantConfig  # noqa: E402
from duet.flows.assistant.service import AssistantService  # noqa: E402
from duet.flows.assistant.session import Sessions  # noqa: E402
from duet.flows.assistant.tools import Toolbox  # noqa: E402

AGENT = "bright_smile_dental"


class ScriptedModel(FakeMessagesListChatModel):
    """Answers with the given messages in order; tool binding is accepted and ignored."""

    def bind_tools(self, tools, **kwargs):
        return self


def test_every_skill_loads_through_deep_agents():
    config = AssistantConfig()
    skills, error = _list_skills_with_errors(agent.backend(config), agent.SKILLS_MOUNT)
    assert error is None
    assert sorted(s["name"] for s in skills) == sorted(p.parent.name for p in config.skills_dir.glob("*/SKILL.md"))


def test_the_prompt_carries_the_document_shape_and_no_placeholders():
    text = agent.system_prompt(AssistantConfig(placeholder_url="https://example.invalid/x/{tool}"))
    assert "https://example.invalid/x/{tool}" in text and "{placeholder_url}" not in text and "{models}" not in text
    assert "## The agent document" in text and "COMPONENT (Duet)" in text


async def test_the_model_gets_the_tools_but_no_shell_and_cannot_change_skills(tmp_path, flow_agents_in_memory):
    store = flow_agents_in_memory
    config = AssistantConfig(sessions_dir=tmp_path)
    box = Toolbox(Sessions(tmp_path).new(AGENT, store.get(AGENT), is_new=False), store, config)
    tools = agent.model_tools(box)
    assert [t.name for t in tools] == list(Toolbox.TOOLS)
    assert "upsert" in next(t for t in tools if t.name == "propose").description
    skill = config.skills_dir / "building-a-new-agent" / "SKILL.md"
    before = skill.read_text()
    model = ScriptedModel(responses=[
        AIMessage(content="", tool_calls=[
            {"name": "execute", "args": {"command": "echo hi"}, "id": "c1", "type": "tool_call"},
            {"name": "delete", "args": {"file_path": "/skills/building-a-new-agent/SKILL.md"}, "id": "c2", "type": "tool_call"},
            {"name": "write_file", "args": {"file_path": "/skills/new/SKILL.md", "content": "x"}, "id": "c3", "type": "tool_call"},
        ]),
        AIMessage(content="ok"),
    ])
    service = AssistantService(config, runner=agent.make_runner(config, model))
    s = service.start(store, AGENT)
    service.turn(store, s, "try the shell")
    await s.task
    results = {e["name"]: e["preview"] for e in s.events if e["type"] == "tool_result"}
    assert set(results) == {"execute", "delete", "write_file"}, s.events
    assert all(word not in results["execute"] for word in ("\nhi", '"hi"')) and "not" in results["execute"].lower()
    assert skill.read_text() == before and not (config.skills_dir / "new").exists()


async def test_a_turn_streams_steps_and_saves_the_draft(tmp_path, flow_agents_in_memory):
    store = flow_agents_in_memory
    ops = [{"op": "upsert", "kind": "variable", "why": "remember the answer",
            "item": {"id": "wants_reminder", "description": "whether they want a reminder text", "type": "boolean"}}]
    model = ScriptedModel(responses=[
        AIMessage(content="Adding the reminder detail.", tool_calls=[
            {"name": "propose", "args": {"ops": ops}, "id": "call_1", "type": "tool_call"}]),
        AIMessage(content="", tool_calls=[{"name": "check", "args": {}, "id": "call_2", "type": "tool_call"}]),
        AIMessage(content="I added a reminder detail."),
    ])
    config = AssistantConfig(sessions_dir=tmp_path)
    service = AssistantService(config, runner=agent.make_runner(config, model))
    s = service.start(store, AGENT)
    service.turn(store, s, "add a reminder detail")
    await s.task
    types = [e["type"] for e in s.events]
    assert types[-1] == "done", s.events
    assert [e["name"] for e in s.events if e["type"] == "tool"] == ["propose", "check"]
    assert [e["name"] for e in s.events if e["type"] == "tool_result"] == ["propose", "check"]
    assert "applied" in types
    assert any(v["id"] == "wants_reminder" for v in store.get(AGENT)["variables"])


def test_a_failed_tool_call_shows_its_error_not_its_arguments():
    failed = ToolMessage(content="Error invoking tool 'propose' with kwargs {'ops': [" + "x" * 500 + "]} with error:\n "
                         "ops.0.op: Input should be 'set'\n Please fix the error and try again.",
                         tool_call_id="1", name="propose", status="error")
    preview = agent.result_preview(failed, 240)
    assert preview.startswith("Failed: ops.0.op: Input should be 'set'") and "xxx" not in preview
    assert agent.result_preview(ToolMessage(content="Shown.", tool_call_id="2", name="show_on_canvas"), 240) == "Shown."


# ---- long turns: a test-and-fix loop runs for hours, so a turn must outlive its step cap, a flaky model and a
# failing tool (each ended a turn before, found 2026-12-13) ------------------------------------------------------

def _rate_limited():
    import httpx
    import openai
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    return openai.RateLimitError("rate limited", response=httpx.Response(429, request=request), body=None)


class FlakyModel(ScriptedModel):
    """Raises a rate limit on its first ``fails`` calls, then answers as scripted."""
    fails: int = 1

    def _generate(self, *args, **kwargs):
        if self.fails > 0:
            self.fails -= 1
            raise _rate_limited()
        return super()._generate(*args, **kwargs)


def _call(name: str, i: int, args: dict | None = None) -> dict:
    return {"name": name, "args": args or {}, "id": f"c{i}", "type": "tool_call"}


async def _turn(tmp_path, store, model, sleeps=None, clock=None, text="go", session=None, **settings):
    import time
    config = AssistantConfig(sessions_dir=tmp_path, **{"retry_wait_s": 1.0, **settings})

    async def sleep(seconds):
        (sleeps if sleeps is not None else []).append(seconds)
    service = AssistantService(config, runner=agent.make_runner(config, model, sleep=sleep, clock=clock or time.monotonic))
    s = session or service.start(store, AGENT)
    service.turn(store, s, text)
    await s.task
    return s, service


async def test_a_turn_carries_on_past_its_step_cap(tmp_path, flow_agents_in_memory):
    reads = [AIMessage(content="", tool_calls=[_call("read_defaults", i)]) for i in range(12)]
    s, _ = await _turn(tmp_path, flow_agents_in_memory, ScriptedModel(responses=[*reads, AIMessage(content="all done")]),
                       max_steps=10)
    assert s.events[-1]["type"] == "done", s.events
    assert sum(e["type"] == "tool_result" for e in s.events) == 12
    assert any(e["type"] == "status" and "stretch 2" in e["text"] for e in s.events)


async def test_a_turn_stops_when_its_whole_budget_is_spent(tmp_path, flow_agents_in_memory):
    ticks = iter(range(0, 10_000, 100))
    reads = [AIMessage(content="", tool_calls=[_call("read_defaults", i)]) for i in range(40)]
    s, _ = await _turn(tmp_path, flow_agents_in_memory, ScriptedModel(responses=reads), max_steps=5, turn_max_s=150,
                       clock=lambda: next(ticks))
    assert s.events[-1]["type"] == "error" and "whole budget" in s.events[-1]["text"], s.events[-1]


async def test_a_turn_waits_out_a_rate_limit_and_gives_up_after_its_retries(tmp_path, flow_agents_in_memory):
    sleeps: list[float] = []
    s, _ = await _turn(tmp_path, flow_agents_in_memory, FlakyModel(fails=2, responses=[AIMessage(content="fine")]),
                       sleeps=sleeps)
    assert s.events[-1]["type"] == "done" and sleeps == [1.0, 2.0]
    sleeps.clear()
    s, _ = await _turn(tmp_path, flow_agents_in_memory, FlakyModel(fails=9, responses=[AIMessage(content="fine")]),
                       sleeps=sleeps, retries=3, retry_wait_max_s=3)
    assert s.events[-1]["type"] == "error" and "RateLimitError" in s.events[-1]["text"] and sleeps == [1.0, 2.0, 3.0]


async def test_a_tool_that_raises_is_an_answer_not_the_end_of_the_turn(tmp_path, flow_agents_in_memory, monkeypatch):
    async def broken(self):
        """Read the agent."""
        raise RuntimeError("store went away")
    monkeypatch.setattr(Toolbox, "read_agent", broken)
    model = ScriptedModel(responses=[AIMessage(content="", tool_calls=[_call("read_agent", 1)]), AIMessage(content="ok")])
    s, _ = await _turn(tmp_path, flow_agents_in_memory, model)
    result = next(e for e in s.events if e["type"] == "tool_result")
    assert "RuntimeError: store went away" in result["preview"] and s.events[-1]["type"] == "done"


async def test_the_conversation_survives_a_restart(tmp_path, flow_agents_in_memory):
    from langchain_core.messages import HumanMessage
    seen: list[list] = []

    class Recording(ScriptedModel):
        def _generate(self, messages, *args, **kwargs):
            seen.append([m.content for m in messages if isinstance(m, HumanMessage)])
            return super()._generate(messages, *args, **kwargs)
    s, _ = await _turn(tmp_path, flow_agents_in_memory, Recording(responses=[AIMessage(content="noted")]),
                       text="the first ask")
    # a new process: the session comes back from its file, the thread from the SQLite file
    again = Sessions(tmp_path).get(s.id)
    again.busy = False
    await _turn(tmp_path, flow_agents_in_memory, Recording(responses=[AIMessage(content="yes")]), text="carry on",
                session=again)
    assert "the first ask" in seen[-1] and "carry on" in seen[-1]


def test_the_todo_list_becomes_a_plan_the_page_draws_as_a_checklist():
    todos = {"todos": [{"content": "Greet the caller", "status": "completed"}, {"content": "Book", "status": "in_progress"},
                       {"content": "Test it"}, "not a todo"]}
    assert agent.plan_items(todos) == [{"text": "Greet the caller", "status": "completed"},
                                       {"text": "Book", "status": "in_progress"}, {"text": "Test it", "status": "pending"}]
    assert agent.plan_items({}) == [] and agent.plan_items(None) == []


def test_the_model_has_the_todo_tool_the_checklist_is_drawn_from(tmp_path, flow_agents_in_memory):
    # Deep Agents 0.7 dropped write_todos from its defaults; without it the person never sees a plan.
    store = flow_agents_in_memory
    config = AssistantConfig(sessions_dir=tmp_path)
    box = Toolbox(Sessions(tmp_path).new(AGENT, store.get(AGENT), is_new=False), store, config)
    graph = agent.build(config, box, checkpointer=None, model=ScriptedModel(responses=[AIMessage(content="ok")]))
    tools = graph.get_graph().nodes["tools"].data.tools_by_name
    assert "write_todos" in tools and "ask_person" in tools
