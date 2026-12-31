"""Every tool says whether it changes something: one that books and does not say so was sent twice when the caller cut in."""

import asyncio
import json
from pathlib import Path

import pytest

from duet.flows.assistant.lint import lint
from duet.flows.tool_runs import ToolRuns

REPO = Path(__file__).parents[1]
OFF_SCRIPT = REPO / "experiments/off_script"
AGENTS = sorted([*(REPO / "duet/flows/templates").glob("*.json"), *(REPO / "experiments/flows/agents").glob("*.json"),
                 *(OFF_SCRIPT / "setups").glob("*.json")])


def read(path: Path) -> dict:
    raw = json.loads(path.read_text())
    return raw.get("agent", raw)


def unmarked(agent: dict) -> list[str]:
    return [f for f in lint(agent) if "does not say whether it changes" in f]


@pytest.mark.parametrize("path", AGENTS, ids=lambda p: p.stem)
def test_the_agents_we_ship_and_test_with_all_say_it(path):
    assert not unmarked(read(path))


@pytest.mark.parametrize("tool, named", [({}, True), ({"changes": True}, False), ({"changes": False}, False), ({"ask_first": True}, False)])
@pytest.mark.parametrize("kind", [{"nodes": [{"id": "hello"}]}, {"kind": "prompt", "prompt": "Help them."}], ids=["flow", "prompt"])
def test_the_setup_check_names_a_tool_that_does_not_say(kind, tool, named):
    assert bool(unmarked({**kind, "tools": [{"id": "book", **tool}]})) is named


@pytest.mark.parametrize("marked, sent", [(True, 1), (False, 2)])
async def test_a_plumber_is_booked_once_when_the_caller_cuts_in_only_if_the_tool_is_marked(marked, sent):
    book = next(t for t in read(OFF_SCRIPT / "setups/plumbing.json")["tools"] if t["id"] == "book")
    arrived, answer, requests = asyncio.Event(), asyncio.Event(), []

    async def desk(_, args):
        requests.append(args)
        arrived.set()
        await answer.wait()
        return {"status": "booked"}
    runs, args = ToolRuns("c1", desk), {"slot": "Wednesday 9 AM"}
    turn = asyncio.create_task(runs.run({**book, "changes": marked}, args))
    await arrived.wait()
    turn.cancel()                                           # the caller cuts in
    await asyncio.gather(turn, return_exceptions=True)
    answer.set()
    assert await runs.run({**book, "changes": marked}, args) == {"status": "booked"}
    assert len(requests) == sent
