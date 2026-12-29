"""What the logs may hold: no name, day or other argument of a tool unless DUET_LOG_TOOL_DATA=on. Each check runs in
its own process, because loguru's handlers belong to the whole process."""

import os
import subprocess
import sys

import pytest

from duet.config import ROOT

# A look-up that breaks with the arguments in its frames and in its own message.
BROKEN_TOOL = """
import asyncio, json
from duet.flows import agents
from duet.flows.prompt_turn import Call

async def tool(tool, args):
    person = args["name"]
    raise ValueError(f"no such person: {person}")

async def stream(request):
    if any(i.get("type") == "function_call_output" for i in request.input):
        yield "Sorry, that is not working."
    else:
        yield Call("c1", "find_booking", json.dumps({"name": "Marigold"}))

async def talk():
    agent = agents.load_agent({"kind": "prompt", "id": "p", "name": "P", "prompt": "Hi.", "tools": [
        {"id": "find_booking", "description": "Finds a booking.", "url": "https://shop.example/f", "parameters": {"name": "their name"}}]})
    conv = agents.conversation(agent, agent["channels"][0], stream=stream, tool=tool)
    print("".join([p async for p in conv.send("Where is my bike?")]))
"""
SERVER = BROKEN_TOOL + """
from duet import server

async def main():
    async with server.lifespan(server.app):
        await talk()
asyncio.run(main())
"""
HARNESS = BROKEN_TOOL + """
import duet.flows.harness.cli as cli
try:
    cli.main(["run", "no_such_agent"])
except BaseException:
    pass
asyncio.run(talk())
"""


@pytest.mark.parametrize("script", [SERVER, HARNESS], ids=["server", "harness"])
@pytest.mark.parametrize("shown", ["off", "on"])
def test_a_tool_that_raises_logs_its_arguments_only_when_asked_to(script, shown, tmp_path):
    env = {**os.environ, "OPENAI_API_KEY": "dummy", "DEEPGRAM_API_KEY": "dummy", "CARTESIA_API_KEY": "dummy",
           "DUET_QUARRY_URL": "", "DUET_DB_PATH": str(tmp_path / "duet.db"), "DUET_FLOWS_DB_PATH": str(tmp_path / "flows.db"),
           "DUET_LOG_TOOL_DATA": shown}
    done = subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    assert "that is not working" in done.stdout, done.stderr
    assert "tool find_booking raised" in done.stderr and "ValueError" in done.stderr
    assert "in tool" in done.stderr, "where it broke is still there"
    assert ("Marigold" in done.stderr) == (shown == "on")
