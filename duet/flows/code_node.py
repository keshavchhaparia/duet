"""Code nodes: a flow author's Python, run with no model call.

The code reads ``values`` (the call's settled details, a dict of strings) and sets ``result``
to a dict; the node's ``response_variables`` pick details out of it, like a tool's reply.

It runs in a separate, isolated Python process with a time limit, so a slow or broken script
cannot hang or crash the call. That process is NOT a security sandbox: it can do anything the
bot's user can. Fine for a POC where the flow's author runs the bot; production needs a real
sandbox before customers write code.
"""

from __future__ import annotations

import asyncio
import json
import sys

# Runs inside the child process: values on stdin, the result as JSON on the last line of stdout.
_RUNNER = ("import json, sys\n"
           "values = json.loads(sys.stdin.read())\n"
           "scope = {'values': values, 'result': {}}\n"
           "exec(compile(sys.argv[1], 'code node', 'exec'), scope)\n"
           "print(json.dumps(scope['result'], default=str))\n")


async def run_code(source: str, values: dict, timeout_ms: int) -> dict:
    """``result`` of the code, or ``{"error": ...}`` (never raises)."""
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-I", "-c", _RUNNER, source,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    except OSError as e:
        return {"error": f"could not start: {e}"}
    try:
        out, err = await asyncio.wait_for(proc.communicate(json.dumps(values).encode()), timeout_ms / 1000)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return {"error": f"took longer than {timeout_ms} ms"}
    if proc.returncode != 0:
        return {"error": (err.decode().strip().splitlines() or ["failed"])[-1]}
    try:
        result = json.loads(out.decode().strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return {"error": "the code did not leave a result"}
    return result if isinstance(result, dict) else {"error": "result must be a dict"}
