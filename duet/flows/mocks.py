"""Canned tool replies for simulations and demos: a tool's own
``mock``, or mocks/<name>.json for a ".../api/mock/<name>" url. The first case whose ``when`` values appear in the
arguments wins, else ``default``. A tool with neither is called for real."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from .tools import call_tool, render

MOCKS_DIR = Path(os.getenv("FF_MOCKS_DIR", Path(__file__).resolve().parents[2] / "experiments" / "flows" / "mocks"))


def mock_spec(tool: dict):
    spec = tool.get("mock")
    if spec is None and "/api/mock/" in tool["url"]:
        path = MOCKS_DIR / f"{tool['url'].rsplit('/', 1)[-1]}.json"
        spec = json.loads(path.read_text()) if path.exists() else None
    return spec


async def mock_tool(tool: dict, args: dict):
    spec = mock_spec(tool)
    if spec is None:
        return await call_tool(tool, args)
    if not isinstance(spec, dict) or "default" not in spec:
        return spec
    await asyncio.sleep(spec.get("delay_ms", 0) / 1000)
    for case in spec.get("cases", []):
        if all(str(v).lower() in str(args.get(k, "")).lower() for k, v in case["when"].items()):
            return _with(case["reply"], args)
    return _with(spec["default"], args)


def _with(reply, args: dict):
    """A canned reply with each ``{{argument}}`` in it as it was sent. An engineer booked for Friday was confirmed for
    tomorrow, the one day written in the reply (2027-01-01)."""
    if isinstance(reply, dict):
        return {k: _with(v, args) for k, v in reply.items()}
    if isinstance(reply, list):
        return [_with(v, args) for v in reply]
    return render(reply, args) if isinstance(reply, str) else reply
