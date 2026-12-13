"""The one model call the harness itself makes (the simulated user and both judges): messages in, a JSON
object out. Passed in as a function, so tests swap in a fake and no network is needed."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable

from duet.flows.common import client, reasoning_kwargs

# (model, messages, reasoning effort) -> the reply parsed as a JSON object
JsonModel = Callable[[str, list[dict], str], Awaitable[dict]]


async def openai_json(model: str, messages: list[dict], effort: str) -> dict:
    resp = await client().chat.completions.create(model=model, messages=messages,
                                                  response_format={"type": "json_object"},
                                                  **reasoning_kwargs(model, effort))
    return json.loads(resp.choices[0].message.content or "{}")
