"""Settings and the OpenAI client for the flow engine: only what the engine and its simulator use."""

from __future__ import annotations

import json
import os
import time

from openai import AsyncOpenAI


def env(name: str, default: str) -> str:
    return os.environ.get(name, default)


JUDGE_MODEL = env("FF_JUDGE_MODEL", "gpt-5.4")

_client: AsyncOpenAI | None = None


def client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(max_retries=4, timeout=60)
    return _client


def reasoning_kwargs(model: str, effort: str = "none") -> dict:
    """gpt-5.x and later take reasoning_effort; gpt-4.x does not."""
    if model.startswith("gpt-4"):
        return {}
    return {"reasoning_effort": effort}


async def chat_json(model: str, system: str, user: str, effort: str = "none") -> dict:
    resp = await client().chat.completions.create(
        model=model, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format={"type": "json_object"}, **reasoning_kwargs(model, effort))
    return json.loads(resp.choices[0].message.content)


def now_ms() -> float:
    return time.perf_counter() * 1000
