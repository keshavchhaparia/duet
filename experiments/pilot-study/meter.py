"""The Pilot study's usage meter: one line per OpenAI reply to <state dir>/usage.jsonl, {t, model, input, cached,
output}, read from the usage block OpenAI already returns (a reply's body, or the final event of a stream).
Used by serve.py (Pilot and the agents it builds) and score.py (the held-out runs), so the study's cost
counts both."""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx

OPENAI_HOST = "api.openai.com"
_log = None


def record(payload: dict) -> None:
    """One usage line from a reply body or a stream event, if it carries usage."""
    body = payload.get("response") if isinstance(payload.get("response"), dict) else payload
    usage = body.get("usage") if isinstance(body, dict) else None
    if not isinstance(usage, dict):
        return
    inp = usage.get("input_tokens", usage.get("prompt_tokens")) or 0
    out = usage.get("output_tokens", usage.get("completion_tokens")) or 0
    details = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
    _log.write(json.dumps({"t": round(time.time(), 1), "model": body.get("model", ""), "input": inp,
                                "cached": details.get("cached_tokens") or 0, "output": out}) + "\n")


def scan(text: str) -> None:
    for line in text.splitlines():
        if line.startswith("data:") and '"usage"' in line:
            try:
                record(json.loads(line[5:].strip()))
            except ValueError:
                pass


class MeteredStream:
    """Passes a streamed reply through unchanged, reading the usage from its events on the way. Mixed into
    the client library's own stream class (``meter``), which its responses insist on."""

    def __init__(self, inner):
        self.inner, self.tail = inner, ""

    async def __aiter__(self):
        async for chunk in self.inner:
            text = self.tail + chunk.decode(errors="ignore")
            cut = text.rfind("\n")
            scan(text[:cut + 1])
            self.tail = text[cut + 1:]
            yield chunk
        scan(self.tail)

    async def aclose(self):
        await self.inner.aclose()


def meter(module) -> None:
    """Read the usage of every OpenAI reply that this httpx-like module's async client sends."""
    client_class = module.AsyncClient
    send = client_class.send
    stream_class = type("Metered", (MeteredStream, module.AsyncByteStream), {})

    async def metered_send(self, request, *args, **kwargs):
        response = await send(self, request, *args, **kwargs)
        if request.url.host == OPENAI_HOST:
            if kwargs.get("stream"):
                response.stream = stream_class(response.stream)
            else:
                try:
                    record(json.loads(response.content))
                except Exception:   # an unread or non-JSON body: nothing to count
                    pass
        return response

    client_class.send = metered_send


def install(state: Path) -> None:
    """Meter every OpenAI reply this process receives, appending to state/usage.jsonl."""
    global _log
    _log = (state / "usage.jsonl").open("a", buffering=1)
    meter(httpx)
    try:   # the OpenAI SDK sends through its own copy of httpx
        import httpx2
        meter(httpx2)
    except ImportError:
        pass
