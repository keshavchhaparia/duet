"""Run Duet for the Pilot study: python experiments/pilot-study/serve.py <state dir>

Two things are added from outside, and nothing in Duet, Pilot, the engine or the suite is changed:

- the knowledge stand-in (knowledge_standin.py) answers every request aimed at DUET_QUARRY_URL, in process;
- a usage meter appends one line per OpenAI response to <state dir>/usage.jsonl: {t, model, input, cached,
  output}. It reads the usage block OpenAI already returns (a plain reply's body, or the final event of a
  streamed one), so cost can be counted without touching the code under study.

The server's own settings (port, database, Pilot's folder) come from the environment as usual; the caller
sets DUET_FLOWS_DB_PATH and DUET_FLOWS_ASSISTANT_DIR inside the state dir.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))   # the Duet checkout

from knowledge_standin import make_app  # noqa: E402

STATE = Path(sys.argv[1]).resolve()
STATE.mkdir(parents=True, exist_ok=True)
FAKE = "http://fake-quarry"
OPENAI_HOST = "api.openai.com"
standin = make_app(STATE / "knowledge.json")
usage_log = (STATE / "usage.jsonl").open("a", buffering=1)


def record(payload: dict) -> None:
    """One usage line from a reply body or a stream event, if it carries usage."""
    body = payload.get("response") if isinstance(payload.get("response"), dict) else payload
    usage = body.get("usage") if isinstance(body, dict) else None
    if not isinstance(usage, dict):
        return
    inp = usage.get("input_tokens", usage.get("prompt_tokens")) or 0
    out = usage.get("output_tokens", usage.get("completion_tokens")) or 0
    details = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
    usage_log.write(json.dumps({"t": round(time.time(), 1), "model": body.get("model", ""), "input": inp,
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


_init = httpx.AsyncClient.__init__


def _patched_init(self, *args, **kwargs):
    if str(kwargs.get("base_url", "")).startswith(FAKE):
        kwargs["transport"] = httpx.ASGITransport(app=standin)
    _init(self, *args, **kwargs)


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


httpx.AsyncClient.__init__ = _patched_init
meter(httpx)
try:   # the OpenAI SDK sends through its own copy of httpx
    import httpx2
    meter(httpx2)
except ImportError:
    pass

# duet/server.py loads .env with override=True; the variables set for this run must win.
import dotenv  # noqa: E402

_load = dotenv.load_dotenv
dotenv.load_dotenv = lambda *a, **k: _load(*a, **{**k, "override": False})

import runpy  # noqa: E402

sys.argv = ["duet.server"]
runpy.run_module("duet.server", run_name="__main__")
