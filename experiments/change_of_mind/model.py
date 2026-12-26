"""One door to one local model. It refuses any address that is not this machine and any model the local server
would send elsewhere, so an arm can never reach a paid or remote service."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import AsyncIterator
from urllib.parse import urlsplit

import httpx

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


class NotLocal(RuntimeError):
    pass


def local_url(url: str) -> str:
    """``url`` when it is plain http to this machine, else NotLocal."""
    parts = urlsplit(url)
    if parts.scheme != "http" or parts.hostname not in LOCAL_HOSTS or parts.username:
        raise NotLocal(f"refusing {url!r}: only http to {', '.join(sorted(LOCAL_HOSTS))} is allowed")
    return url.rstrip("/")


@dataclass
class Settings:
    url: str = field(default_factory=lambda: os.getenv("COM_MODEL_URL", "http://127.0.0.1:11434"))
    model: str = field(default_factory=lambda: os.getenv("COM_MODEL", "llama3.1:8b"))
    context: int = field(default_factory=lambda: int(os.getenv("COM_CONTEXT", "8192")))
    temperature: float = field(default_factory=lambda: float(os.getenv("COM_TEMPERATURE", "0.3")))
    max_tokens: int = field(default_factory=lambda: int(os.getenv("COM_MAX_TOKENS", "300")))
    timeout_s: float = field(default_factory=lambda: float(os.getenv("COM_TIMEOUT_S", "120")))


class LocalModel:
    """Streams chat replies from Ollama and keeps one usage row per request.

    ``heard`` lets the designs in one block share replies: a request already sent word for word, with the same seed
    and settings, gets the reply it got. Two designs then differ only where they ask something different. A shared
    reply is marked ``reused``, because its time here says nothing."""

    def __init__(self, settings: Settings | None = None, seed: int = 1, transport: httpx.AsyncBaseTransport | None = None,
                 heard: dict | None = None):
        self.settings, self.seed = settings or Settings(), seed
        self.url = local_url(self.settings.url)
        # trust_env=False: a proxy set in the environment must not carry the request off this machine.
        self.client = httpx.AsyncClient(base_url=self.url, timeout=self.settings.timeout_s, trust_env=False, transport=transport,
                                        follow_redirects=False)
        self.requests: list[dict] = []
        self.heard = {} if heard is None else heard

    async def verify(self) -> dict:
        """The model's identity, after checking its weights are here and not behind the server's cloud."""
        r = await self.client.post("/api/show", json={"model": self.settings.model})
        r.raise_for_status()
        info = r.json()
        if info.get("remote_host") or info.get("remote_model") or "cloud" in self.settings.model:
            raise NotLocal(f"{self.settings.model} runs on {info.get('remote_host') or 'a cloud service'}, not here")
        tags = (await self.client.get("/api/tags")).json()["models"]
        row = next((m for m in tags if m["name"] == self.settings.model), {})
        if row.get("size", 0) < 50_000_000:
            raise NotLocal(f"{self.settings.model}: no local weights")
        return {"model": self.settings.model, "digest": row["digest"], "bytes": row["size"], **info["details"],
                "server": (await self.client.get("/api/version")).json()["version"]}

    async def chat(self, messages: list[dict], kind: str, tools: list[dict] | None = None, stop: list[str] | None = None) -> AsyncIterator[dict]:
        """Message pieces as Ollama sends them ({"content", "tool_calls"}). ``kind`` names the request in the log."""
        s, t0, first = self.settings, time.perf_counter(), None
        body = {"model": s.model, "messages": messages, "stream": True, "keep_alive": "10m",
                "options": {"num_ctx": s.context, "temperature": s.temperature, "seed": self.seed, "num_predict": s.max_tokens,
                            **({"stop": stop} if stop else {})}, **({"tools": tools} if tools else {})}
        key = json.dumps(body, sort_keys=True)
        if key in self.heard:
            pieces, was = self.heard[key]
            self.requests.append({**was, "kind": kind, "reused": True})
            for m in pieces:
                yield m
            return
        row, pieces = {"kind": kind}, []
        self.requests.append(row)
        try:
            async with self.client.stream("POST", "/api/chat", json=body) as resp:
                if resp.status_code != 200:
                    raise RuntimeError(f"model server answered {resp.status_code}: {(await resp.aread())[:200]!r}")
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        raise RuntimeError(f"model server: {data['error']}")
                    msg = data.get("message") or {}
                    if first is None and (msg.get("content") or msg.get("tool_calls")):
                        first = time.perf_counter() - t0
                    if data.get("done"):
                        row.update(prompt_tokens=data.get("prompt_eval_count", 0), output_tokens=data.get("eval_count", 0),
                                   stopped=data.get("done_reason"))
                        self.heard[key] = (pieces, row)
                    if msg.get("content") or msg.get("tool_calls"):
                        pieces.append(msg)
                        yield msg
        finally:
            row.update(first_ms=round((first or 0) * 1000), ms=round((time.perf_counter() - t0) * 1000))

    async def close(self) -> None:
        await self.client.aclose()
