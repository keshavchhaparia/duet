"""Webhook tools: the flow's ``tools`` entries, called over HTTP.

A function node calls its tool with ``args`` (``{{variable}}`` filled from the call's
values); a conversation node's model calls a tool with its own JSON arguments. Either
way the JSON reply is kept as a tool result for the prompt, and ``response_variables``
copies values out of it (``"plan": "data.account.plan"``) into the flow's variables.
A url starting with ``/`` is this Duet server (``local_url``), so a tool can use its demo endpoints
(``/api/demo/...``) or any route it serves without naming a host. A failed call never breaks the turn: it becomes a result ``{"error": ...}`` and sets no
variables, so a function node's equation edges fail and its else edge is taken. Arguments holding
a payment card number never leave the engine (``card_number_in``): the call is refused the same way.
"""

from __future__ import annotations

import re
import time

import httpx
from loguru import logger

TEMPLATE = re.compile(r"\{\{\s*([a-z][a-z0-9_]*)\s*\}\}")
URL_RULE = "url must start with http://, https://, or / (a route on this Duet server)"


def valid_url(url) -> bool:
    url = str(url or "")
    return url.startswith(("http://", "https://")) or (url.startswith("/") and not url.startswith("//"))


def local_url(url: str) -> str:
    """A ``/path`` url on this server, over loopback (the server's sign-in lets loopback through)."""
    if not url.startswith("/"):
        return url
    from duet.config import load_settings   # here, not at import: the engine runs without the server too
    return f"http://127.0.0.1:{load_settings().port}{url}"


def render(text: str, values: dict) -> str:
    """Replace ``{{variable}}`` with the call's current value ('' if unset)."""
    return TEMPLATE.sub(lambda m: str(values.get(m.group(1)) or ""), text)


def fill(args: dict, values: dict) -> dict:
    """``render`` each string argument."""
    return {k: render(v, values) if isinstance(v, str) else v for k, v in args.items()}


def failed(result) -> bool:
    """Whether a tool call failed (call_tool's {"error": ...})."""
    return isinstance(result, dict) and "error" in result


def pick(data, path: str):
    """``a.b.0.c`` out of nested dicts and lists; None when any step is missing."""
    for part in path.split("."):
        if isinstance(data, list) and part.isdigit() and int(part) < len(data):
            data = data[int(part)]
        elif isinstance(data, dict) and part in data:
            data = data[part]
        else:
            return None
    return data


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch) * (2 if i % 2 else 1)
        total += d - 9 if d > 9 else d
    return total % 10 == 0


def is_card_number(value) -> bool:
    """13-19 digits (spaces and dashes ignored) passing the Luhn check."""
    compact = str(value).replace(" ", "").replace("-", "")
    return compact.isdigit() and 13 <= len(compact) <= 19 and _luhn_ok(compact)


def card_number_in(args: dict) -> bool:
    """Whether any argument looks like a payment card number. A caller read one out and the model passed
    it to two tools as a "serial number", right after refusing it aloud; no tool should ever receive one."""
    return any(is_card_number(v) for v in args.values())


def without_card_numbers(args: dict) -> dict:
    """The arguments as they may be recorded: a card number never reaches the history or the logs."""
    return {k: "(card number refused)" if is_card_number(v) else v for k, v in args.items()}


# A failed result (``failed``), so the flow routes as on any failed call; the text is what the model reads.
CARD_NUMBER_REFUSAL = {"error": "refused: that is a payment card number, which no tool may receive. Ask for "
                                "what the tool needs instead."}


async def call_tool(tool: dict, args: dict):
    """One webhook call: the JSON reply exactly as sent (an object, a list...), or {"error": ...}.
    Never raises. Kept as sent so a response path reads like the API's own docs ("0.name" for a list)."""
    t0 = time.perf_counter()
    try:
        url = local_url(tool["url"])
        async with httpx.AsyncClient(timeout=tool["timeout_ms"] / 1000) as client:
            if tool["method"].upper() == "GET":
                resp = await client.get(url, params=args, headers=tool["headers"])
            else:
                resp = await client.request(tool["method"].upper(), url, json=args, headers=tool["headers"])
        resp.raise_for_status()
        result = resp.json() if resp.content else {}
    except Exception as exc:  # a tool failure is something the flow routes on, not a crash
        result = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    logger.info(f"[TOOL] {tool['id']} {args} -> {str(result)[:200]} ({(time.perf_counter() - t0) * 1000:.0f} ms)")
    return result
