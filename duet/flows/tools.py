"""Webhook tools: the flow's ``tools`` entries, called over HTTP.

A function node calls its tool with ``args`` (``{{variable}}`` filled from the call's
values); a conversation node's model calls a tool with its own JSON arguments. Either
way the JSON reply is kept as a tool result for the prompt, and ``response_variables``
copies values out of it (``"plan": "data.account.plan"``) into the flow's variables.
A failed call never breaks the turn: it becomes a result ``{"error": ...}`` and sets no variables, so a
function node's equation edges fail and its else edge is taken. When the request was sent but no answer came
back, the result also says ``"unknown": true``: it may have worked (``_unanswered``). Arguments holding a payment
card number never leave the engine (``card_number_in``): the call is refused as a failure.

Whoever edits an agent chooses its urls, and the request comes from this server, inside its network. So a tool
may call public addresses, and besides those only (``_check_target``):

* ``/path``, a route on this server (``local_url``), under DUET_TOOL_LOCAL_PATHS: the demo endpoints;
* a private or loopback host named in DUET_TOOL_PRIVATE_HOSTS.

Redirects are not followed, so an allowed address cannot send the request on to a refused one. Not covered: a
name that answers with a public address when checked and a private one when httpx looks it up a moment later
(DNS rebinding). Closing that means connecting to the checked address ourselves; until then the builder still
asks for its sign-in (auth.py), and other services on the private network need their own.
"""

from __future__ import annotations

import asyncio
import re
import socket
import time
from ipaddress import ip_address

import httpx
from loguru import logger

TEMPLATE = re.compile(r"\{\{\s*([a-z][a-z0-9_]*)\s*\}\}")
URL_RULE = "url must start with http://, https://, or / (a route on this Duet server)"


def valid_url(url) -> bool:
    url = str(url or "")
    return url.startswith(("http://", "https://")) or (url.startswith("/") and not url.startswith("//"))


def local_url(url: str) -> str:
    """A ``/path`` url on this server, over loopback (the server's sign-in lets loopback reach the demo paths)."""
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


MAY_BE_LEFT = re.compile(r"\boptional\b|\bleave\b[^.;]{0,20}\b(?:blank|empty|out)\b(?!\s+until)|\b(?:or|otherwise|else)\s+(?:blank|empty)\b", re.I)


def is_optional(description) -> bool:
    """Whether a tool's parameter may be left out: its description says "optional", or when to leave it blank. "The dog size if
    the pet is a dog, otherwise leave blank" was asked of a cat's owner for eleven turns (2027-01-01)."""
    return bool(MAY_BE_LEFT.search(str(description)))


def cannot_take(args, takes, needs) -> tuple[str, list[str]]:
    """Whether a tool can take the arguments a model wrote, the same for every kind of agent: (what is wrong with them,
    or "", and which it needs that are left out). ``takes``: the names it has. ``needs``: those it cannot do without."""
    if not isinstance(args, dict):
        return "the arguments were not a JSON object", []
    wrong = [f"it takes no '{k}'" for k in args if k not in takes]
    wrong += [f"'{k}' must be one plain value" for k, v in args.items() if isinstance(v, (dict, list))]
    return "; ".join(wrong), [k for k in needs if args.get(k) is None or not str(args[k]).strip()]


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


class Refused(Exception):
    """A url this server will not call."""


async def _check_target(tool: dict, settings) -> str:
    """The full url to call, once it is known to be somewhere a tool may go (module docstring)."""
    url = httpx.URL(local_url(tool["url"]))
    if tool["url"].startswith("/"):
        # httpx has resolved plain ".." by now; an encoded one is still in the decoded path.
        if not url.path.startswith(settings.tool_local_paths) or ".." in url.path:
            raise Refused(f"a tool may not call {url.path} on this server")
        return str(url)
    if url.host in settings.tool_private_hosts:
        return str(url)
    found = await asyncio.get_running_loop().getaddrinfo(url.host, url.port or 443, type=socket.SOCK_STREAM)
    for *_, (address, *_) in found:
        ip = ip_address(address)
        if not (getattr(ip, "ipv4_mapped", None) or ip).is_global:
            raise Refused(f"{url.host} is a private address, which a tool may call only when DUET_TOOL_PRIVATE_HOSTS lists it")
    return str(url)


# httpx errors raised before any of the request was sent: the tool certainly did nothing.
NOT_SENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ProxyError, httpx.UnsupportedProtocol,
            httpx.LocalProtocolError)
# A gateway's way of saying that the server behind it gave no (usable) answer.
GATEWAY_NO_ANSWER = (502, 504)


def _unanswered(exc: Exception) -> bool:
    """Whether a request failed in a way that leaves open if it worked: it was (or may have been) sent, and no
    readable answer came back. That is a timeout or lost connection while writing or reading, a gateway error for
    the same, and a 2xx whose body cannot be read. Any other status is the server's answer: it did not do it."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in GATEWAY_NO_ANSWER
    return isinstance(exc, (httpx.TransportError, httpx.DecodingError, ValueError)) and not isinstance(exc, NOT_SENT)


def log_details() -> bool:
    """Whether logs may hold what callers said and tools returned (DUET_LOG_TOOL_DATA)."""
    from duet.config import load_settings   # here, not at import: the engine runs without the server too
    return load_settings().tool_log_data


async def call_tool(tool: dict, args: dict):
    """One webhook call: the JSON reply exactly as sent (an object, a list...), or {"error": ...}, with
    "unknown": true when it may have worked all the same. Never raises. Kept as sent so a response path reads
    like the API's own docs ("0.name" for a list)."""
    from duet.config import load_settings   # here, not at import: the engine runs without the server too
    settings, t0, outcome = load_settings(), time.perf_counter(), "no answer"
    timeout_s = tool["timeout_ms"] / 1000
    try:
        async with asyncio.timeout(timeout_s):
            url = await _check_target(tool, settings)
    except Refused as exc:
        result, outcome = {"error": f"refused: {exc}"}, "refused"
    except Exception as exc:  # a malformed url, or a name that does not resolve
        result = _failure(exc)
    else:
        try:
            async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=False) as client:
                if tool["method"].upper() == "GET":
                    resp = await client.get(url, params=args, headers=tool["headers"])
                else:
                    resp = await client.request(tool["method"].upper(), url, json=args, headers=tool["headers"])
            outcome = f"{resp.status_code}, {len(resp.content)} bytes"
            resp.raise_for_status()
            result = resp.json() if resp.content else {}
        except Exception as exc:  # a tool failure is something the flow routes on, not a crash
            result = {**_failure(exc), **({"unknown": True} if _unanswered(exc) else {})}
    if failed(result) and outcome == "no answer":
        outcome = result["error"].split(":")[0]
    # What was sent and came back is the caller's business: names and sizes, unless a debug setting asks for more.
    data = f" {args} -> {str(result)[:200]}" if settings.tool_log_data else ""
    logger.info(f"[TOOL] {tool['id']}({', '.join(args)}: {len(str(args))} chars) -> {outcome} "
                f"({(time.perf_counter() - t0) * 1000:.0f} ms){data}")
    return result


def _failure(exc: Exception) -> dict:
    return {"error": f"{type(exc).__name__}: {exc}"[:300]}
