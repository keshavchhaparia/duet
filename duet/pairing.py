"""Short codes the agent reads out so a companion page can join a call.

A code is digits only (easy to say and type), belongs to one call, expires,
and is burned on first use. Issuing a new code for a call cancels its old one.
Wrong guesses are counted per client address so the small code space can't be
brute-forced.
"""

from __future__ import annotations

import secrets
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Callable


@dataclass
class _Issued:
    call_id: str
    expires_at: float


class JoinRefused(Exception):
    """The code is wrong, expired, used, or the client is rate limited."""


class PairingCodes:
    def __init__(self, *, length: int, ttl_s: int, max_failures: int, failure_window_s: int,
                 clock: Callable[[], float] = time.monotonic):
        self._length = length
        self._ttl_s = ttl_s
        self._max_failures = max_failures
        self._window_s = failure_window_s
        self._clock = clock
        self._codes: dict[str, _Issued] = {}
        self._by_call: dict[str, str] = {}
        self._failures: dict[str, deque[float]] = defaultdict(deque)

    def issue(self, call_id: str) -> str:
        self.revoke(call_id)
        self._drop_expired()
        while True:
            code = "".join(secrets.choice("0123456789") for _ in range(self._length))
            if code not in self._codes:
                break
        self._codes[code] = _Issued(call_id, self._clock() + self._ttl_s)
        self._by_call[call_id] = code
        return code

    def redeem(self, code: str, client: str) -> str:
        """Return the call id for a valid code and burn it. Raise ``JoinRefused`` otherwise."""
        if self._rate_limited(client):
            raise JoinRefused("too many attempts, wait a few minutes")
        issued = self._codes.get(code.strip())
        if issued is None or issued.expires_at < self._clock():
            self._failures[client].append(self._clock())
            raise JoinRefused("that code didn't work, check it with the agent")
        self.revoke(issued.call_id)
        return issued.call_id

    def revoke(self, call_id: str) -> None:
        code = self._by_call.pop(call_id, None)
        if code:
            self._codes.pop(code, None)

    def _rate_limited(self, client: str) -> bool:
        attempts = self._failures[client]
        while attempts and attempts[0] < self._clock() - self._window_s:
            attempts.popleft()
        return len(attempts) >= self._max_failures

    def _drop_expired(self) -> None:
        now = self._clock()
        for code, issued in list(self._codes.items()):
            if issued.expires_at < now:
                self.revoke(issued.call_id)


def join_link(join_url: str, code: str) -> str:
    """The page link that joins in one tap. The code rides in the fragment, which browsers never
    send to the server, so it stays out of access logs; it is the same single-use code."""
    return f"{join_url}#code={code}"


def spoken_url(url: str) -> str:
    """'http://localhost:7870/join' -> 'localhost colon 7 8 7 0 slash join'.

    Models shorten links they are asked to "say plainly"; spelling the
    separators out keeps the port and path in what the user hears.
    """
    rest = url.split("://", 1)[-1]
    out = rest.replace(":", " colon ").replace("/", " slash ").replace(".", " dot ")
    return " ".join(" ".join(word) if word.isdigit() else word for word in out.split())


def spoken_digits(code: str) -> str:
    """'482193' -> '4 8 2, 1 9 3': grouped so TTS reads it slowly and clearly."""
    mid = len(code) // 2
    return f"{' '.join(code[:mid])}, {' '.join(code[mid:])}"
