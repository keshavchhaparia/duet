"""Optional HTTP basic auth for a server on the public internet (DUET_BASIC_AUTH="user:password").

The builder and the demo have no accounts. Run locally they need none; deployed, anyone who found
the URL could edit agents and start calls on our API keys. One shared password is enough for
a temporary demo. The browser asks once and sends it with every request, the companion page's
and the demo's WebSockets included. Requests from this machine itself (a flow tool calling
/api/demo/...) are let through.
"""
from __future__ import annotations

import base64
import secrets

LOOPBACK = ("127.0.0.1", "::1")


class BasicAuth:
    def __init__(self, app, credentials: str):
        self.app = app
        self._expected = (b"Basic " + base64.b64encode(credentials.encode())) if credentials else None

    async def __call__(self, scope, receive, send):
        if self._allowed(scope):
            await self.app(scope, receive, send)
        elif scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 4401})
        else:
            await send({"type": "http.response.start", "status": 401,
                        "headers": [(b"www-authenticate", b'Basic realm="Duet"'), (b"content-type", b"text/plain")]})
            await send({"type": "http.response.body", "body": b"Sign in to use this Duet server."})

    def _allowed(self, scope) -> bool:
        if self._expected is None or scope["type"] not in ("http", "websocket"):
            return True
        if (scope.get("client") or ("",))[0] in LOOPBACK:
            return True
        given = dict(scope.get("headers") or []).get(b"authorization", b"")
        return secrets.compare_digest(given, self._expected)
