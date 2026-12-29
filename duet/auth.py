"""Optional HTTP basic auth for a server on the public internet (DUET_BASIC_AUTH="user:password").

The builder and the demo have no accounts. Run locally they need none; deployed, anyone who found
the URL could edit agents and start calls on our API keys. One shared password is enough for
a temporary demo. The browser asks once and sends it with every request, the companion page's
and the demo's WebSockets included. A flow tool calling /api/demo/... comes from this machine and has no
password, so those paths (``local_paths``, DUET_TOOL_LOCAL_PATHS) are open to it, and nothing else is: a tool's
url is written by whoever edits the agent, and must not reach the builder.
"""
from __future__ import annotations

import base64
import secrets

LOOPBACK = ("127.0.0.1", "::1")


class BasicAuth:
    def __init__(self, app, credentials: str, local_paths: tuple[str, ...] = ()):
        self.app, self._local_paths = app, local_paths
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
        if (scope.get("client") or ("",))[0] in LOOPBACK and scope["path"].startswith(self._local_paths):
            return True
        given = dict(scope.get("headers") or []).get(b"authorization", b"")
        return secrets.compare_digest(given, self._expected)
