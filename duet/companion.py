"""The companion page's link to a live call.

``CompanionHub`` fans server events out to every open page socket for one call
and remembers them, so a page that joins mid-call (or reloads) sees the
conversation so far. Streaming events (``agent``, ``show``) are stored once,
in their latest state, keyed by their id.

Events sent to the page (all JSON):

The page is not a transcript of the call. Spoken turns stay on the call;
the page gets what the user did there and the agent's answers to it.

* ``user``     {via: text|choice|photo, text, photo_id?}
* ``agent``    {reply_id, text, done}         the agent's answer to a page turn
* ``show``     {reply_id, block_id, content, done}   a card on the page
* ``image``    {image_id, url, caption}       an image the agent sent
* ``call_ended``
"""

from __future__ import annotations

import asyncio
from typing import Any, Protocol

from loguru import logger


class PageSocket(Protocol):
    async def send_json(self, data: Any) -> None: ...


class CompanionHub:
    def __init__(self) -> None:
        self._sockets: set[PageSocket] = set()
        self._history: list[dict] = []
        self._index: dict[tuple, int] = {}  # (type, ids...) -> position in history
        self._lock = asyncio.Lock()

    @property
    def connected(self) -> bool:
        return bool(self._sockets)

    @property
    def history(self) -> list[dict]:
        return list(self._history)

    async def attach(self, socket: PageSocket) -> None:
        async with self._lock:
            self._sockets.add(socket)
            await socket.send_json({"type": "history", "events": self._history})

    def detach(self, socket: PageSocket) -> None:
        self._sockets.discard(socket)

    async def send(self, event: dict) -> None:
        async with self._lock:
            self._remember(event)
            for socket in list(self._sockets):
                try:
                    await socket.send_json(event)
                except Exception as e:  # a closed tab must not break the call
                    logger.debug(f"[COMPANION] dropping socket: {e}")
                    self._sockets.discard(socket)

    def _remember(self, event: dict) -> None:
        key = _stream_key(event)
        if key is not None and key in self._index:
            self._history[self._index[key]] = event
            return
        if key is not None:
            self._index[key] = len(self._history)
        self._history.append(event)


def _stream_key(event: dict) -> tuple | None:
    if event.get("type") == "agent":
        return ("agent", event["reply_id"])
    if event.get("type") == "show":
        return ("show", event["reply_id"], event["block_id"])
    return None
