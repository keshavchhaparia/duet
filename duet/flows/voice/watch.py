"""What the engine is doing during a call, told as it happens: to the history, so the call can be looked at later, and to
the browser that made it, when that is the builder (its Talk drawer shows it live).

A browser is told only when it asks for it (``/api/offer?watch=1``, which the builder does). A caller on the /call page or
on a website never is: it holds what the tools were sent and what they answered.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from duet.flows.voice.brain import FlowBrain
from duet.flows.watched import watched


def watch(brain: FlowBrain, send: Callable[[dict], Awaitable[None]]) -> None:
    """From here on, ``send`` gets each event of this call too, after everything else that handles it."""
    deliver = brain.events.deliver

    async def both(event: dict) -> None:
        if deliver is not None:
            await deliver(event)
        if told := watched(event, brain.conv.state):
            await send(told)
    brain.events.deliver = both
