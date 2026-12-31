"""A second look at what the caller has just said, for the details the reply's notes leave out.

The model that writes the reply also picks its way through the flow, and in a long message it now and then misses a
detail: "anyway we're over in 02134" was answered with "what's your postcode?" (about 1 call in 16, 2026-12-31). Asked for
nothing but the details, a small model found every one of those, 8 times of 8, and also some that were not meant ("5518 is
not the code, I think"). So it decides nothing. It reads beside the reply, and when the reply is about to ask for a detail
it found, the model that writes the reply is asked once more, with that detail pointed out (Turn._decide).
"""

from __future__ import annotations

import asyncio
import json

from loguru import logger

from .common import env
from .model import Stream, close

MODEL = env("DUET_SECOND_LOOK_MODEL", "gpt-4.1-mini")              # empty turns it off
LEAST_WORDS = int(env("DUET_SECOND_LOOK_WORDS", "5"))              # a shorter message holds one thing, and is not missed
WAIT_S = float(env("DUET_SECOND_LOOK_WAIT_MS", "300")) / 1000      # how long a reply whose notes are in waits for it

ASK = """You read the last message of a caller and note every detail they gave in it.
The details:
{details}

Reply with JSON only: {{"detail": "value"}} for each detail the message states as the caller's own, in their words or as its description asks. Leave out what they did not say, what they are unsure of or take back, what is about someone or something else, and anything you would have to guess. {{}} when there is none."""


def start(stream: Stream, model: str, open_details: dict[str, dict], asked: str, said: str) -> asyncio.Task | None:
    """Begin reading, beside the reply. None when there is nothing to look for."""
    if not model or not open_details or len(said.split()) < LEAST_WORDS:
        return None
    details = "\n".join(f"- {vid}: {d['description']}" + (f" (one of: {', '.join(d['options'])})" if d.get("options") else "")
                        for vid, d in open_details.items())
    messages = [{"role": "assistant", "content": asked}] if asked else []
    return asyncio.ensure_future(_read(stream(ASK.format(details=details), [*messages, {"role": "user", "content": said}], model),
                                       set(open_details)))


async def _read(pieces, known: set[str]) -> dict[str, str]:
    try:
        text = "".join([p async for p in pieces])
        found = json.loads(text[text.index("{"):text.rindex("}") + 1])
        return {vid: str(value) for vid, value in found.items() if vid in known and str(value).strip() and value is not None}
    except Exception as exc:    # the reply does without it
        logger.warning(f"[SECOND LOOK] nothing read ({type(exc).__name__})")
        return {}
    finally:
        await close(pieces)


async def finish(reading: asyncio.Task | None, wait: float | None = None) -> dict[str, str] | None:
    """What it found; None when it is not ready in time. It reads on, for the next reply to use."""
    if reading is None:
        return {}
    done, _ = await asyncio.wait({reading}, timeout=WAIT_S if wait is None else wait)
    return reading.result() if done else None
