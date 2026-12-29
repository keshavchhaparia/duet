"""How the built-in question names what is about to be sent: "Shall I **book a table for 3 on Thursday at 8pm**?"

A tool that asks first, with no question of its own, was asked about by its id and arguments ("Book table: day Thursday,
people 3. Shall I go ahead?"). Clear on a page, odd in a call. So a model writes the phrase, once for each tool and set of
arguments, with ``{{name}}`` where each value goes. Code fills the values in, from what is about to be sent, so the
question cannot say one thing while the request says another.

It is written while the conversation starts (``prepare``) and kept as long as the server runs. A phrase that does not have
every argument exactly once is not used, and until there is one the question is made from the id and arguments.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable

from loguru import logger

from duet import logs

from .flow_config import llm_options
from .model import LOST_AFTER, PATIENCE_S, reply_client
from .tools import TEMPLATE, is_optional, log_details

WRITE = """Complete a question that a service asks a person before it does something for them: "Shall I ...?"
Write only what comes after "Shall I": one everyday spoken phrase that starts with a verb, such as
send the invoice to {{email}}
Say plainly what the action does, and add nothing that is not in its description. You are given blanks, such as {{email}},
each with what goes in it. Copy every blank exactly once, braces included, to where it sounds most natural: never write
what goes in it yourself. The person's own words are put there later, such as "Friday", "tomorrow", "12 June", "8pm" or
"3", so the words around a blank have to fit any of them: "for" before a day, or a day and time in one blank, and "at"
before a clock time. Do not start one part after another with "for": a person's name can take "under". A blank for a yes
or no is said as "urgent: {{urgent}}". No question mark, no quotes."""
TRIES = 2                   # a phrase that lost a blank is asked for once more, with what was wrong with it
MAX_CHARS = 300             # longer is not one spoken phrase

Key = tuple[str, str, tuple[tuple[str, str], ...]]
_written: dict[Key, str | None] = {}         # None: no usable one came, so nobody waits for it again
_writing: dict[Key, asyncio.Task] = {}


def _key(tool: dict, names: Iterable[str]) -> Key:
    """What a phrase was written from: a tool that is changed gets another one."""
    names = set(names)
    return tool["id"], tool["description"], tuple((n, d) for n, d in tool["parameters"].items() if n in names)


def phrase(tool: dict, names: Iterable[str]) -> str | None:
    """The phrase for this tool called with these arguments, when there is one."""
    return _written.get(_key(tool, names))


async def write(agent: dict, tool: dict, names: Iterable[str]) -> str | None:
    """The phrase, written now if it was not yet. Asked for twice at once, it is written once."""
    key = _key(tool, names)
    if key not in _written:
        if key not in _writing:
            _writing[key] = asyncio.create_task(_write(agent, key))
            _writing[key].add_done_callback(lambda _: _writing.pop(key, None))
        await asyncio.wait({_writing[key]})
    return _written.get(key)


def prepare(agent: dict) -> None:
    """Have the phrases of this agent written, without anyone waiting: with all of a tool's arguments, and with only
    those it cannot do without."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:        # made outside a server, by a script: written when it is first needed
        return
    for tool in agent["tools"]:
        if tool["ask_first"] and not tool["question"].strip():
            for names in {tuple(tool["parameters"]), tuple(p for p, d in tool["parameters"].items() if not is_optional(d))}:
                if not {_key(tool, names)} & (_written.keys() | _writing.keys()):
                    task = loop.create_task(write(agent, tool, names))
                    _started.add(task)
                    task.add_done_callback(_started.discard)


_started: set[asyncio.Task] = set()     # the loop keeps no hold of its own on a task


async def _write(agent: dict, key: Key) -> None:
    tool_id, description, parameters = key
    blanks = "\n".join("{{" + n + "}}" + f": {d}" for n, d in parameters) or "none"
    asked = [{"role": "user", "content": f"Action: {tool_id}\nDescription: {description}\nBlanks:\n{blanks}"}]
    model = agent["llm"]["model"]
    try:
        async with asyncio.timeout(LOST_AFTER * PATIENCE_S):
            for _ in range(TRIES):
                reply = await reply_client().responses.create(
                    model=model, instructions=WRITE, input=asked, **llm_options(agent, model))
                said = reply.output_text.strip().strip("\"'").rstrip(".?").strip()
                if _usable(said, [n for n, _ in parameters]):
                    _written[key] = said
                    return
                asked += [{"role": "assistant", "content": said or "(nothing)"},
                          {"role": "user", "content": "Not usable. Write it again as one line, with each of these exactly "
                                                      f"once and no other blank:\n{blanks}"}]
    except Exception as exc:
        logs.raised(f"[ASKING] writing the question of {tool_id}", exc, log_details())
        return
    _written[key] = None
    logger.warning(f"[ASKING] no usable phrase for {tool_id}; its question is made from its arguments")


def _usable(said: str, names: list[str]) -> bool:
    return bool(said) and "\n" not in said and len(said) <= MAX_CHARS and sorted(TEMPLATE.findall(said)) == sorted(names)
