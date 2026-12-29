"""What the logs may hold. loguru's own handler prints the value of every variable in a traceback, so one broken tool
would write a caller's name into the log. The programs people run (the server, the harness) call ``configure`` first."""

import os
import sys
import traceback

from loguru import logger


def configure(values: bool) -> None:
    """Replace loguru's own handler with one that shows variables' values only when ``values`` (DUET_LOG_TOOL_DATA).
    Handlers added by anyone else are left alone, and a second call changes nothing."""
    try:
        logger.remove(0)
    except ValueError:      # already replaced
        return
    logger.add(sys.stderr, level=os.getenv("LOGURU_LEVEL", "DEBUG"), diagnose=values)


def error_text(exc: Exception, values: bool) -> str:
    """The kind of error, and its message only with ``values``: it may quote the caller ("no such person: ...")."""
    return f"{type(exc).__name__}: {exc}" if values else type(exc).__name__


def raised(what: str, exc: Exception, values: bool) -> None:
    """Log that ``what`` raised: without ``values`` only the kind of error and the lines of code it came through."""
    if values:
        logger.opt(exception=exc).error(f"{what} raised")
    else:
        logger.error(f"{what} raised {error_text(exc, values)}\n{''.join(traceback.format_tb(exc.__traceback__)).rstrip()}")
