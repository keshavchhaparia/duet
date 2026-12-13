"""What is new in an AG-UI run (https://docs.ag-ui.com, spec 1.0), read the same way by every Duet endpoint
that a CopilotKit chat window talks to: the web chat (chat_api.py) and the builder's Talk drawer
(suite_api.py). Duet's server keeps each conversation, so a run carries one new thing at most:

    forwardedProps.a2uiAction.userAction   a tap or a submitted form on a drawn component (a2ui.py)
    the newest message, when it is the user's   what they typed
    neither                                 the page connecting: the opening, or the conversation so far
"""

from __future__ import annotations

from ag_ui.core import RunAgentInput


def props(run: RunAgentInput) -> dict:
    return run.forwarded_props if isinstance(run.forwarded_props, dict) else {}


def user_action(run: RunAgentInput) -> dict | None:
    """The A2UI user action the run carries, if any."""
    holder = props(run).get("a2uiAction")
    return holder.get("userAction") if isinstance(holder, dict) else None


def message_text(message) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return " ".join(getattr(part, "text", "") or "" for part in content)


def user_text(run: RunAgentInput) -> str | None:
    """What the person typed, when the run's newest message is theirs; None otherwise."""
    last = run.messages[-1] if run.messages else None
    return message_text(last).strip() if last is not None and last.role == "user" else None
