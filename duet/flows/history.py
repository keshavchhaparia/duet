"""The conversation as the engine reads it, without Pipecat."""

from __future__ import annotations

from .graph_turn import CallRun


def text_of(content) -> str:
    """A message's text, whether it is a string or a list of content parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def photo_urls(content) -> list[str]:
    """The images in a Pipecat or OpenAI chat message's content parts, as their URLs (data URLs for a photo)."""
    if not isinstance(content, list):
        return []
    return [p["image_url"]["url"] for p in content
            if isinstance(p, dict) and p.get("type") == "image_url" and isinstance(p.get("image_url"), dict)]


OLD_PHOTO = "(An earlier photo was here. It is no longer attached; rely on what was said about it.)"


def history(messages: list, run: CallRun) -> list[dict]:
    """The caller and agent turns, each agent turn with its own notes back in front of it: a model that
    stops seeing its own notes stops writing them (seen in testing and on a live call).

    Content is always text. A turn that came with photos keeps them under ``images`` (data URLs) for the
    model request; only the latest ``photos_kept`` stay attached, older ones become a line saying so."""
    msgs = [{"role": m["role"], "content": text_of(m.get("content")), "images": list(m.get("images") or [])}
            for m in messages if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
    keep = run.state.flow["photos_kept"]
    for m in reversed(msgs):
        if m["images"]:
            kept = m["images"][-keep:] if keep > 0 else []
            keep -= len(kept)
            if len(kept) < len(m["images"]):
                m["content"] = f"{m['content']} {OLD_PHOTO}".strip()
            m["images"] = kept
    for m in msgs:
        if not m["images"]:
            del m["images"]
        if m["role"] == "assistant" and not m["content"].lstrip().startswith("["):
            m["content"] = f"{run.notes_for(m['content'])} {m['content']}"
    return msgs
