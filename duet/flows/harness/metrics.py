"""A run's numbers per mode, computed from its result rows alone, so a stored run can be summarised again
(and compared) without rerunning anything."""

from __future__ import annotations

from .user import MODES


def pct(xs: list, q: float) -> int | None:
    xs = sorted(x for x in xs if x is not None)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))]) if xs else None


def turn_kind(timing: dict) -> str:
    """What a reply had to do: its mode, plus any tool it ran and whether it needed a second model reply."""
    kind = timing.get("mode", "speak")
    if timing.get("tools"):
        kind += "+tool"
    if timing.get("model_calls", 0) > 1:
        kind += "+2nd_reply"
    return kind


def by_kind(rows: list[dict]) -> dict:
    """First text (ms from the start of the reply) per kind of reply, from the engine's own timings."""
    kinds: dict[str, list[dict]] = {}
    for r in rows:
        for t in r.get("timings", []):
            if t.get("mode") != "opening":
                kinds.setdefault(turn_kind(t), []).append(t)
    return {k: {"n": len(ts), "first_text_p50": pct([t.get("first_text_ms") for t in ts], 0.5),
                "first_text_p90": pct([t.get("first_text_ms") for t in ts], 0.9)}
            for k, ts in sorted(kinds.items())}


def mode_metrics(rows: list[dict]) -> dict:
    passed = sum(r["pass"] for r in rows)
    agent_turns = sum(r.get("agent_turns", 0) for r in rows)
    wrong = sum(r.get("channel_wrong", 0) for r in rows)
    lat = [x for r in rows for x in r.get("latency_ms", [])]
    by_test: dict[str, list[bool]] = {}
    for r in rows:
        by_test.setdefault(r["test"], []).append(r["pass"])
    return {"conversations": len(rows), "passed": passed, "pass_rate": round(passed / len(rows), 3) if rows else None,
            "errors": sum("error" in r for r in rows),
            "channel_wrong_turns": wrong, "agent_turns": agent_turns,
            "channel_mistake_rate": round(wrong / agent_turns, 3) if agent_turns else None,
            "components_shown": sum(r.get("components_shown", 0) for r in rows),
            "components_used": sum(r.get("components_used", 0) for r in rows),
            "first_text_p50_ms": pct(lat, 0.5), "first_text_p90_ms": pct(lat, 0.9),
            "redo_turns": sum(r.get("redo_turns", 0) for r in rows),
            "by_test": {k: f"{sum(v)}/{len(v)}" for k, v in by_test.items()},
            "by_kind": by_kind(rows)}


def summarize(rows: list[dict]) -> dict[str, dict]:
    """{mode: metrics}, in the usual mode order."""
    return {m: mode_metrics([r for r in rows if r["mode"] == m]) for m in MODES if any(r["mode"] == m for r in rows)}
