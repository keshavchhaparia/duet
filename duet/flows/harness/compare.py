"""Two runs side by side: each mode's numbers with their change, and every test whose pass rate moved
(a flip: "fixed" when run B passes it more often, "broke" when less)."""

from __future__ import annotations

from .metrics import summarize
from .store import StoredRun

COMPARED = ("pass_rate", "channel_mistake_rate", "components_shown", "components_used",
            "first_text_p50_ms", "first_text_p90_ms", "redo_turns", "errors")


def _rates(rows: list[dict]) -> dict[tuple[str, str], tuple[int, int]]:
    out: dict[tuple[str, str], list[int]] = {}
    for r in rows:
        cell = out.setdefault((r["mode"], r["test"]), [0, 0])
        cell[0] += bool(r["pass"])
        cell[1] += 1
    return {k: (p, n) for k, (p, n) in out.items()}


def compare(a: StoredRun, b: StoredRun) -> dict:
    ma, mb = summarize(a.rows), summarize(b.rows)
    modes = {}
    for mode in [m for m in ma if m in mb]:
        modes[mode] = {}
        for key in COMPARED:
            va, vb = ma[mode].get(key), mb[mode].get(key)
            delta = round(vb - va, 3) if isinstance(va, (int, float)) and isinstance(vb, (int, float)) else None
            modes[mode][key] = {"a": va, "b": vb, "delta": delta}
    ra, rb = _rates(a.rows), _rates(b.rows)
    flips = []
    for key in sorted(set(ra) & set(rb)):
        (pa, na), (pb, nb) = ra[key], rb[key]
        if pa / na != pb / nb:
            flips.append({"mode": key[0], "test": key[1], "a": f"{pa}/{na}", "b": f"{pb}/{nb}",
                          "change": "fixed" if pb / nb > pa / na else "broke"})
    same = {k: a.meta.get(k) == b.meta.get(k) for k in ("agent_id", "agent_hash", "git_sha", "models")}
    return {"a": a.meta.get("run_id"), "b": b.meta.get("run_id"), "same": same, "modes": modes, "flips": flips,
            "only_in_a": [f"{m}/{t}" for m, t in sorted(set(ra) - set(rb))],
            "only_in_b": [f"{m}/{t}" for m, t in sorted(set(rb) - set(ra))]}


def format_compare(result: dict) -> str:
    lines = [f"A = {result['a']}", f"B = {result['b']}"]
    differs = [k for k, same in result["same"].items() if not same]
    if differs:
        lines.append("differs in: " + ", ".join(differs))
    for mode, metrics in result["modes"].items():
        lines.append(f"\n{mode}")
        for key, v in metrics.items():
            delta = "" if v["delta"] in (None, 0) else f"  ({'+' if v['delta'] > 0 else ''}{v['delta']})"
            lines.append(f"  {key:22s} {v['a']!s:>8} -> {v['b']!s:<8}{delta}")
    lines.append("\nflips" if result["flips"] else "\nno flips")
    for f in result["flips"]:
        lines.append(f"  {f['change']:5s} {f['mode']:6s} {f['test']:24s} {f['a']} -> {f['b']}")
    for side in ("only_in_a", "only_in_b"):
        if result[side]:
            lines.append(f"{side.replace('_', ' ')}: {', '.join(result[side])}")
    return "\n".join(lines)
