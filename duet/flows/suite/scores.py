"""A run's scores, from its rows alone (so a stored run can be scored and compared again without rerunning):
overall, per mode, per persona, per set and per case, and two runs side by side.

Each group reports conversations, passed, pass rate, mean judged score (over rows that have one), errors,
failure-mode hits, and its failures by the judge's view of their cause (agent, caller, case): a run whose
failures are mostly "case" says the cases need work, not the agent. A case is ``flaky`` when the same
persona and mode passed on some runs and failed on others. A compare scores both runs over the (case, persona, mode) cells they share, so a
narrower rerun is not set against everything the wider run covered, and lists every shared cell whose
pass rate moved: "fixed" when run B passes it more often, "broke" when less. A conversation that errored
(a provider outage, say) is not a verdict on the agent: it counts under errors and in no flip.
"""

from __future__ import annotations

GROUPS = {"mode": "mode", "persona": "persona", "set": "set_id", "case": "case_key"}
COMPARED = ("pass_rate", "mean_score", "failure_hits", "errors")
CAUSES = ("agent", "caller", "case")


def case_key(row: dict) -> str:
    return f"{row.get('set_id', '')}/{row.get('case', '')}"


def group_scores(rows: list[dict]) -> dict:
    passed = sum(bool(r.get("pass")) for r in rows)
    scores = [r["score"] for r in rows if isinstance(r.get("score"), (int, float))]
    return {"conversations": len(rows), "passed": passed,
            "pass_rate": round(passed / len(rows), 3) if rows else None,
            "mean_score": round(sum(scores) / len(scores), 3) if scores else None,
            "errors": sum("error" in r for r in rows),
            "failure_hits": sum(len(r.get("failures") or []) for r in rows),
            "causes": {c: sum(r.get("cause") == c for r in rows if not r.get("pass")) for c in CAUSES}}


def _by(rows: list[dict], key: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        k = case_key(r) if key == "case_key" else str(r.get(key, ""))
        out.setdefault(k, []).append(r)
    return out


def summarize(rows: list[dict]) -> dict:
    """{overall, by_mode, by_persona, by_set, by_case}; by_case also names the case's title and set."""
    out = {"overall": group_scores(rows)}
    for name, key in GROUPS.items():
        out[f"by_{name}"] = {k: group_scores(v) for k, v in sorted(_by(rows, key).items())}
    cells = _cells(rows)
    for k, v in _by(rows, "case_key").items():
        flaky = any(0 < p < n for (case, _, _), (p, n) in cells.items() if case == k)
        out["by_case"][k].update({"title": v[0].get("title", ""), "set": v[0].get("set_name", ""),
                                  "kind": v[0].get("kind", ""), "flaky": flaky})
    return out


def _delta(a, b):
    return round(b - a, 3) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None


def _side(sa: dict, sb: dict) -> dict:
    return {k: {"a": sa.get(k), "b": sb.get(k), "delta": _delta(sa.get(k), sb.get(k))} for k in COMPARED}


def cell(row: dict) -> tuple[str, str, str]:
    return case_key(row), str(row.get("persona", "")), row["mode"]


def _cells(rows: list[dict]) -> dict[tuple[str, str, str], tuple[int, int]]:
    """(passed, played) per cell, over conversations that did not error."""
    cells: dict[tuple[str, str, str], list[int]] = {}
    for r in rows:
        c = cells.setdefault(cell(r), [0, 0])
        if "error" not in r:
            c[0] += bool(r.get("pass"))
            c[1] += 1
    return {k: (p, n) for k, (p, n) in cells.items()}


def compare(a: dict, b: dict) -> dict:
    """Two stored runs ({meta, rows}) side by side, over the cells both played."""
    ca, cb = _cells(a["rows"]), _cells(b["rows"])
    shared = set(ca) & set(cb)
    ra, rb = ([r for r in run["rows"] if cell(r) in shared] for run in (a, b))
    sa, sb = summarize(ra), summarize(rb)
    groups = {"overall": _side(sa["overall"], sb["overall"])}
    for name in ("mode", "persona", "set"):
        key = f"by_{name}"
        groups[key] = {k: _side(sa[key][k], sb[key][k]) for k in sa[key] if k in sb[key]}
    titles = {case_key(r): r.get("title", "") for r in a["rows"] + b["rows"]}
    flips = []
    for key in sorted(shared):
        (pa, na), (pb, nb) = ca[key], cb[key]
        if na and nb and pa / na != pb / nb:
            flips.append({"case": key[0], "title": titles.get(key[0], ""), "persona": key[1], "mode": key[2],
                          "a": f"{pa}/{na}", "b": f"{pb}/{nb}", "change": "fixed" if pb / nb > pa / na else "broke"})
    ma, mb = a["meta"], b["meta"]
    same = {k: ma.get(k) == mb.get(k) for k in ("agent_id", "agent_version", "agent_hash", "git_sha", "models")}
    return {"a": ma.get("run_id"), "b": mb.get("run_id"), "same": same, "groups": groups, "flips": flips,
            "conversations": {"a": len(ra), "b": len(rb)},
            "only_in_a": ["/".join(k) for k in sorted(set(ca) - set(cb))],
            "only_in_b": ["/".join(k) for k in sorted(set(cb) - set(ca))]}
