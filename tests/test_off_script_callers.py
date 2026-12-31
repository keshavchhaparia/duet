"""The callers under experiments/off_script name steps, tools and details that their agents have: a typo there reads as a call that went wrong."""

import json
from pathlib import Path

import pytest

from experiments.off_script.agents import load

SETS = [p for p in sorted((Path(__file__).parents[1] / "experiments/off_script").glob("*.json"))]


@pytest.mark.parametrize("path", SETS, ids=lambda p: p.stem)
def test_what_is_expected_of_a_call_can_happen(path):
    cases = json.loads(path.read_text())
    assert len({c["id"] for c in cases}) == len(cases)
    for case in cases:
        agent = load(case["agent"])
        steps, tools = {n["id"] for n in agent["nodes"]}, {t["id"]: t["parameters"] for t in agent["tools"]}
        named = [*(case.get("visit") or []), *(case.get("avoid") or []), *(case.get("ends") or [])]
        assert not [s for s in named if s and s not in steps], case["id"]
        assert not [t for t in [*(case.get("sent") or {}), *(case.get("never_sent") or [])] if t not in tools], case["id"]
        assert not [(t, a) for t, args in (case.get("sent") or {}).items() for a in args if a not in tools[t]], case["id"]
