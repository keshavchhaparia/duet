"""A test case: one caller with one goal, and how the conversation is graded.

    {"id",                      lower_snake_case, unique in its set
     "title",                   one line, shown in the builder
     "kind",                    happy | edge | tool_failure | adversarial | channel | imported | manual
     "caller",                  the caller's goal and script, read by the simulated user
     "facts": {var: value},     the caller's details, given when asked
     "persona": "<id>" | "",    pin one persona; empty: the case runs with every persona the run picks
     "modes": [..],             voice | chat | screen; empty: every mode the run picks
     "start_values": {var: v},  what the call knows when it starts (a caller id, a CRM record)
     "tool_overrides": {tool: reply},  the reply that tool gives in this case, instead of its mock: drives an
                                error branch ({"error": "..."}, as a failed call returns) or an edge case
     "expect": {"outcome": node | "", "values": {var: value}, "max_turns"},   code truth, each part optional
     "criteria": {"success": [..], "watch_out_for": [..], "expected_flow": [node ids]},   judged
     "covers": [coverage item ids]}   what the generator aimed it at (see coverage.py); optional

``case_errors`` checks a case against its agent: every variable, node, tool and persona it names must
exist. ``case_warnings`` finds what would make a valid case grade unfairly: a criterion that requires the
agent to ask for something (callers volunteer details), an expected tool value its mock never gives, an
expected flow or ending the graph cannot reach. The agent file's own ``tests`` become cases with
``from_agent_tests``.
"""

from __future__ import annotations

import json
import re
from collections import deque

from duet.flows.flow_config import TERMINAL
from duet.flows.mocks import mock_spec
from duet.flows.harness.user import MODES

from .personas import user_fields

KINDS = ("happy", "branch", "values", "knowledge", "edge", "tool_failure", "adversarial", "channel", "imported",
         "manual", "recorded")
# A success criterion that requires the agent to ask: it fails when the caller gives the detail first.
# ("asks what other day works" is behaviour, not a detail the caller could have given, so it is not matched.)
ASKS_FOR = re.compile(r"^\W*(the\s+)?agent\s+(\w+\s+)?(collects\b|(asks|requests|prompts)\s+(the\s+caller\s+)?"
                      r"(for|to\s+(give|provide|share|state|spell))\b)(?!.*\b(or|unless|if)\b)", re.I)
ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def slug(text: str, fallback: str = "case") -> str:
    s = re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")[:48]
    if not s or not s[0].isalpha():
        s = f"{fallback}_{s}".strip("_")
    return s


def _str_list(xs) -> list[str]:
    return [str(x).strip() for x in (xs or []) if str(x).strip()] if isinstance(xs, list) else []


def _str_dict(d) -> dict:
    return {str(k): v if isinstance(v, (str, int, float, bool)) else str(v) for k, v in (d or {}).items()} \
        if isinstance(d, dict) else {}


def normalize_case(raw: dict) -> dict:
    """The case with every field present and only known fields kept. Never raises: what is wrong with it
    is ``case_errors``'s to say."""
    raw = raw if isinstance(raw, dict) else {}
    expect = raw.get("expect") if isinstance(raw.get("expect"), dict) else {}
    criteria = raw.get("criteria") if isinstance(raw.get("criteria"), dict) else {}
    title = str(raw.get("title") or raw.get("id") or "").strip()
    out = {
        "id": str(raw.get("id") or slug(title)),
        "title": title,
        "kind": raw.get("kind") if raw.get("kind") in KINDS else "manual",
        "caller": str(raw.get("caller") or "").strip(),
        "facts": _str_dict(raw.get("facts")),
        "persona": str(raw.get("persona") or ""),
        "modes": [m for m in _str_list(raw.get("modes"))],
        "start_values": _str_dict(raw.get("start_values")),
        "tool_overrides": dict(raw.get("tool_overrides") or {}) if isinstance(raw.get("tool_overrides"), dict) else {},
        "expect": {"outcome": str(expect.get("outcome") or ""), "values": _str_dict(expect.get("values"))},
        "criteria": {"success": _str_list(criteria.get("success")),
                     "watch_out_for": _str_list(criteria.get("watch_out_for")),
                     "expected_flow": _str_list(criteria.get("expected_flow"))},
        "covers": _str_list(raw.get("covers")),
    }
    if isinstance(expect.get("max_turns"), int) and expect["max_turns"] > 0:
        out["expect"]["max_turns"] = expect["max_turns"]
    return out


def case_errors(case: dict, agent: dict, persona_ids: set[str] | None = None) -> list[str]:
    """Everything in a case its agent cannot honour. ``agent`` is a loaded flow (defaults filled in)."""
    errors: list[str] = []
    variables = {v["id"]: v for v in agent["variables"]}
    nodes = {n["id"]: n for n in agent["nodes"]}
    tools = {t["id"] for t in agent["tools"]}
    endings = {nid for nid, n in nodes.items() if n["type"] in TERMINAL}
    if not ID_RE.match(case["id"]):
        errors.append("the id must be lower_snake_case")
    if not case["title"]:
        errors.append("it needs a title")
    if not case["caller"]:
        errors.append("it needs the caller's goal or script")
    for where, values in (("facts", case["facts"]), ("start values", case["start_values"]),
                          ("expected values", case["expect"]["values"])):
        for k, v in values.items():
            if k not in variables:
                errors.append(f"{where}: no variable '{k}'")
            elif where != "facts" and variables[k]["type"] == "enum" and str(v) not in variables[k]["options"]:
                errors.append(f"{where}: '{v}' is not one of {k}'s options ({', '.join(variables[k]['options'])})")
    for t in case["tool_overrides"]:
        if t not in tools:
            errors.append(f"tool overrides: no tool '{t}'")
    outcome = case["expect"]["outcome"]
    if outcome and outcome not in endings:
        errors.append(f"expected outcome '{outcome}' is not a transfer or end node")
    for nid in case["criteria"]["expected_flow"]:
        if nid not in nodes:
            errors.append(f"expected flow: no node '{nid}'")
    for m in case["modes"]:
        if m not in MODES:
            errors.append(f"mode '{m}' is not one of {', '.join(MODES)}")
        elif m == "screen" and not ("voice" in agent["channels"] and agent["screen"]):
            errors.append("mode 'screen' needs the voice channel and a screen")
        elif m != "screen" and m not in agent["channels"]:
            errors.append(f"the agent does not run in {m}")
    if case["persona"] and persona_ids is not None and case["persona"] not in persona_ids:
        errors.append(f"no persona '{case['persona']}'")
    if not (outcome or case["expect"]["values"] or any(case["criteria"].values())):
        errors.append("it grades nothing: give an expected outcome, values or criteria")
    return errors


def failed_call_goes_to(node: dict) -> str | None:
    """Where a function node goes when its call fails, in the engine's order: its failure edge, or else (none
    set) its else edge."""
    for key in ("failure_edge", "else_edge"):
        if node.get(key) and node[key].get("to"):
            return node[key]["to"]
    return None


def _next(node: dict) -> list[str]:
    return [e["to"] for e in node.get("edges", [])] + [node[k]["to"] for k in ("else_edge", "always_edge", "failure_edge")
                                                       if node.get(k) and node[k].get("to")]


def _between(agent: dict, a: str, b: str) -> list[str]:
    """The shortest way from ``a`` to ``b`` (both included), any branch taken; [a, b] when there is none (a
    global step is entered from anywhere)."""
    nodes = {n["id"]: n for n in agent["nodes"]}
    back, queue = {a: None}, deque([a])
    while queue and b not in back:
        cur = queue.popleft()
        for to in _next(nodes.get(cur, {})):
            if to not in back:
                back[to] = cur
                queue.append(to)
    if b not in back:
        return [a, b]
    out = [b]
    while out[-1] != a:
        out.append(back[out[-1]])
    return out[::-1]


def _reachable(agent: dict, start: str) -> set[str]:
    """Nodes a conversation can get to from ``start``, any branch taken; global nodes from anywhere."""
    nodes = {n["id"]: n for n in agent["nodes"]}
    seen = {start} | {nid for nid, n in nodes.items() if n.get("global")}
    queue = deque(seen)
    while queue:
        n = nodes.get(queue.popleft())
        if not n:
            continue
        for to in _next(n):
            if to not in seen:
                seen.add(to)
                queue.append(to)
    return seen


def _tool_values(tool: dict) -> str:
    """Everything the tool's mock can reply, as lower-case text, to look an expected value up in."""
    spec = mock_spec(tool)
    return json.dumps(spec).lower() if spec is not None else ""


def unheld_values(case: dict, agent: dict) -> list[str]:
    """Expected values no step on the expected flow collects, no tool on it sets, no website event sets and the
    call does not start with: the code check on them fails however well the agent does. Empty when the case
    names no flow."""
    nodes = {n["id"]: n for n in agent["nodes"]}
    flow = [n for n in case["criteria"]["expected_flow"] if n in nodes]
    if not flow:
        return []
    # Expected flow names key steps, not every one: the steps between them are the shortest way there.
    walk = [agent["start_node_id"]] + flow
    on_way = [nodes[n] for a, b in zip(walk, walk[1:]) for n in _between(agent, a, b) if n in nodes]
    tools = {t["id"]: t for t in agent["tools"]}
    held = ({v for n in on_way for v in n.get("collects", [])}
            | {v for n in on_way for t in (n.get("tool"), *(n.get("tools") or []))   # run by the step, or by its model
               for v in (tools.get(t, {}).get("response_variables") or {})}
            | set(case["start_values"])
            | {v for e in agent.get("events") or [] for v in e.get("sets", {})})   # the caller can do it on the site
    return [var for var in case["expect"]["values"] if var not in held]


def case_warnings(case: dict, agent: dict) -> list[str]:
    """What would make a valid case grade unfairly. Warnings do not block saving; the generator's critic
    is asked to fix them, and the builder shows the rest."""
    warnings: list[str] = []
    nodes = {n["id"]: n for n in agent["nodes"]}
    for c in case["criteria"]["success"]:
        if ASKS_FOR.search(c):
            warnings.append(f"success criterion requires the agent to ask, which fails when the caller gives it "
                            f"first: \"{c}\" (say what the agent must have, e.g. \"has the name before booking\")")
    producers = {var: t for t in agent["tools"] for var in (t.get("response_variables") or {})}
    for var, value in case["expect"]["values"].items():
        tool = producers.get(var)
        if tool and tool["id"] not in case["tool_overrides"]:
            mocked = _tool_values(tool)
            if mocked and str(value).lower() not in mocked:
                warnings.append(f"expected {var} '{value}' is not a value the mock of {tool['id']} gives")
    flow = [n for n in case["criteria"]["expected_flow"] if n in nodes]
    for var in unheld_values(case, agent):
        warnings.append(f"expected {var} is never collected or set on the expected flow, so the agent cannot "
                        "hold it at the end (drop it, or add the step that collects it)")
    for a, b in zip(flow, flow[1:]):
        if b not in _reachable(agent, a):
            warnings.append(f"expected flow goes from {a} to {b}, which the flow cannot do")
    outcome = case["expect"]["outcome"]
    if outcome in nodes and outcome not in _reachable(agent, agent["start_node_id"]):
        warnings.append(f"no conversation can reach the expected outcome {outcome}")
    if outcome and flow and nodes[flow[-1]]["type"] in TERMINAL and flow[-1] != outcome:
        warnings.append(f"the expected flow ends at {flow[-1]} but the expected outcome is {outcome}")
    return warnings


def set_errors(cases: list[dict], agent: dict, persona_ids: set[str] | None = None) -> list[str]:
    """Every case's errors, prefixed with its id, plus duplicate ids."""
    errors, seen = [], set()
    for c in cases:
        if c["id"] in seen:
            errors.append(f"case {c['id']}: the id is used twice")
        seen.add(c["id"])
        errors += [f"case {c['id']}: {e}" for e in case_errors(c, agent, persona_ids)]
    return errors


def from_agent_tests(agent: dict) -> list[dict]:
    """The agent file's ``tests`` as cases: script, facts and expectations as they are, graded by code."""
    out = []
    for t in agent.get("tests", []):
        persona = t.get("persona") if isinstance(t.get("persona"), str) else ""
        out.append(normalize_case({"id": t["id"], "title": t["id"].replace("_", " ").capitalize(), "kind": "imported",
                                   "caller": t.get("caller", ""), "facts": t.get("facts", {}), "persona": persona,
                                   "expect": t.get("expect", {})}))
    return out


def harness_test(case: dict, persona: dict | None) -> dict:
    """The case in the shape the harness's simulated user and code checks read."""
    return {"id": case["id"], "caller": case["caller"], "facts": case["facts"],
            "expect": case["expect"], **user_fields(persona or {})}
