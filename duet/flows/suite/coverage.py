"""What an agent can do, as a list of things to test, and which of them a set plans to reach or a run reached.

Items, each with a stable id:
    node:<id>             every step of the flow
    edge:<from>><to>      every way from one step to the next (a function node's else edge is its failure branch)
    fail:<node>           a function node whose tool fails (a case overrides the tool with an error)
    option:<var>=<value>  every option of a choice variable the flow collects
    fact:<kb>#<n>         every sentence of the agent's knowledge, as a caller might ask about it

A set's coverage is planned: each case's expected flow, outcome, facts, tool overrides and the items its
generator aimed it at (``covers``). A run's coverage is what happened: each conversation's path, values and
overrides. Knowledge facts are only planned: whether the agent used one cannot be told from the path.
"""

from __future__ import annotations

import re

from duet.flows.flow_config import TERMINAL

KINDS = ("node", "edge", "fail", "option", "fact")
SENTENCE = re.compile(r"(?<=[.!?])\s+")
MIN_FACT_CHARS = 12   # shorter pieces are headings or fragments, not something a caller asks about


def _edges(node: dict) -> list[tuple[str, str]]:
    """(to, when) for every way out of a node."""
    out = [(e["to"], e["condition"].get("text") or _rules(e["condition"].get("rules"))) for e in node.get("edges", [])]
    failed = node.get("failure_edge") if node.get("failure_edge") and node["failure_edge"].get("to") else None
    if node.get("else_edge") and node["else_edge"].get("to"):
        out.append((node["else_edge"]["to"], "the tool failed or nothing matched"
                    if node["type"] == "function" and not failed else "otherwise"))
    if node.get("always_edge") and node["always_edge"].get("to"):
        out.append((node["always_edge"]["to"], "always"))
    if failed:
        out.append((failed["to"], "the call failed"))
    return out


def _rules(rules) -> str:
    return " and ".join(" ".join(str(x) for x in r) for r in rules or [])


def knowledge_facts(agent: dict) -> list[dict]:
    """The agent's knowledge split into sentences: {id, kb, text}."""
    out = []
    for kb in agent["knowledge_bases"]:
        kid = kb.get("id") or re.sub(r"\W+", "_", kb.get("title", "kb").lower())
        pieces = [s.strip() for s in SENTENCE.split(kb.get("text", "")) if len(s.strip()) >= MIN_FACT_CHARS]
        out += [{"id": f"fact:{kid}#{i + 1}", "kb": kb.get("title", kid), "text": s} for i, s in enumerate(pieces)]
    return out


def items(agent: dict) -> list[dict]:
    """Every coverage item of the agent: {id, kind, label}, in flow order."""
    out = []
    collected = {v for n in agent["nodes"] for v in n.get("collects", [])}
    for n in agent["nodes"]:
        where = "global, " if n.get("global") else ""
        out.append({"id": f"node:{n['id']}", "kind": "node",
                    "label": f"{n.get('name') or n['id']} ({where}{n['type']})"})
    for n in agent["nodes"]:
        for to, when in _edges(n):
            out.append({"id": f"edge:{n['id']}>{to}", "kind": "edge", "label": f"{n['id']} to {to}: {when}"})
    for n in agent["nodes"]:
        if n["type"] == "function":
            out.append({"id": f"fail:{n['id']}", "kind": "fail", "label": f"{n['tool']} fails at {n['id']}"})
    for v in agent["variables"]:
        if v["type"] == "enum" and v["id"] in collected:
            out += [{"id": f"option:{v['id']}={o}", "kind": "option", "label": f"{v['id']} is {o}"}
                    for o in v.get("options", [])]
    out += [{"id": f["id"], "kind": "fact", "label": f["text"]} for f in knowledge_facts(agent)]
    return out


def _failing_tools(overrides: dict) -> set[str]:
    return {t for t, reply in (overrides or {}).items() if isinstance(reply, dict) and "error" in reply}


def reached(agent: dict, path: list[str], values: dict, overrides: dict) -> set[str]:
    """Item ids one walk through the flow touches: its steps and moves, the options its values hold, and
    the failure of every function node it passed whose tool was made to fail."""
    nodes = {n["id"]: n for n in agent["nodes"]}
    edges = {f"edge:{n['id']}>{to}" for n in agent["nodes"] for to, _ in _edges(n)}
    out = {f"node:{nid}" for nid in path if nid in nodes}
    out |= {f"edge:{a}>{b}" for a, b in zip(path, path[1:])} & edges
    failing = _failing_tools(overrides)
    out |= {f"fail:{nid}" for nid in path if nodes.get(nid, {}).get("type") == "function"
            and nodes[nid]["tool"] in failing}
    out |= {f"option:{k}={v}" for k, v in (values or {}).items()}
    return out


def planned(agent: dict, case: dict) -> set[str]:
    """What one case aims at: its expected flow and outcome, its facts and expected values, its overrides,
    and whatever the generator aimed it at."""
    flow = list(case["criteria"]["expected_flow"])
    outcome = case["expect"]["outcome"]
    if outcome and (not flow or flow[-1] != outcome):
        flow.append(outcome)
    values = {**case["facts"], **case["expect"]["values"]}
    return reached(agent, flow, values, case["tool_overrides"]) | set(case.get("covers") or [])


def _report(agent: dict, hits: dict[str, list[str]]) -> dict:
    out = []
    for it in items(agent):
        out.append({**it, "by": sorted(set(hits.get(it["id"], [])))})
    totals = {k: {"items": sum(i["kind"] == k for i in out), "covered": sum(i["kind"] == k and bool(i["by"]) for i in out)}
              for k in KINDS}
    return {"items": out, "totals": {k: v for k, v in totals.items() if v["items"]}}


def set_coverage(agent: dict, cases: list[dict]) -> dict:
    """{items: [{id, kind, label, by: [case ids]}], totals: {kind: {items, covered}}} for a set."""
    hits: dict[str, list[str]] = {}
    for c in cases:
        for item in planned(agent, c):
            hits.setdefault(item, []).append(c["id"])
    return _report(agent, hits)


def run_coverage(agent: dict, rows: list[dict], cases: dict[str, dict]) -> dict:
    """The same for a run, from what its conversations did; ``by`` names cases. ``cases``: case key
    ("set/case") to case, for the overrides each conversation ran with and the facts it aimed at."""
    hits: dict[str, list[str]] = {}
    for r in rows:
        if "error" in r:
            continue
        key = f"{r.get('set_id', '')}/{r.get('case', '')}"
        case = cases.get(key) or {}
        got = reached(agent, r.get("path") or [], r.get("values") or {}, case.get("tool_overrides") or {})
        got |= {i for i in case.get("covers") or [] if i.startswith("fact:")}
        for item in got:
            hits.setdefault(item, []).append(r.get("case", ""))
    return _report(agent, hits)


def gaps(report: dict, kinds: tuple[str, ...] = KINDS) -> list[dict]:
    """The items nothing covers, of the given kinds."""
    return [i for i in report["items"] if not i["by"] and i["kind"] in kinds]
