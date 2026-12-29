"""The assistant's edit language: small typed operations over one agent document.

The model never writes the whole agent. It proposes a list of operations; this module applies them to a
copy, in order, and says what each one changed. The same function builds the draft the assistant reads and
the version that is saved, so the two always agree.

    {"op": "set",         "field": FIELD, "value": ..., "why": "..."}
    {"op": "upsert",      "kind": KIND, "item": {"id": ..., ...}, "why": "..."}
                          add the item, or merge these top-level fields into the one with that id
    {"op": "remove",      "kind": KIND, "id": ..., "why": "..."}
    {"op": "add_edge",    "node": node id, "edge": {"to", "condition", "id"?}, "why": "..."}
    {"op": "remove_edge", "node": node id, "edge_id": ..., "why": "..."}

KIND is one of ``KINDS``; FIELD one of ``FIELDS``. Every operation carries a one-line "why", shown to the
person. FIELDS come from the engine's
own defaults so a new agent-wide setting is editable without touching this file, and refuses code written
by the assistant (``CODE_REFUSED``).
"""

from __future__ import annotations

import copy
import json

from duet.flows.agents import is_prompt
from duet.flows.flow_config import CHANNELS, DEFAULTS
from duet.flows.prompt_config import COMPILED

# The agent's lists of things with ids, and the key each lives under.
KINDS = {"node": "nodes", "variable": "variables", "tool": "tools", "test": "tests",
         "knowledge_base": "knowledge_bases"}
# Settings for the whole agent an operation may set directly: the ones every agent has, plus every default
# the engine fills in (style, chat_style, channels, screen, llm, rules, ...), minus the lists above.
FIELDS = ("name", "global_prompt", "start_node_id",
          *(k for k in DEFAULTS["flow"] if k not in KINDS.values()))
# A prompt agent (prompt_config.py) has no steps to edit: its prompt, how it ends and what it records instead.
PROMPT_KINDS = {"ending": "endings", "detail": "details", **{k: KINDS[k] for k in ("tool", "test", "knowledge_base")}}
PROMPT_FIELDS = ("prompt", "first_message", "tool_rounds", "tool_result_chars", "fallback_line",
                 *(f for f in FIELDS if f not in COMPILED))
OPS = ("set", "upsert", "remove", "add_edge", "remove_edge")
NODE_GAP_X = 360  # a new node with no position goes this far right of the rightmost node
# Simulations run code nodes, so code the model wrote would be code the model runs. People write code nodes;
# the assistant may wire them up (edges, response variables) but never add or change their Python.
CODE_REFUSED = ("code nodes are written by people: describe the code you need and ask the person to write it "
                "in the builder")


def blank_agent(agent_id: str, name: str) -> dict:
    """A new agent with nothing in it yet: the starting point for "build me an agent"."""
    return {"id": agent_id, "name": name, "global_prompt": "", "start_node_id": "", "variables": [],
            "knowledge_bases": [], "knowledge_base_ids": [], "tools": [], "nodes": [], "tests": []}


def apply_ops(base: dict, ops: list[dict]) -> tuple[dict, list[dict]]:
    """``(agent, changes)``: ``base`` with ``ops`` applied in order (``base`` is not touched).

    One change per operation, in the same order: ``{"index", "op", "kind", "id", "label", "why", "before",
    "after", "error"}``. An operation that cannot be applied (an unknown kind, an id that is not there)
    changes nothing and carries an ``error`` instead.
    """
    agent = copy.deepcopy(base)
    changes = []
    for i, op in enumerate(ops):
        try:
            change = _apply(agent, op)
            change["error"] = None
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            change = {"kind": op.get("kind") if isinstance(op, dict) else None, "id": None, "label": "Not applied",
                      "before": None, "after": None, "error": str(e.args[0]) if e.args else type(e).__name__}
        change.update(index=i, op=op.get("op") if isinstance(op, dict) else None,
                      why=op.get("why", "") if isinstance(op, dict) else "")
        changes.append(change)
    return agent, changes


def touched_nodes(changes: list[dict]) -> list[str]:
    """Ids of the nodes the applied changes add or change (to mark on the canvas); removed ones are gone."""
    ids = []
    for c in changes:
        if not c["error"] and c["kind"] == "node" and c["after"] is not None and c["id"] not in ids:
            ids.append(c["id"])
    return ids


def _apply(agent: dict, op: dict) -> dict:
    if not isinstance(op, dict) or op.get("op") not in OPS:
        raise ValueError(f"op must be one of {', '.join(OPS)}")
    kind = op.get("kind")
    fields, kinds = (PROMPT_FIELDS, PROMPT_KINDS) if is_prompt(agent) else (FIELDS, KINDS)
    if op["op"] == "set":
        field = op.get("field")
        if field not in fields:
            raise ValueError(f"field must be one of {', '.join(fields)}")
        if "value" not in op:
            raise ValueError("set needs a value")
        before = copy.deepcopy(agent.get(field))
        agent[field] = copy.deepcopy(op["value"])
        return {"kind": "setting", "id": field, "label": f"Set {field}", "before": before, "after": agent[field]}
    if op["op"] in ("add_edge", "remove_edge"):
        return _edge(agent, op)
    if kind not in kinds:
        raise ValueError(f"kind must be one of {', '.join(kinds)}")
    items = agent.setdefault(kinds[kind], [])
    if op["op"] == "upsert":
        item = op.get("item")
        if not isinstance(item, dict) or not item.get("id"):
            raise ValueError("upsert needs an item with an id")
        old = next((x for x in items if x.get("id") == item["id"]), None)
        if kind == "node":
            _refuse_code(old, item)
            _check_overrides(item)
        if old is None:
            new = copy.deepcopy(item)
            if kind == "node" and "position" not in new:
                new["position"] = _free_spot(agent)
            items.append(new)
            return {"kind": kind, "id": item["id"], "label": f"Add {kind} {_title(new)}", "before": None, "after": new}
        before = copy.deepcopy(old)
        old.update(copy.deepcopy(item))
        fields = ", ".join(k for k in item if k != "id")
        return {"kind": kind, "id": item["id"], "label": f"Change {kind} {_title(old)}: {fields}",
                "before": before, "after": copy.deepcopy(old)}
    # remove
    old = next((x for x in items if x.get("id") == op.get("id")), None)
    if old is None:
        raise ValueError(f"there is no {kind} '{op.get('id')}'")
    items.remove(old)
    if kind == "node":
        _drop_edges_to(agent, old["id"])
    if kind == "knowledge_base":
        agent["knowledge_base_ids"] = [k for k in agent.get("knowledge_base_ids", []) if k != old["id"]]
    return {"kind": kind, "id": old["id"], "label": f"Remove {kind} {_title(old)}", "before": old, "after": None}


def _check_overrides(item: dict) -> None:
    """A node's "voice"/"chat" override must have the engine's shape. The validator does not look inside it,
    so a plain string there only failed once a conversation reached the node (seen in a live build)."""
    for channel in CHANNELS:
        override = item.get(channel)
        if override is None:
            continue
        if not isinstance(override, dict):
            raise ValueError(f'"{channel}" must be an object like {{"instruction": {{"type": "prompt", '
                             f'"text": ...}}}} or {{"say": ...}}, not a {type(override).__name__}')
        instruction = override.get("instruction")
        if instruction is not None and not (isinstance(instruction, dict) and "text" in instruction):
            raise ValueError(f'"{channel}.instruction" must be {{"type": "prompt" or "static_text", "text": ...}}')


def _refuse_code(old: dict | None, item: dict) -> None:
    """A node op may not create a code node or change a code node's Python (see CODE_REFUSED)."""
    becomes_code = item.get("type", (old or {}).get("type")) == "code"
    if becomes_code and (old is None or old.get("type") != "code"):
        raise ValueError(CODE_REFUSED)
    if becomes_code and "code" in item and item["code"] != old.get("code"):
        raise ValueError(CODE_REFUSED)


def _edge(agent: dict, op: dict) -> dict:
    node = next((n for n in agent.get("nodes", []) if n.get("id") == op.get("node")), None)
    if node is None:
        raise ValueError(f"there is no node '{op.get('node')}'")
    before = copy.deepcopy(node)
    edges = node.setdefault("edges", [])
    if op["op"] == "add_edge":
        edge = copy.deepcopy(op.get("edge"))
        if not isinstance(edge, dict) or not edge.get("to"):
            raise ValueError("add_edge needs an edge with 'to'")
        edge.setdefault("id", _free_edge_id(node["id"], edges))
        edges.append(edge)
        label = f"Add transition {node['id']} -> {edge['to']}"
    else:
        edge = next((e for e in edges if e.get("id") == op.get("edge_id")), None)
        if edge is None:
            raise ValueError(f"node '{node['id']}' has no edge '{op.get('edge_id')}'")
        edges.remove(edge)
        label = f"Remove transition {node['id']} -> {edge['to']}"
    return {"kind": "node", "id": node["id"], "label": label, "before": before, "after": copy.deepcopy(node)}


def _drop_edges_to(agent: dict, node_id: str) -> None:
    """A removed node takes the transitions into it along, so nothing points at nothing."""
    for n in agent.get("nodes", []):
        n["edges"] = [e for e in n.get("edges") or [] if e.get("to") != node_id]
        for key in ("else_edge", "always_edge", "failure_edge"):
            if (n.get(key) or {}).get("to") == node_id:
                n[key] = None
    if agent.get("start_node_id") == node_id:
        agent["start_node_id"] = ""


def _free_spot(agent: dict) -> dict:
    xs = [n.get("position", {}).get("x", 0) for n in agent.get("nodes", [])]
    return {"x": (max(xs) + NODE_GAP_X) if xs else 0, "y": 0}


def _free_edge_id(node_id: str, edges: list[dict]) -> str:
    """The builder's own naming (``<node>_e<n>``), so edges the assistant adds look like hand-made ones."""
    i = len(edges) + 1
    while any(e.get("id") == f"{node_id}_e{i}" for e in edges):
        i += 1
    return f"{node_id}_e{i}"


def _title(item: dict) -> str:
    name = item.get("name") or item.get("title")
    return f"'{name}' ({item['id']})" if name and name != item["id"] else f"'{item['id']}'"


def compact(value) -> str:
    """Short JSON for tool replies, so the model reads less."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)
