"""A plain single-prompt agent as a flow, so the harness can run it next to a node flow with the same tests.

The flow has one conversation node whose instruction is the whole prompt. It collects every variable the
tests check, may call every tool, and leaves through one edge per ending, each a prompt condition:

    {"name": "...", "prompt": "...",                     required
     "id": "...",                                        default: from the name
     "tools": [TOOL],                                    as in a flow file
     "tests": [TEST],                                    as in a flow file
     "endings": [{"id", "type": "end"|"transfer", "when", "say", "destination"}],
                                                         default: one end node, "end_call"
     "variables": [VARIABLE],                            default: every variable the tests and tools name, as text
     "global_prompt": "...",                             default: one line naming the agent. The simulated user
                                                         reads it as the agent's brief, so pass the flow's own for
                                                         a like-for-like comparison
     ...any other top-level flow setting (channels, screen, llm, start_speaker, style, chat_style)}

``load_flow`` validates the result, so a test whose outcome is not one of the endings is refused here.
"""

from __future__ import annotations

import re

from duet.flows.flow_config import load_flow

NODE_ID = "main"
DEFAULT_ENDING = {"id": "end_call", "type": "end", "when": "the caller's request is dealt with, or they want to finish",
                  "say": "Thanks for getting in touch. Goodbye."}
# Keys of the spec that are not passed through as top-level flow settings.
OWN_KEYS = ("prompt", "endings")


def _slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return slug if slug and slug[0].isalpha() else f"agent_{slug}"


def _variables(spec: dict) -> list[dict]:
    """Every variable the tests set or check and the tools fill, in first-seen order, typed as text."""
    names: list[str] = []
    for t in spec.get("tests", []):
        names += list(t.get("facts", {})) + list(t.get("expect", {}).get("values", {}))
    for tool in spec.get("tools", []):
        names += list(tool.get("response_variables", {}))
    return [{"id": n, "description": n.replace("_", " ")} for n in dict.fromkeys(names)]


def _ending(e: dict) -> dict:
    node = {"id": e["id"], "type": e.get("type", "end"), "say": e["say"]}
    if node["type"] == "transfer":
        node["destination"] = e.get("destination", "")
    return node


def single_prompt_agent(spec: dict) -> dict:
    """A validated one-node flow for the spec. Raises ConfigError (from load_flow) or ValueError."""
    for key in ("name", "prompt"):
        if not str(spec.get(key, "")).strip():
            raise ValueError(f"a single-prompt agent needs '{key}'")
    tools = spec.get("tools", [])
    variables = spec.get("variables") or _variables(spec)
    tool_filled = {v for t in tools for v in t.get("response_variables", {})}
    endings = spec.get("endings") or [DEFAULT_ENDING]
    main = {"id": NODE_ID, "type": "conversation", "name": "Single prompt",
            "instruction": {"type": "prompt", "text": spec["prompt"]},
            # Tool-filled values come from the tool; the model never writes them.
            "collects": [v["id"] for v in variables if v["id"] not in tool_filled],
            "tools": [t["id"] for t in tools],
            "edges": [{"id": f"to_{e['id']}", "to": e["id"], "condition": {"type": "prompt", "text": e["when"]}}
                      for e in endings]}
    flow = {k: v for k, v in spec.items() if k not in OWN_KEYS}
    flow.update(id=spec.get("id") or _slug(spec["name"]),
                global_prompt=spec.get("global_prompt") or f"You are the agent for {spec['name']}.",
                start_node_id=NODE_ID, variables=variables, tools=tools, tests=spec.get("tests", []),
                nodes=[main, *(_ending(e) for e in endings)])
    return load_flow(flow)


def is_single_prompt(raw: dict) -> bool:
    return "prompt" in raw and "nodes" not in raw
