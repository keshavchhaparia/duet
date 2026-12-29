"""Starting points for a new agent: the New agent dialog lists these and copies one into the store.

A template is a whole agent document in ``duet/flows/templates/<template id>.json`` (the folder is
``DUET_FLOWS_TEMPLATES_DIR``), plus a ``template`` block the agent does not keep:

    "template": {"title": "Receptionist", "summary": "one line for the dialog",
                 "icon": "<a builder icon name>", "order": 10}

Every template must load (``agents.load_agent``) once given an agent's id and name, so a new agent starts valid.
``blank.json`` (order 0) is a flow's start-from-scratch choice; ``blank_prompt.json`` is a prompt agent's. Adding a template is
adding a file; nothing here lists them by name.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

from . import agents
from .store import flow_shape

TEMPLATES_DIR = Path(os.getenv("DUET_FLOWS_TEMPLATES_DIR", Path(__file__).with_name("templates")))
META = "template"


class UnknownTemplate(KeyError):
    pass


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def list_templates(folder: Path | None = None) -> list[dict]:
    """What the dialog shows for each template, in its order (then by title)."""
    out = []
    for path in (folder or TEMPLATES_DIR).glob("*.json"):
        doc = agents.drawn(_read(path))
        meta = doc.get(META) or {}
        out.append({"id": path.stem, "kind": agents.kind_of(doc), "title": meta.get("title") or doc.get("name") or path.stem,
                    "summary": meta.get("summary", ""), "icon": meta.get("icon", "bot"), "order": meta.get("order", 100),
                    "channels": doc.get("channels") or ["voice"], "screen": bool(doc.get("screen")),
                    "nodes": len(doc.get("nodes") or []), "tests": len(doc.get("tests") or []), "shape": flow_shape(doc)})
    return sorted(out, key=lambda t: (t["order"], t["title"]))


def instantiate(template_id: str, agent_id: str, name: str, folder: Path | None = None) -> dict:
    """A new agent's document from a template: its own id and name, without the template block. It is
    loaded once to prove it is valid (ConfigError otherwise), but the saved document stays as
    written, without the defaults filled in, like any other agent."""
    path = (folder or TEMPLATES_DIR) / f"{template_id}.json"
    if not template_id.replace("_", "").replace("-", "").isalnum() or not path.is_file():
        raise UnknownTemplate(template_id)
    doc = copy.deepcopy(_read(path))
    doc.pop(META, None)
    doc["id"], doc["name"] = agent_id, name
    agents.load_agent(doc)
    return doc
