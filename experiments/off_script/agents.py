"""The flows the callers are played against: Duet's templates, two demo agents and the five Pilot built on its own.
Four of those five are copies with a fault in their setup put right (setups/); the study keeps the originals."""

import json
from pathlib import Path

from duet.flows import agents

ROOT = Path(__file__).parents[2]
AGENTS = {
    "dental": "experiments/flows/agents/bright_smile_dental_mm.json",
    "payments": "experiments/flows/agents/paylane_intake.json",
    "receptionist": "duet/flows/templates/receptionist.json",
    "orders": "duet/flows/templates/order_status.json",
    "support": "duet/flows/templates/support_desk.json",
    "leads": "duet/flows/templates/lead_intake.json",
    "plumbing": "experiments/off_script/setups/plumbing.json",
    "gym": "experiments/off_script/setups/gym.json",
    "restaurant": "experiments/off_script/setups/restaurant.json",
    "returns": "experiments/pilot-study/agents/B4-linen_loom_returns_assistant.json",
    "vet": "experiments/off_script/setups/vet.json",
}
# The pilot study's documents, by the id they had in the study's own search service. It is gone, and every caller up to
# 2026-12-30 was played without them. One page each, so they go into the prompt whole: the search is not what is tested.
DOCUMENTS = {
    "2b3938958e16": "B1-northside-plumbing-prices.md",
    "61e7f0b5da88": "B2-peak-fitness-timetable-and-policy.md",
    "9ba7ea0e9061": "B4-linen-and-loom-returns.md",
}


def with_documents(bases: list[dict]) -> list[dict]:
    return [{"id": kb["id"], "title": kb["title"], "text": (ROOT / "experiments/pilot-study/knowledge" / DOCUMENTS[kb["quarry_kb_id"]]).read_text()}
            if kb.get("quarry_kb_id") in DOCUMENTS else kb for kb in bases]


def load(name: str) -> dict:
    """The agent, allowed in chat and by voice whatever it was made for: the flow is what is tested."""
    raw = json.loads((ROOT / AGENTS.get(name, name)).read_text())
    return agents.load_agent({**raw, "channels": ["voice", "chat"], "knowledge_bases": with_documents(raw.get("knowledge_bases") or [])})
