"""The flows the callers are played against: Duet's templates, two demo agents and the five Pilot built on its own.
Two of those five are copies with a fault in their setup put right (setups/); the study keeps the originals."""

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
    "gym": "experiments/pilot-study/agents/B2-peak_fitness_membership_helper.json",
    "restaurant": "experiments/pilot-study/agents/B3-olive_ember_reservations.json",
    "returns": "experiments/pilot-study/agents/B4-linen_loom_returns_assistant.json",
    "vet": "experiments/off_script/setups/vet.json",
}


def load(name: str) -> dict:
    """The agent, allowed in chat and by voice whatever it was made for: the flow is what is tested."""
    raw = json.loads((ROOT / AGENTS.get(name, name)).read_text())
    return agents.load_agent({**raw, "channels": ["voice", "chat"]})
