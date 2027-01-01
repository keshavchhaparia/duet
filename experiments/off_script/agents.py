"""The flows the callers are played against: Duet's templates, two demo agents and the six Pilot built on its own.
Those six are copies with a fault in their setup put right (setups/); the study keeps the originals."""

import json
import re
from datetime import datetime, timedelta, timezone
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
    "returns": "experiments/off_script/setups/returns.json",
    "vet": "experiments/off_script/setups/vet.json",
    "hotel": "experiments/off_script/setups/hotel.json",
    "power": "experiments/off_script/setups/power.json",
    "lettings": "experiments/off_script/setups/lettings.json",
    "theatre": "experiments/off_script/setups/theatre.json",
    "rental": "experiments/off_script/setups/rental.json",
    "school": "experiments/off_script/setups/school.json",
    "parcels": "experiments/off_script/setups/parcels.json",
    "dance": "experiments/off_script/setups/dance.json",
    "pharmacy": "experiments/off_script/setups/pharmacy.json",
    "waste": "experiments/off_script/setups/waste.json",
    "garage": "experiments/off_script/setups/garage.json",
    "library": "experiments/off_script/setups/library.json",
    "ironleaf": "experiments/off_script/setups/ironleaf.json",
    "birchwood": "experiments/off_script/setups/birchwood.json",
    "sparrow": "experiments/off_script/setups/sparrow.json",
    "clearlake": "experiments/off_script/setups/clearlake.json",
    "kennels": "experiments/off_script/setups/kennels.json",
    "broadband": "experiments/off_script/setups/broadband.json",
    "salon": "experiments/off_script/setups/salon.json",
    "storage": "experiments/off_script/setups/storage.json",
    "bakery": "experiments/off_script/setups/bakery.json",
    "tutoring": "experiments/off_script/setups/tutoring.json",
    "driving": "experiments/off_script/setups/driving.json",
    "campsite": "experiments/off_script/setups/campsite.json",
    "appliance": "experiments/off_script/setups/appliance.json",
    "valet": "experiments/off_script/setups/valet.json",
    "hall": "experiments/off_script/setups/hall.json",
    "removals": "experiments/off_script/setups/removals.json",
    "optician": "experiments/off_script/setups/optician.json",
    "skip": "experiments/off_script/setups/skip.json",
    "music": "experiments/off_script/setups/music.json",
    "vets": "experiments/off_script/setups/vets.json",
    "bike": "experiments/off_script/setups/bike.json",
    "laundry": "experiments/off_script/setups/laundry.json",
    "locksmith": "experiments/off_script/setups/locksmith.json",
    "nursery": "experiments/off_script/setups/nursery.json",
    "printshop": "experiments/off_script/setups/printshop.json",
    "florist": "experiments/off_script/setups/florist.json",
    "physio": "experiments/off_script/setups/physio.json",
    "towing": "experiments/off_script/setups/towing.json",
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


def with_dates(text: str) -> str:
    """{{days_ago_10}} and {{days_ahead_10}} as dates. With fixed ones, an order "within 30 days" was 40 days old when it
    was next played. Counted from the day it is in UTC, as the agents do: past midnight here, "10 days ago" was 11."""
    return re.sub(r"\{\{days_(ago|ahead)_(\d+)\}\}",
                  lambda m: str(datetime.now(timezone.utc).date() + timedelta(days=int(m[2]) * (1 if m[1] == "ahead" else -1))), text)


def load(name: str) -> dict:
    """The agent, allowed in chat and by voice whatever it was made for: the flow is what is tested."""
    raw = json.loads(with_dates((ROOT / AGENTS.get(name, name)).read_text()))
    return agents.load_agent({**raw, "channels": ["voice", "chat"], "knowledge_bases": with_documents(raw.get("knowledge_bases") or [])})
