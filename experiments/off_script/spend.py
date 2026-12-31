"""What the runs cost, from the usage OpenAI returns with each reply: one line per run in data/off_script/spend.jsonl.
A run is refused when what it is likely to cost would take the total past OFF_SCRIPT_CAP_USD (default 20)."""

import importlib
import importlib.util
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).parents[2]
LOG = ROOT / "data" / "off_script" / "spend.jsonl"
CAP = float(os.getenv("OFF_SCRIPT_CAP_USD", "20"))
# Dollars for a million tokens: input, cached input, output. An estimate: check it against the bill.
PRICES = {"gpt-4.1-mini": (0.4, 0.1, 1.6), "gpt-4.1": (2.0, 0.5, 8.0), "gpt-5.4-mini": (0.75, 0.075, 4.5), "gpt-5.4": (2.5, 0.25, 15.0)}


def total() -> float:
    return sum(json.loads(line)["usd"] for line in LOG.read_text().splitlines()) if LOG.exists() else 0.0


def cost(usage: dict) -> float:
    name = next((p for p in sorted(PRICES, key=len, reverse=True) if usage["model"].startswith(p)), "gpt-5.4")
    fresh, cached, out = PRICES[name]
    return ((usage["input"] - usage["cached"]) * fresh + usage["cached"] * cached + usage["output"] * out) / 1e6


@contextmanager
def metered(what: str, likely: float = 0.0):
    """``likely``: what the run should cost, on the high side. Checked only at the start, a run once ended past the cap."""
    if total() + likely >= CAP:
        raise SystemExit(f"${total():.2f} spent and about ${likely:.2f} to come, the cap is ${CAP:.0f}")
    spec = importlib.util.spec_from_file_location("meter", ROOT / "experiments" / "pilot-study" / "meter.py")
    meter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(meter)
    used: list[dict] = []
    meter._log = type("Lines", (), {"write": lambda self, line: used.append(json.loads(line))})()
    for name in ("httpx", "httpx2"):      # the OpenAI client may send through its own copy
        if importlib.util.find_spec(name):
            meter.meter(importlib.import_module(name))
    try:
        yield
    finally:
        usd = sum(map(cost, used))
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a") as f:
            f.write(json.dumps({"t": round(time.time()), "what": what, "replies": len(used), "usd": round(usd, 3)}) + "\n")
        print(f"spent about ${usd:.2f}, ${total():.2f} in all")
