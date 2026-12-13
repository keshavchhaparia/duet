"""Grow the AC support KB to a realistic manual size, so retrieval is actually tested.

The 5 hand-written docs give 22 chunks: top-3 of 22 is too easy to tell strategies apart.
This writes more docs for the same fictional brand, in the same style (## sections,
plain facts, no invented safety-critical procedures). Existing docs are never touched.

    uv run python experiments/retrieval/gen_kb.py
"""

import asyncio
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parents[2]
KB = Path(__file__).with_name("kb") / "ac_support"
MODEL = "gpt-4.1"

TOPICS = {
    "remote-control.md": "Remote control: every button, timers (on/off timer, sleep mode), turbo, swing/louver, display light, child lock, replacing batteries, remote not responding",
    "heating-mode.md": "Heating mode and winter use: heat mode, pre-heat delay, defrost cycles (unit pauses, steam from outdoor unit), why heat feels weak below -5 C, auxiliary settings",
    "wifi-app.md": "Coolbreeze Home app and Wi-Fi: pairing steps, 2.4 GHz only, reset Wi-Fi module (press display button 8 times), voice assistants, schedules, app shows offline",
    "wont-turn-on.md": "Unit won't turn on or turns off by itself: breaker, power cable, remote batteries, timer set by mistake, power outage recovery (auto-restart setting), unit beeps but doesn't start",
    "energy-saving.md": "Energy saving and running costs: eco mode, recommended temperatures, typical kWh per hour by model size, sleep mode savings, closing doors and curtains, why bills rose",
    "maintenance-schedule.md": "Seasonal maintenance schedule: monthly, start of summer, end of summer, yearly technician service, coil cleaning spray (indoor), condensate drain check, what the owner may and may not do",
    "humidity-and-dry-mode.md": "Humidity, dry mode and condensation: when to use dry mode, water dripping from the outdoor unit is normal, foggy mist from vents, mould prevention, ideal humidity",
    "models-and-specs.md": "Models and specs: CB-09 (9,000 BTU, rooms up to 15 m2), CB-12, CB-18, CB-24; where the model label is; which remote each uses; refrigerant R32; noise levels in dB",
    "installation-and-moving.md": "Installation and moving the unit: installation must be by a certified installer, warranty void otherwise, minimum clearances, relocating an existing unit, pipe length limits, wall bracket",
    "parts-and-accessories.md": "Ordering parts and accessories: replacement filters (part numbers per model), remote replacement, PM2.5 filter upgrade, where to order (app, website, phone), delivery times",
}

STYLE = """You write one document of the support knowledge base for Coolbreeze, a fictional brand of home split air conditioners.
Match this existing style exactly: a single "# Title" line, then 4 to 7 "## Section" headings, each followed by 1 to 3 short paragraphs or a numbered list.
Plain, specific, factual. 300 to 550 words. Invent concrete details (button names, numbers, part numbers) and keep them consistent with these facts already in the KB:
- Error codes: E1 sensor, E2 indoor coil frozen, E3 indoor fan motor, E4 indoor/outdoor communication, E5 high pressure, E6 drain pump, FL filter reminder.
- Filters: two filters behind the front panel; clean every two weeks in summer; Clean button held 3 s resets the filter light after 250 hours.
- Outdoor isolator switch next to the outdoor unit; keep 50 cm clear around the outdoor unit.
- Warranty: 2 years parts and labour, 5 years compressor; out-of-warranty call-out 49 dollars; support 1-800-555-0142, 8am-8pm daily; a coordinator calls back within one business day.
- Remote has MODE, TEMP+, TEMP-, FAN, CLEAN buttons among others; modes are Cool, Fan, Dry (and Heat on heat-pump models).
Never tell the owner to open sealed panels, handle refrigerant or touch wiring. Output only the markdown."""


async def write_doc(client, name, topic):
    path = KB / name
    if path.exists():
        return f"skip {name}"
    r = await client.responses.create(model=MODEL, instructions=STYLE, input=f"Topic: {topic}", temperature=0.4)
    path.write_text(r.output_text.strip() + "\n")
    return f"wrote {name}"


async def main():
    load_dotenv(ROOT / ".env")
    client = AsyncOpenAI()
    for line in await asyncio.gather(*[write_doc(client, n, t) for n, t in TOPICS.items()]):
        print(line)


if __name__ == "__main__":
    asyncio.run(main())
