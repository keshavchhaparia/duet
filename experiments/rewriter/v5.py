"""duet-v5 data: the v4 recipe (retrieval-checked labels) on about twice the data, weighted toward the
shapes the student is weakest on.

What is new (all labelled exactly as v4: the teacher writes 4 candidate search phrases, each is searched,
the best one becomes the target; v4.py does the work):

    topics      36 topics per new business (common.BUSINESSES_V5), call-flow paths mixed with product,
                troubleshooting and policy topics (data/v5/topics.json)
    convos      12 conversations per topic in SHAPES_V5, weighted toward rambling turns, vague symptom
                openings, ASR-garbled turns, workflow short answers, transfers and details-only turns
                (data/v5/convos.jsonl)
    kb          one article per topic. Product businesses get a manual page as a PDF converter outputs it
                (uppercase headings, "<!-- image -->" where figures were, blanks where key icons were,
                breadcrumb lines), like the real guides; service businesses a help-centre article
    tillwave    more synthetic Tillwave calls on the guide's non-demo sections (relevance_adapt.TOPICS),
                with a different seed (data/v5/tillwave_calls.jsonl)
    turns       every new turn: the conversations' last turns and the Tillwave turns the gate would search
    candidates  v4.candidates on the new turns (data/v5/candidates.jsonl)
    check       v4.check: synthetic turns against their business's KB, Tillwave turns against the live
                guide on Railway's Duet, judged (data/v5/checked.jsonl)
    pairs       v4.pairs (data/v5/pairs.jsonl); train.py --v5 trains on v4 + v5 pairs

The live demo turns (rewriter_live.py: blank receipts, double charge, tamper alert) stay the test set:
the Tillwave topics exclude them, and the synthetic businesses never cover payment terminals, receipt
printing, tamper alerts or double charges.

    uv run python experiments/rewriter/v5.py topics|convos|kb|tillwave|turns|candidates|check|pairs
"""
from __future__ import annotations

import asyncio
import json
import random
import re
import sys

from common import BUSINESSES_V5, BUSINESSES_V5_MANUAL, DATA_V5, RETRIEVAL, ROOT
import v4

sys.path.insert(0, str(ROOT / "experiments" / "gate"))

TOPICS = DATA_V5 / "topics.json"
CONVOS = DATA_V5 / "convos.jsonl"
KB = DATA_V5 / "kb"
TILLWAVE_CALLS = DATA_V5 / "tillwave_calls.jsonl"
TURNS = DATA_V5 / "turns.jsonl"
CANDS = DATA_V5 / "candidates.jsonl"
CHECKED = DATA_V5 / "checked.jsonl"
PAIRS = DATA_V5 / "pairs.jsonl"
TOPICS_PER_BUSINESS = 36
TILLWAVE_NEW_CALLS = 240
TILLWAVE_SEED = 55  # relevance_adapt used 21: different calls on the same non-demo sections
GENERATORS = ("gpt-4.1", "gpt-5.4-mini")  # alternate by topic, as in v1-v3
CONCURRENCY = 32
v4.CONCURRENCY = CONCURRENCY  # the v4 stages' API concurrency

# Never about the demo stories' subjects, so the live demo turns stay a clean test set.
OFF_LIMITS = ("card payment terminals, card readers, receipt printing or blank receipts, tamper alerts, "
              "a customer charged twice")

# Two groups of six, one generation call each: the weak shapes get two slots (rambling, vague openings).
SHAPES_V5 = [{
    "rambling": "The caller's last turn is long (50 to 100 words): run-on sentences, fillers, restarts and a side "
                "story; the real question about the topic is buried in the middle, sometimes with a second smaller "
                "question at the end.",
    "rambling_asr": "Like rambling (40 to 90 words), and the speech-to-text also garbled it: misheard words, the "
                    "product or feature name mangled, words dropped, sentences run together.",
    "workflow_short": "The agent is running a structured intake for this topic and asks one qualifying question at a "
                      "time; the caller's last turn is a 1-3 word answer ('no', 'yeah it is', 'about two weeks', "
                      "'the black one', a place name).",
    "transfer_offer": "The agent offers to put the caller through to a person or team about this topic; the caller's "
                      "last turn accepts in 1-4 words ('yes please', 'yeah go on then').",
    "transfer_request": "The caller's last turn asks for a real person ('can i just talk to someone'), with or without "
                        "the reason, sometimes after explaining part of the problem.",
    "details_only": "The agent asks for a detail needed for this topic's process (name, phone, email, postcode, date of "
                    "birth, an order, booking, account, model or serial number); the caller's last turn only gives "
                    "it, as speech-to-text writes it ('oh four one two ...', 'sarah dot jones at example dot com').",
}, {
    "vague_opening": "A 2-turn call: the agent's greeting, then the caller describes the symptom vaguely, in their own "
                     "non-technical words, without naming the feature or the exact message ('it's doing some beeping "
                     "thing and a light keeps flashing', 'there's some message come up with a number and it's stopped "
                     "working'). The symptom matches this topic.",
    "vague_followup": "The caller opened vaguely about this topic's problem, the agent asked one clarifying question "
                      "(what does the screen say, which light, when did it start), and the caller's last turn answers "
                      "with a bit more description, still in lay words, possibly misremembering the exact wording.",
    "asr_question": "The caller's last turn asks a complete question about the topic, but the speech-to-text badly "
                    "garbled it: homophones, the product or feature name misheard ('lay her forge' for 'Layerforge'), "
                    "dropped words.",
    "question_with_details": "The caller's last turn asks about the topic and mentions their own details in passing "
                             "(name, an account or order number, a phone number, their street).",
    "followup": "The topic was discussed a few turns earlier; the caller's last turn is a short follow-up using 'it', "
                "'that', 'the other one', 'how long', without naming the topic.",
    "short_question": "The caller's last turn is a very short but complete new question about the topic, 2 to 5 words "
                      "('why's it doing that?', 'which way up?', 'does that cost extra?').",
}]

TOPIC_PROMPT = """List {n} distinct topics that {agent}'s knowledge base would cover.
About a third are call-flow paths a voice agent follows (what the caller wants, the qualifying questions asked in order,
what happens for each answer, when to transfer to which team). About a third are troubleshooting topics: a concrete
symptom (what the device or app shows or does, lights, sounds, messages, codes), its causes and the fix steps. The rest
are product facts, policies and fees with invented specifics (model, plan and feature names, codes, fees, time limits).
Never about {off_limits}.
Return JSON: {{"topics": ["two or three sentences each", ...]}}"""

CONVO_PROMPT = """You write realistic transcripts of phone calls between a caller and {agent}, a voice agent.
The caller's lines are speech-to-text output: lowercase, little punctuation, fillers (uh, um, like, you know). In about
a third of the conversations (always in the shapes that say so) the caller's lines also have speech-recognition errors:
misheard or homophone words, product or place names mangled, dropped words. Cut-off sentences end without a dash.
The agent's lines are short and spoken. Each conversation starts with the agent and ends with the caller.
The caller's LAST turn is about this topic:

Topic: {topic}

Write one conversation for each shape below. Unless the shape fixes the length, vary it: about a third with 2 turns, the
rest with 4, 6 or 8 turns (earlier turns can be greetings, identity checks, earlier qualifying questions or a different
question). Use varied caller names, numbers and wording; the caller never quotes the topic text.
{shapes}

Return JSON: {{"conversations": [{{"shape": "<shape>", "messages": [{{"role": "assistant"|"user", "content": "..."}}]}}]}}"""

MANUAL_PROMPT = (
    "Write one section of this company's product user guide, on the topic given, exactly as a PDF-to-markdown "
    "converter outputs a page of a printed manual. 150 to 300 words. Format:\n"
    "- First line: a breadcrumb of the section titles on that page separated by '; ' (as the converter repeats them), "
    "then a blank line.\n"
    "- '## ' headings in UPPER CASE or Title Case as printed (e.g. '## REPLACING THE FILTER', '## Error Codes'), "
    "numbered sections where a manual would have them ('4.2 ...').\n"
    "- Terse manual wording: numbered or '-' bullet steps, 'Press the  key', 'as shown in  above' with blanks where an "
    "icon or figure number was lost, '<!-- image -->' lines where pictures were, a NOTE or WARNING line, a table "
    "flattened into '|' rows when it fits (codes, lights, specifications).\n"
    "Use the company's own product and model names and every concrete detail in the topic; add plausible specifics "
    "(codes, light colours, button names, figures). Never a conversation and no marketing tone.")


def topics() -> None:
    from gen_data import _json
    have = json.loads(TOPICS.read_text()) if TOPICS.exists() else {}
    missing = [b for b in BUSINESSES_V5 if b not in have]
    client = v4._client()

    async def run():
        return await asyncio.gather(*[_json(client, "gpt-4.1", TOPIC_PROMPT.format(
            n=TOPICS_PER_BUSINESS, agent=BUSINESSES_V5[b], off_limits=OFF_LIMITS)) for b in missing])

    for b, r in zip(missing, asyncio.run(run())):
        if r and r.get("topics"):
            have[b] = r["topics"][:TOPICS_PER_BUSINESS]
    DATA_V5.mkdir(parents=True, exist_ok=True)
    TOPICS.write_text(json.dumps(have, indent=1))
    print(f"{sum(map(len, have.values()))} topics for {len(have)} businesses")


def convos() -> None:
    from gen_data import _json, _ok
    tops = json.loads(TOPICS.read_text())
    done = {(r["topic_id"], r["shape"]) for r in v4._jsonl(CONVOS)}
    jobs = [(b, i, t, g) for b, ts in tops.items() for i, t in enumerate(ts) for g, shapes in enumerate(SHAPES_V5)
            if not all((f"v5-{b}-{i}", s) in done for s in shapes)]
    print(f"{len(jobs)} generation calls to make", flush=True)
    client = v4._client()
    fh = CONVOS.open("a")

    async def one(job):
        b, i, topic, g = job
        model = GENERATORS[(i + g + sorted(BUSINESSES_V5).index(b)) % len(GENERATORS)]
        shapes = "\n".join(f"- {k}: {v}" for k, v in SHAPES_V5[g].items())
        r = await _json(client, model, CONVO_PROMPT.format(agent=BUSINESSES_V5[b], topic=topic, shapes=shapes))
        for j, c in enumerate((r or {}).get("conversations", [])):
            if isinstance(c, dict) and c.get("shape") in SHAPES_V5[g] and _ok(c.get("messages")):
                fh.write(json.dumps({"id": f"v5-{b}-{i}-{g}{j}", "topic_id": f"v5-{b}-{i}", "business": b,
                                     "shape": c["shape"], "generator": model, "topic": topic,
                                     "messages": [{"role": m["role"], "content": m["content"].strip()}
                                                  for m in c["messages"]]}) + "\n")
        fh.flush()

    sem = asyncio.Semaphore(CONCURRENCY)

    async def guarded(job):
        async with sem:
            await one(job)

    async def run():
        await asyncio.gather(*[guarded(j) for j in jobs])

    asyncio.run(run())
    fh.close()
    print(f"{sum(1 for _ in CONVOS.open())} conversations")


def kb() -> None:
    v4.kb(convos=[CONVOS], personas=BUSINESSES_V5, folder=KB,
          prompts={b: MANUAL_PROMPT for b in BUSINESSES_V5_MANUAL})


def tillwave() -> None:
    sys.path.insert(0, str(RETRIEVAL))
    from gen_calls import job, write_calls
    from relevance_adapt import AGENT, TOPICS as SECTIONS
    rng = random.Random(TILLWAVE_SEED)
    jobs = [job(rng, f"tw5-{i:04d}", AGENT, rng.choice(SECTIONS)) for i in range(TILLWAVE_NEW_CALLS)]
    asyncio.run(write_calls(jobs, TILLWAVE_CALLS))


def turns() -> None:
    """Every new training turn (loads the gate for the Tillwave calls: run it under the model lock)."""
    rows = {r["id"]: r for r in v4._turns(convos=[CONVOS], tillwave_calls=TILLWAVE_CALLS)}  # a re-run topic repeats ids
    TURNS.write_text("".join(json.dumps(r) + "\n" for r in rows.values()))


def candidates() -> None:
    v4.candidates(v4._jsonl(TURNS), out=CANDS)


def check(only=None) -> None:
    v4.check(cands=CANDS, out=CHECKED, folder=KB, only=only)


# The company's own name never goes in a target (v4 run 1: it blurs every search in that company's guide). The
# teacher is told so but still writes it on some turns, so it is removed from the candidates before picking.
BRANDS = {
    "espresso_machines": "Crema Bella", "printers_3d": "Layerforge", "robot_vacuums": "Dustbot", "baby_monitors": "Cradlecam",
    "cpap": "Restwell", "mobility_scooters": "Rovia", "hot_tubs": "Aquaspa", "power_tools": "Torqline",
    "ev_chargers": "Plugwell", "smart_locks": "Latchly", "garage_doors": "Uplift", "sewing_machines": "Stitchcraft",
    "treadmills": "Stridepro", "water_softeners": "Purflow", "generators": "Voltmax", "glucose_meters": "Glucocheck",
    "drones": "Skyhawk", "e_readers": "Pageleaf", "mortgage_servicing": "Keystone Home Loans|Keystone",
    "student_loans": "Brightfuture Loans|Brightfuture", "credit_union": "Riverbend Credit Union|Riverbend",
    "driving_school": "Roadready", "physiotherapy": "Motion Physio", "opticians": "Clearview", "meal_kits": "Freshcrate",
    "public_transit": "Metrolink", "parking": "Parkeasy", "cruise_line": "Oceanic Star", "florist": "Bloomday",
    "language_app": "Lingora", "library": "City Library", "dog_daycare": "Happy Tails", "bike_share": "Spinloop",
    "campground": "Pinecrest", "pension": "Northstar", "ski_resort": "Alpine Ridge", v4.TILLWAVE: "Tillwave|Till wave",
    # the v1 and v2 businesses: 10-23% of the v4 targets still carry the name, so v5 re-picks those turns too
    "bank_cards": "Harbor Bank", "airline": "SkyLark Airlines|Sky Lark|SkyLark", "car_insurance": "Shieldline",
    "laundry_appliances": "Brightwash", "food_delivery": "Forkfast", "mobile_carrier": "Volt Mobile",
    "energy_utility": "Cityline Energy|Cityline", "project_software": "Taskloom", "gym": "Ironpeak Fitness|Ironpeak",
    "hotel": "Seabird Hotels|Seabird", "clinic_scheduling": "Riverside Family Clinic|Riverside",
    "auto_repair": "Gearhouse Auto Repair|Gearhouse", "elearning": "Learnwise",
    "property_rentals": "Oakline Property Management|Oakline", "payroll": "Payfield", "parcel_delivery": "Swiftbox",
    "pet_care": "Pawsome Vet Clinic|Pawsome", "streaming_tv": "Reelbox", "home_security": "Watchnest",
    "car_rental": "Roadway Car Rental|Roadway", "pharmacy": "Medway", "ride_hailing": "Hopride",
    "solar": "Sunroof Solar", "ebikes": "Voltcycle", "pest_control": "Bugaway Pest Control|Bugaway",
    "moving": "Haulright Movers|Haulright", "home_insurance_claims": "Stonegate Home Insurance|Stonegate",
    "event_venue": "Lakeview Hall", "childcare": "Little Acorns", "university_admissions": "Northfield College|Northfield",
    "hearing_aids": "ClearSound|Clear Sound", "water_utility": "Bluewater", "phone_repair": "FixPoint|Fix Point",
    "self_storage": "Boxwell", "lawn_care": "GreenEdge|Green Edge", "travel_insurance": "Wayfarer",
    "coworking": "Hive coworking|Hive", "staffing_agency": "Brightpath", "charity": "Open Hands",
    "visa_services": "Global Pathways", "music_school": "Tempo music school|Tempo", "roofing": "Summit Roofing",
    "home_care": "Kindred", "event_ticketing": "Gatepass",
}


def without_brand(row: dict) -> dict:
    """The checked row with the company's name taken out of every candidate."""
    if row["business"] not in BRANDS:
        return row
    name = re.compile(rf"\b(?:{BRANDS[row['business']]})(?:'s)?\b", re.I)
    return row | {"candidates": [" ".join(name.sub(" ", q).split()) or q for q in row["candidates"]]}


TOP2_WITHIN = 0.75  # top-2 variant: the runner-up is a second target when it scores at least 75% of the best


PAIRS_V4_CLEAN = DATA_V5 / "pairs_v4clean.jsonl"  # the v4 turns re-picked without the company's name


def pairs() -> None:
    v4.pairs(checked=CHECKED, out_path=PAIRS, clean=without_brand)
    v4.pairs(checked=v4.CHECKED, out_path=PAIRS_V4_CLEAN, clean=without_brand)
    # the top-2 variant's sets: the best and a close runner-up per turn, for the v4 and the v5 turns
    v4.pairs(checked=v4.CHECKED, out_path=DATA_V5 / "pairs_v4clean_top2.jsonl", second_within=TOP2_WITHIN,
             clean=without_brand)
    v4.pairs(checked=CHECKED, out_path=DATA_V5 / "pairs_top2.jsonl", second_within=TOP2_WITHIN, clean=without_brand)


# ----------------------------------------------------------------------------- instruction-conditioned variant
# Like a per-agent "knowledge base instruction": an operator's short note on what the search should focus on.
# The student reads "focus: <instruction or none>" before the turns. Per turn: no instruction (FOCUS_NONE share,
# plain label), a sensible one for its business (relabelled by the teacher with the instruction, then
# retrieval-checked as usual), or an irrelevant one (plain label: the right behaviour is to ignore it).
INSTR = DATA_V5 / "instr"
INSTRUCTIONS = INSTR / "instructions.json"
FOCUS_NONE, FOCUS_SENSIBLE = 0.35, 0.50  # the rest get an irrelevant instruction
NO_FOCUS = "none"

INSTRUCTION_PROMPT = """{agent} is a voice agent whose knowledge base is searched on every caller turn. Its operator can
add an optional instruction saying what that search should focus on. Write 3 different sensible instructions for this
agent (10 to 30 words each; one a terse list of what matters, one a plain sentence, one that also says what to ignore),
and 2 irrelevant ones an operator might wrongly put there (about tone or style, or about a product or topic this business
does not have). Return JSON: {{"sensible": ["...", "...", "..."], "irrelevant": ["...", "..."]}}"""

TEACHER_PROMPT_FOCUS = (v4.TEACHER_PROMPT_V4 + "\nThe agent's operator gave a search instruction (before the transcript): "
                        "follow it where it fits this turn, and ignore it where it does not.")


def instructions() -> None:
    from gen_data import _json
    from relevance_adapt import AGENT
    from common import BUSINESSES, BUSINESSES_V2
    agents = BUSINESSES | BUSINESSES_V2 | BUSINESSES_V5 | {v4.TILLWAVE: AGENT}
    have = json.loads(INSTRUCTIONS.read_text()) if INSTRUCTIONS.exists() else {}
    missing = [b for b in agents if b not in have]
    client = v4._client()

    async def run():
        return await asyncio.gather(*[_json(client, "gpt-4.1", INSTRUCTION_PROMPT.format(agent=agents[b])) for b in missing])

    for b, r in zip(missing, asyncio.run(run())):
        if r and len(r.get("sensible", [])) >= 2 and r.get("irrelevant"):
            have[b] = {"sensible": r["sensible"], "irrelevant": r["irrelevant"]}
    INSTR.mkdir(parents=True, exist_ok=True)
    INSTRUCTIONS.write_text(json.dumps(have, indent=1))
    print(f"instructions for {len(have)} of {len(agents)} businesses")


def focus_of(row_id: str, business: str, table: dict) -> tuple[str, str]:
    """(kind, instruction) for one turn, fixed by its id so every stage agrees."""
    rng = random.Random(row_id)
    u = rng.random()
    if u < FOCUS_NONE or business not in table:
        return "none", NO_FOCUS
    kind = "sensible" if u < FOCUS_NONE + FOCUS_SENSIBLE else "irrelevant"
    return kind, rng.choice(table[business][kind])


def _focus_input(r) -> str:
    from query_eval import transcript
    return f"Search instruction: {r['focus']}\n\n{transcript(r['messages'])}"


def icandidates() -> None:
    table = json.loads(INSTRUCTIONS.read_text())
    rows = []
    for path in (v4.CANDS, CANDS):
        for r in v4._jsonl(path):
            kind, focus = focus_of(r["id"], r["business"], table)
            if kind == "sensible":
                rows.append({k: r[k] for k in ("id", "topic_id", "business", "shape", "generator", "messages")}
                            | {"focus": focus})
    v4.candidates(rows, out=INSTR / "candidates.jsonl", prompt=TEACHER_PROMPT_FOCUS, make_input=_focus_input)


def icheck(only=None) -> None:
    """v4.check reads every business's KB from one folder: link the v4 and v5 KBs side by side."""
    both = INSTR / "kb"
    both.mkdir(parents=True, exist_ok=True)
    for kb_dir in (v4.KB, KB):
        for b in kb_dir.iterdir():
            if not (both / b.name).exists():
                (both / b.name).symlink_to(b.resolve())
    v4.check(cands=INSTR / "candidates.jsonl", out=INSTR / "checked.jsonl", folder=both, only=only)


def ipairs() -> None:
    """data/v5/instr/pairs.jsonl: every v4 and v5 pair with a "focus" field; sensible-instruction turns take the
    instruction-aware label, the others keep the plain one."""
    v4.pairs(checked=INSTR / "checked.jsonl", out_path=INSTR / "pairs_sensible.jsonl", keep=("focus",), clean=without_brand)
    table = json.loads(INSTRUCTIONS.read_text())
    sensible = {r["id"]: r for r in v4._jsonl(INSTR / "pairs_sensible.jsonl")}
    out = []
    for path in (PAIRS_V4_CLEAN, PAIRS):
        for r in v4._jsonl(path):
            kind, focus = focus_of(r["id"], r["business"], table)
            out.append(sensible[r["id"]] if r["id"] in sensible else r | {"focus": NO_FOCUS if kind == "sensible" else focus})
    (INSTR / "pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    print(f"{len(out)} pairs, {len(sensible)} with a sensible instruction")


# ----------------------------------------------------------------------------- second teacher variant
# gpt-6-luna writes 4 more candidates per turn (same prompt); they are checked the same way, and each turn's target
# is the best of all 8. Covers the v4 and the v5 turns.
LUNA = DATA_V5 / "luna"
SECOND_TEACHER = ("gpt-6-luna", "low")


def lcandidates() -> None:
    rows = [{k: r[k] for k in ("id", "topic_id", "business", "shape", "generator", "messages")}
            for path in (v4.CANDS, CANDS) for r in v4._jsonl(path)]
    v4.candidates(rows, out=LUNA / "candidates.jsonl", teacher=SECOND_TEACHER)


def lcheck(only=None) -> None:
    icheck_kb = INSTR / "kb"  # every business's KB side by side (made by icheck)
    v4.check(cands=LUNA / "candidates.jsonl", out=LUNA / "checked.jsonl", folder=icheck_kb, only=only)


def lpairs() -> None:
    """Both teachers' candidates per turn, first teacher first (ties go to it), then v4.pairs on the union."""
    second = {r["id"]: r for r in v4._jsonl(LUNA / "checked.jsonl")}
    merged = []
    for path in (v4.CHECKED, CHECKED):
        for r in v4._jsonl(path):
            o = second.get(r["id"])
            if o:
                field = "ranks" if "ranks" in r else "helps"
                r = r | {"candidates": r["candidates"] + o["candidates"], field: r[field] + o[field]}
            merged.append(r)
    (LUNA / "checked_both.jsonl").write_text("".join(json.dumps(r) + "\n" for r in merged))
    v4.pairs(checked=LUNA / "checked_both.jsonl", out_path=LUNA / "pairs.jsonl", clean=without_brand)


if __name__ == "__main__":
    {"topics": topics, "convos": convos, "kb": kb, "tillwave": tillwave, "turns": turns, "candidates": candidates,
     "check": check, "pairs": pairs, "instructions": instructions, "icandidates": icandidates, "icheck": icheck,
     "ipairs": ipairs, "lcandidates": lcandidates, "lcheck": lcheck, "lpairs": lpairs}[sys.argv[1]](*sys.argv[2:])  # check/icheck take "synthetic" or "tillwave"
