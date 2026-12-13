"""Synthetic KBs that never contradict themselves: one fact sheet first, then documents written from it.

The first synthetic KBs (Quarry worktree eval/ablation/gen_synthetic.py) wrote each document on its own,
so the same fee came out as $20, $29, $35, $45 and $55 in different documents and answer grades
were meaningless. Here, per business:

  1. fact sheet  one call lists ~FACTS checkable facts with explicit values (prices, fees, time limits,
                 policies, procedures, error codes, model specs, contact details), each with an id
  2. outline     DOCS_PER_KB documents, each assigned the fact ids it covers; every fact goes in at least
                 one document and many in two or three (repetition is realistic and tests consistency)
  3. documents   one call per document, given ONLY its facts: every number, code and name must come
                 from them, nothing else specific may be invented
  1b. sheet check  the kb_conflicts pair judge over the sheet's own facts; the later fact of each conflicting
                 pair is dropped (added after isp2's first sheet contradicted itself)
  4. checks      a) per document against the whole sheet: contradictions or invented specifics are
                 fixed by replacing just the quoted sentence (sheet value, or detail dropped), up to
                 MAX_FIXES times. Regenerating with feedback did not work (the writer kept padding with
                 new specifics) and a whole-document edit pass emptied some documents. Invented details that survive and contradict nothing are appended to the
                 sheet as "extra" facts, so the sheet stays the complete ground truth for grading
                 b) the KB-wide cross-document conflict check (kb_conflicts.py), which needs no sheet,
                 so the same check also measures the old KBs

Output: <SYN>/<folder>/factsheet.json, outline.json, docs/*.md, checks.json. Existing files are kept,
so a rerun only fills gaps. Never writes into the old corpora folders.

    PYTHONPATH=.:experiments/retrieval .venv/bin/python experiments/retrieval/gen_factsheet_kb.py [domain ...]
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

import kb_conflicts
from domains import DATA, ROOT, SYN

MODEL = "gpt-5.4-mini"   # reasoning effort none
DOCS_PER_KB = 24
FACTS = 180
MAX_FIXES = 3

BRIEFS = {
    "isp2": ("syn-isp-v2", "Northwind Fiber, a home internet provider: plans and prices, installation, router models, "
             "outage handling and status codes, contract terms, fees, moving house, parental controls, billing"),
    "retail2": ("syn-retail-v2", "Mapleleaf Home, an online furniture shop: orders, delivery windows, assembly service, "
                "returns and refunds, warranty by product line, SKUs and product dimensions, care instructions, store credit"),
    "saas2": ("syn-saas-v2", "Ledgerly, a small-business accounting web app: account setup, invoices, bank feeds, "
              "tax settings, user roles, integrations, billing plans, API limits, error messages"),
    "dental": ("syn-dental", "Brightsmile Dental, a family dental clinic: appointments and opening hours, new-patient "
               "forms, cleanings and treatments with prices, insurance and payment plans, cancellation and late "
               "policies, emergency care, pre- and post-treatment instructions, kids' dentistry, records requests"),
}

SHEET = """You design the single source of truth for a fictional company's support knowledge base.
Write {n} facts. Each fact is one self-contained sentence with explicit, specific values: prices, fees, discounts,
time limits and deadlines, durations, counts and limits, opening hours, contact details, product/plan/model names
with specs, error or status codes with their meaning and fix, step-by-step procedures (as one fact with numbered
steps), eligibility and yes/no policy rules. Cover the whole business evenly. No two facts may state the same thing,
and no fact may contradict another. Use realistic, distinct values (avoid round-number sameness).
Return JSON {{"facts": [{{"id": "F001", "topic": "short topic", "fact": "..."}}]}}."""

OUTLINE = """You plan a support knowledge base of exactly {n} markdown documents written from a fact sheet.
Vary formats: numbered procedures, policy clauses, price/spec tables, FAQs, troubleshooting by code, guides.
Give each document 8 to 20 fact ids from the sheet that belong in it. Every fact id must appear in at least one
document; facts that naturally come up in several places (fees, contact details, deadlines) should appear in two
or three documents. Return JSON {{"docs": [{{"file": "kebab-name.md", "title": "...", "format": "...", "facts": ["F001", ...]}}]}}."""

WRITE = """You write one document of the support knowledge base for: {brief}.
Markdown: one '# Title', then 3-6 '## Section' headings.
Write it by restating ONLY the facts given, in the requested format, in plain support-article language. Every
number, price, time, code, name, model and rule must come from those facts, with exactly the same value. Add no
other specific details (no extra fees, numbers, codes, emails, phone numbers, addresses, names or rules); short
connecting sentences with no specifics are fine. Length follows from the facts. Output only markdown."""

VERIFY = """You check one knowledge-base document against the company's fact sheet, which is the ground truth.
List every sentence or table row in the document that (a) contradicts a fact on the sheet, or (b) states a
specific detail (number, price, time, code, contact detail, name, model, or policy rule) that is NOT on the sheet.
Restating a sheet fact in other words is fine. Ignore headings and wording with no specific details.
Quote the sentence or row exactly as it appears in the document.
Return JSON {"issues": [{"quote": "...", "problem": "contradicts F0xx: ..." | "not on sheet"}]}; an empty list if clean."""

FIX = """You correct sentences in a knowledge-base document so they agree with the company's fact sheet (the
ground truth). For each problem, give a replacement for the quoted text: if it contradicts the sheet, the same
text with the sheet's value; if it states a detail not on the sheet, the text without that detail, or "" to drop it.
Return JSON {"fixes": [{"quote": "<exactly as given>", "replacement": "..."}]}."""

VERIFY_MODEL = "gpt-4.1"  # gpt-5.4-mini with no reasoning flagged correct restatements and missed real problems


async def llm(client, instructions, prompt, model=MODEL):
    kw = {"text": {"format": {"type": "json_object"}}} if "JSON" in instructions else {}
    kw |= {"temperature": 0} if model.startswith("gpt-4") else {"reasoning": {"effort": "none"}}
    r = await client.responses.create(model=model, instructions=instructions, input=prompt, **kw)
    return r.output_text


def sheet_text(facts):
    return "\n".join(f"{f['id']} [{f['topic']}] {f['fact']}" for f in facts)


async def drop_sheet_conflicts(client, facts):
    """The sheet can contradict itself (isp2's first sheet gave status OUT-02 two different fixes), so run the
    pair judge from kb_conflicts.py over the sheet's own facts and drop the later fact of each conflicting pair."""
    items = [{"doc": f["id"], "subject": f["topic"], "value": f["fact"], "statement": f["fact"]} for f in facts]
    vecs = await kb_conflicts.embed(client, [f"{x['subject']}: {x['statement']}" for x in items])
    pairs = kb_conflicts.candidate_pairs(items, vecs)
    sem = asyncio.Semaphore(8)
    found = [c for cs in await asyncio.gather(*[kb_conflicts.judge(client, sem, items, pairs[i:i + kb_conflicts.BATCH])
                                                 for i in range(0, len(pairs), kb_conflicts.BATCH)]) for c in cs]
    drop = {max(i, j) for (i, j), _ in found}
    return ([f for k, f in enumerate(facts) if k not in drop],
            [{"fact": facts[max(i, j)]["fact"], "kept": facts[min(i, j)]["fact"], "why": why} for (i, j), why in found])


async def write_doc(client, sem, brief, doc, facts, sheet, path):
    by_id = {f["id"]: f for f in facts}
    mine = "\n".join(f"- {by_id[i]['fact']}" for i in doc["facts"] if i in by_id)
    issues = []
    async with sem:
        if not path.exists():
            md = await llm(client, WRITE.format(brief=brief), f"Title: {doc['title']}\nFormat: {doc['format']}\nFacts:\n{mine}")
            path.write_text(md.strip() + "\n")
        for attempt in range(MAX_FIXES + 1):
            v = json.loads(await llm(client, VERIFY, f"Fact sheet:\n{sheet}\n\nDocument:\n{path.read_text()}\n\nReturn JSON.",
                                     model=VERIFY_MODEL))
            issues = v.get("issues", [])
            if not issues or attempt == MAX_FIXES:
                break
            problems = "\n".join(f"- \"{x.get('quote', '')}\": {x.get('problem', '')}" for x in issues)
            fixes = json.loads(await llm(client, FIX, f"Fact sheet:\n{sheet}\n\nProblems:\n{problems}\n\nReturn JSON."))
            text = path.read_text()
            for f in fixes.get("fixes", []):  # replace only the quoted text, so a fix can never wipe the document
                if f.get("quote") and f["quote"] in text:
                    text = text.replace(f["quote"], f.get("replacement", ""))
            path.write_text(text)
    return {"file": doc["file"], "fix_passes": attempt, "issues_left": issues}


async def build(client, domain):
    folder, brief = BRIEFS[domain]
    d = SYN / folder
    docs_dir = d / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    sheet_file, outline_file = d / "factsheet.json", d / "outline.json"
    if not sheet_file.exists():
        facts = json.loads(await llm(client, SHEET.format(n=FACTS), f"Company: {brief}\nReturn JSON."))["facts"]
        sheet_file.write_text(json.dumps({"company": brief, "facts": facts}, indent=1))
    facts = json.loads(sheet_file.read_text())["facts"]
    if "dropped" not in json.loads(sheet_file.read_text()):
        facts, dropped = await drop_sheet_conflicts(client, facts)
        sheet_file.write_text(json.dumps({"company": brief, "facts": facts, "dropped": dropped}, indent=1))
    sheet = sheet_text(facts)
    if not outline_file.exists():
        outline = json.loads(await llm(client, OUTLINE.format(n=DOCS_PER_KB), f"Company: {brief}\nFact sheet:\n{sheet}\nReturn JSON."))["docs"]
        missing = {f["id"] for f in facts} - {i for doc in outline for i in doc["facts"]}
        for k, fid in enumerate(sorted(missing)):  # make sure every fact lands somewhere
            outline[k % len(outline)]["facts"].append(fid)
        outline_file.write_text(json.dumps(outline, indent=1))
    outline = json.loads(outline_file.read_text())
    sem = asyncio.Semaphore(8)
    per_doc = await asyncio.gather(*[write_doc(client, sem, brief, doc, facts, sheet, docs_dir / doc["file"]) for doc in outline])
    left = [(x["file"], i) for x in per_doc for i in x["issues_left"]]
    contradictions = [(f, i) for f, i in left if "contradict" in i.get("problem", "").lower()]
    extras = [{"id": f"X{n:03d}", "topic": "extra, from " + f, "fact": i.get("quote", "")}
              for n, (f, i) in enumerate(x for x in left if x not in contradictions)]
    sheet_json = json.loads(sheet_file.read_text())
    sheet_json["extra"] = extras  # surviving invented details: in the KB, so part of the ground truth
    sheet_file.write_text(json.dumps(sheet_json, indent=1))
    cross = await kb_conflicts.check(docs_dir, client)
    checks = {"facts": len(facts), "docs": len(outline),
              "fix_passes": sum(x["fix_passes"] for x in per_doc),
              "sheet_contradictions_left": [{"file": f, **i} for f, i in contradictions],
              "extra_facts": len(extras),
              "cross_doc": {k: cross[k] for k in ("facts", "pairs_checked")},
              "cross_doc_conflicts": cross["conflicts"], "cross_doc_groups": len(cross["groups"])}
    (d / "checks.json").write_text(json.dumps(checks, indent=1))
    (DATA / "conflicts").mkdir(parents=True, exist_ok=True)
    (DATA / "conflicts" / f"{folder}.json").write_text(json.dumps(cross, indent=1))
    print(f"{domain}: {len(facts)} facts, {len(outline)} docs, {checks['fix_passes']} fix passes, "
          f"{len(contradictions)} sheet contradictions left, {len(extras)} extra facts, "
          f"cross-doc: {len(cross['conflicts'])} conflicting pairs in {len(cross['groups'])} groups", flush=True)
    for c in cross["conflicts"]:
        print(f"   {c['a']['doc']}: {c['a']['statement']}\n   {c['b']['doc']}: {c['b']['statement']}\n   -> {c['why']}")


async def main(domains):
    load_dotenv(ROOT / ".env")
    client = AsyncOpenAI()
    await asyncio.gather(*[build(client, d) for d in domains])


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:] or list(BRIEFS)))
