"""The voice-eval domains: one entry per KB, so scripts take a domain name, not paths.

AC is the knowledge base of the first Duet demo agent (kb/ac_support). The others are synthetic KBs generated for the Quarry
retrieval ablation (quarry worktree eval/ablation/gen_synthetic.py), reused here so the
gate and rewriter are tested on more than one kind of business (no-overfit rule).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).with_name("data")
SYN = Path.home() / "Documents/quarry-advanced-retrieval/eval/ablation/corpora"

DOMAINS = {
    "ac": (Path(__file__).with_name("kb") / "ac_support", "Maya, a support agent for Coolbreeze home air conditioners"),
    "isp": (SYN / "syn-isp/docs", "Sam, a support agent for Northwind Fiber, a home internet provider"),
    "retail": (SYN / "syn-retail/docs", "Ava, a support agent for Mapleleaf Home, an online furniture shop"),
    "saas": (SYN / "syn-saas/docs", "Leo, a support agent for Ledgerly, a small-business accounting app"),
    # Consistent KBs: written from one fact sheet and conflict-checked (gen_factsheet_kb.py). The old
    # isp/retail/saas KBs contradict themselves, so only these are valid for absolute answer accuracy.
    "isp2": (SYN / "syn-isp-v2/docs", "Sam, a support agent for Northwind Fiber, a home internet provider"),
    "retail2": (SYN / "syn-retail-v2/docs", "Ava, a support agent for Mapleleaf Home, an online furniture shop"),
    "saas2": (SYN / "syn-saas-v2/docs", "Leo, a support agent for Ledgerly, a small-business accounting app"),
    "dental": (SYN / "syn-dental/docs", "Mia, a receptionist for Brightsmile Dental, a family dental clinic"),
}


def kb_dir(domain: str) -> Path:
    return DOMAINS[domain][0]


def factsheet(domain: str) -> str | None:
    """The ground-truth fact sheet a consistent KB was written from, as text; None for the others."""
    f = kb_dir(domain).parent / "factsheet.json"
    if not f.exists():
        return None
    sheet = json.loads(f.read_text())
    return "\n".join(x["fact"] for x in sheet["facts"] + sheet.get("extra", []))


def data_dir(domain: str) -> Path:
    d = DATA / domain
    d.mkdir(parents=True, exist_ok=True)
    return d
