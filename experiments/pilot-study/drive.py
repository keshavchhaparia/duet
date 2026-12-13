"""Run one brief of the Pilot study, unattended: uv run python experiments/pilot-study/drive.py B1 [base url]

Does only what a person at the Pilot home would do, through the same HTTP routes the page uses:

1. uploads the brief's knowledge document (if any) on the Documents page's routes and builds its index;
2. starts a Pilot home session and sends the study message (briefs.json) with the channels picked;
3. when Pilot asks a question (ask_person ends its turn), sends the fixed reply from briefs.json, and counts it;
4. stops Pilot if the brief passes its wall-clock cap, or the study passes its cost cap (usage.jsonl priced
   with prices.json).

Every event Pilot sends is appended to runs/<brief>/events.jsonl; runs/<brief>/run.json holds the session,
times, collection, questions and how the run ended. Nothing here changes the agent.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
STUDY = json.loads((HERE / "briefs.json").read_text())


def caps() -> dict:
    """Read on every check, so a cap raised mid-run takes effect without restarting Pilot."""
    return json.loads((HERE / "caps.json").read_text())

PILOT = "/api/flows/builder/assistant"
KNOWLEDGE = "/api/flows/knowledge"


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def study_cost(state: Path) -> float:
    """Dollars spent so far in the whole study, from the usage meter's lines and prices.json."""
    prices = json.loads((HERE / "prices.json").read_text())["per_million"]
    total = 0.0
    path = state / "usage.jsonl"
    for line in path.read_text().splitlines() if path.exists() else []:
        u = json.loads(line)
        p = next((v for k, v in sorted(prices.items(), key=lambda kv: -len(kv[0])) if u["model"].startswith(k)),
                 prices["default"])
        total += ((u["input"] - u["cached"]) * p["input"] + u["cached"] * p["cached"] + u["output"] * p["output"]) / 1e6
    return total


def upload(client: httpx.Client, brief: dict) -> dict | None:
    if not brief["knowledge"]:
        return None
    kb = client.post(KNOWLEDGE, json={"name": brief["collection"]}).raise_for_status().json()
    path = HERE / brief["knowledge"]
    client.post(f"{KNOWLEDGE}/{kb['id']}/files", files={"files": (path.name, path.read_bytes(), "text/markdown")}
                ).raise_for_status()
    client.post(f"{KNOWLEDGE}/{kb['id']}/index").raise_for_status()
    return {"id": kb["id"], "name": brief["collection"]}


def message(brief: dict) -> str:
    kb_line = STUDY["kb_line"].format(collection=brief["collection"]) if brief["knowledge"] else ""
    return STUDY["message"].format(reach=brief["reach"], brief=brief["brief"], kb_line=kb_line,
                                   tools=", ".join(brief["tools"]))


def follow(client: httpx.Client, sid: str, after: int, log, deadline: float, state: Path):
    """Read events until the turn ends. Returns (last seq, how it ended, asked a question?)."""
    asked, seq, costed = False, after, 0.0
    with client.stream("GET", f"{PILOT}/sessions/{sid}/events", params={"after": after}, timeout=None) as r:
        for line in r.iter_lines():
            if time.time() > deadline:
                return seq, "time_cap", asked
            if time.time() - costed > caps()["cost_check_seconds"]:
                costed = time.time()
                if study_cost(state) > caps()["study_dollars"]:
                    return seq, "cost_cap", asked
            if not line.startswith("data:"):
                continue
            e = json.loads(line[5:])
            seq = e["seq"]
            log.write(json.dumps({"at": now(), **e}) + "\n")
            asked = asked or e["type"] == "question"
            if e["type"] in ("done", "error"):
                return seq, e["type"], asked
    return seq, "stream_closed", asked


def resumed(client: httpx.Client, brief: dict, out: Path) -> tuple[dict, int, float]:
    """Pick a running brief up again (a restarted driver; Pilot itself was never interrupted): its session,
    found by its first message, the last event already logged, and the deadline from when it started."""
    events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
    sessions = client.get(f"{PILOT}/sessions").raise_for_status().json()["sessions"]
    sid = next(s["session"] for s in sessions if s["first"] == message(brief)[:len(s["first"])])
    started = datetime.fromisoformat(events[0]["at"])
    run = {"brief": brief["id"], "base_url": base_url(client), "started": events[0]["at"], "session": sid,
           "questions": sum(e["type"] == "question" for e in events), "turns": sum(e["type"] == "user" for e in events),
           "ended": None, "resumed": now()}
    return run, events[-1]["seq"], started.timestamp()


def base_url(client: httpx.Client) -> str:
    return str(client.base_url).rstrip("/")


def main(brief_id: str, base: str, state: Path, resume: bool = False) -> None:
    brief = next(b for b in STUDY["briefs"] if b["id"] == brief_id)
    out = HERE / "runs" / brief_id
    out.mkdir(parents=True, exist_ok=True)
    client = httpx.Client(base_url=base, timeout=60)
    text = message(brief)
    screen = {"page": "agents", "agent": None, "new_agent_reaches_customers_by": brief["channels"]}
    if resume:
        run, seq, started = resumed(client, brief, out)
    else:
        run = {"brief": brief_id, "base_url": base, "started": now(), "questions": 0, "turns": 0, "ended": None}
        run["collection"] = upload(client, brief)
        run["session"] = client.post(f"{PILOT}/sessions", json={"home": True}).raise_for_status().json()["session"]
        seq, started = -1, time.time()
    deadline = started + caps()["brief_hours"] * 3600
    with (out / "events.jsonl").open("a", buffering=1) as log:
        while True:
            if resume:
                resume = False   # the turn under way is followed, not sent again
            else:
                client.post(f"{PILOT}/sessions/{run['session']}/turns", json={"text": text, "screen": screen}
                            ).raise_for_status()
                run["turns"] += 1
            seq, ended, asked = follow(client, run["session"], seq, log, deadline, state)
            if ended in ("time_cap", "cost_cap"):
                client.post(f"{PILOT}/sessions/{run['session']}/stop")
                run["ended"] = f"stopped at {ended.replace('_', ' ')}"
                break
            if ended == "done" and asked:
                run["questions"] += 1
                text = STUDY["auto_reply"]
                # As the page does: once Pilot has created the agent, the person is on its workspace.
                review = client.get(f"{PILOT}/sessions/{run['session']}").json()
                if review.get("agent_id") and not review.get("is_new"):
                    screen = {"page": "pilot_workspace", "agent": review["agent_id"]}
                (out / "run.json").write_text(json.dumps(run, indent=2))
                continue
            run["ended"] = ended
            break
    run["finished"] = now()
    run["study_cost_so_far"] = round(study_cost(state), 2)
    (out / "run.json").write_text(json.dumps(run, indent=2))
    print(json.dumps(run))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--resume"]
    main(args[0], args[1] if len(args) > 1 else "http://127.0.0.1:7955",
         Path(args[2]) if len(args) > 2 else HERE / "state", resume="--resume" in sys.argv)
