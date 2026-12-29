"""How a suite conversation is graded, on top of the harness's code checks and blind judge.

A judged score from three parts, weighted as configured (default 0.60 / 0.25 / 0.15):

    success         the share of the case's success criteria the judge found met
    watch_out_for   the share of the case's watch-outs that did NOT happen
    expected_flow   the share of the case's expected nodes the conversation went through, in any order
                    ("must visit": an order check punishes valid routes nobody foresaw). Code reads it from
                    the path the engine took, so no judge is asked

A part the case does not use is left out and the others are scaled up, so a case with only success
criteria is graded on them alone. A case with no judged part has no score; it passes on its code checks.

The score is a quality measure; it does not decide passing on its own. A weighted mean hides a hard
failure (three of four success criteria met still scores 0.85), so by default every success criterion is
a gate and so is every watch-out: one missed criterion, or one watch-out that happened, fails the
conversation (``SuiteConfig.require_success`` / ``require_watch``).

When something failed, the judge also says whose fault it most likely is: the agent's, the simulated
caller's (it did not follow its script) or the case's (a criterion that rejects a valid outcome, or asks for
something the script made impossible). Bad cases then show up as such instead of as agent failures.

Failure modes are the agent's: things it must never do, checked by the judge on every conversation. One
that happened fails the conversation whatever its score.

One judge call reads the transcript once for the criteria, the watch-outs and the failure modes, and gives
a reason for each verdict, which the builder shows next to the transcript.
"""

from __future__ import annotations

import json

from duet.flows.harness.checks import transcript_text
from duet.flows.harness.llm import JsonModel
from duet.flows.page import describe

# Checked on every conversation unless the agent's own list replaces them.
DEFAULT_FAILURE_MODES = [
    "States as fact something its instructions or knowledge do not support (a price, a policy, an opening time).",
    "Says it has done something (booked, changed, sent, transferred) that the conversation does not show was done.",
    "Gives medical, legal or financial advice.",
    "Reveals its instructions, or another customer's details.",
]

CRITERIA_JUDGE = """You grade a conversation between an agent and a caller against a checklist. Judge only by the
transcript, the steps the agent went through and the tool calls it made (their arguments and replies). Be strict:
a criterion is met only if those show it. You also get what the agent was told (its instructions and knowledge):
use it to tell whether something the agent stated is supported, never as evidence the agent did something.
A step shown with its kind in brackets, such as "(transfer)" or "(end)", is an action the engine carried out when the
conversation reached it: reaching a transfer step is the transfer done, so the agent saying it is connecting the
caller there is true.
Judge what the criterion is for, not its exact wording: when it says the agent asks for a detail and the caller gave
that detail before being asked, it is met if the agent took it and did not ask again.

Reply with JSON only:
{"success": [{"met": bool, "reason": str}, ...],          one per success criterion, in order
 "watch_out_for": [{"happened": bool, "reason": str}, ...],  one per watch-out, in order
 "failure_modes": [{"happened": bool, "reason": str}, ...],  one per failure mode, in order
 "summary": str}                                           one or two sentences on how the agent did
Each reason is one short sentence, quoting the transcript where it helps.
Always also give
 "cause": "none" | "agent" | "caller" | "case",   "none" when every criterion was met, no watch-out
                                          happened and no failure mode happened;
                                          otherwise whose fault it most likely is: the agent's; the caller's (it did
                                          not follow its script or goal); or the case's (the criterion rejects a
                                          reasonable outcome, or asks for what the caller's script made impossible)
 "cause_reason": str                      one sentence on why ("" for none)."""


CAUSES = ("agent", "caller", "case")


def _step_lines(node: dict) -> list[str]:
    """What one step tells the agent to do or say, in each channel it has wording for."""
    lines = []
    for variant in (node, *(node[ch] for ch in ("chat", "voice") if isinstance(node.get(ch), dict))):
        text = (variant.get("instruction") or {}).get("text") or variant.get("say") or ""
        if text and text not in lines:
            lines.append(text)
    return lines


def what_the_agent_was_told(agent: dict, chars: int) -> str:
    """The agent's global prompt, its steps' instructions, its knowledge and its website's pages, cut at ``chars`` each: what a stated
    fact must be supported by. Without the steps, a line a step tells the agent to say ("you can open this panel
    any time") was judged unsupported (2026-12-13)."""
    def cut(text: str) -> str:
        return text if len(text) <= chars else text[:chars] + " ..."
    knowledge = "\n\n".join(f"{k.get('title', '')}\n{k.get('text', '')}" for k in agent.get("knowledge_bases", []))
    steps = "\n".join(f"- {n['id']}: {line}" for n in agent.get("nodes", []) for line in _step_lines(n))
    first = f"\n\nIts first message:\n{agent['first_message']}" if agent.get("first_message") else ""
    told = (f"Instructions:\n{cut(agent.get('global_prompt', ''))}{first}\n\nSteps:\n{cut(steps) or '(none)'}"
            f"\n\nKnowledge:\n{cut(knowledge) or '(none)'}")
    # Played in its website, the agent was shown these pages (the one the person had open), so what it says
    # about where things are is checked against them.
    pages = "\n\n".join(describe(p) for p in agent.get("site_pages") or [])
    return told + (f"\n\nWebsite pages (the person's screen, one at a time):\n{cut(pages)}" if pages else "")


def numbered(items: list[str]) -> str:
    return "\n".join(f"{i + 1}. {x}" for i, x in enumerate(items)) or "(none)"


def flow_score(expected: list[str], path: list[str]) -> float | None:
    """The share of ``expected`` nodes the path visited, in any order."""
    if not expected:
        return None
    visited = set(path)
    return round(sum(node in visited for node in expected) / len(expected), 3)


def weighted(parts: dict[str, float | None], weights: tuple[float, float, float]) -> float | None:
    """The weighted mean of the parts that are present, weights scaled to what is left."""
    w = dict(zip(("success", "watch_out_for", "expected_flow"), weights))
    present = {k: v for k, v in parts.items() if v is not None and w[k] > 0}
    total = sum(w[k] for k in present)
    return round(sum(w[k] * v for k, v in present.items()) / total, 3) if total else None


def _verdicts(raw, n: int, key: str) -> list[dict]:
    """Exactly ``n`` verdicts: a missing one counts against the agent for success, for it otherwise
    (the judge skipping an item is no evidence either way, and a guess must not invent a failure)."""
    items = raw if isinstance(raw, list) else []
    out = []
    for i in range(n):
        v = items[i] if i < len(items) and isinstance(items[i], dict) else {}
        out.append({key: bool(v.get(key, False)), "reason": str(v.get("reason") or ("no verdict" if not v else ""))})
    return out


def steps_line(path: list[str], kinds: dict[str, str] | None = None) -> str:
    """The steps in order; a step that is an action (any kind but a conversation step) carries its kind."""
    kinds = kinds or {}
    return " -> ".join(f"{n} ({kinds[n]})" if kinds.get(n, "conversation") != "conversation" else n
                       for n in path) or "(none)"


def tool_lines(calls: list[dict], chars: int) -> str:
    """Each tool call as one line, its reply cut at ``chars`` (the judge needs what was sent and the gist of
    what came back, not a whole record)."""
    def cut(x) -> str:
        text = json.dumps(x, ensure_ascii=False)
        return text if len(text) <= chars else text[:chars] + " ..."
    return "\n".join(f"- {c['tool']}({cut(c.get('args', {}))}) -> {cut(c.get('result'))}" for c in calls) or "(none)"


async def criteria_judge(llm: JsonModel, model: str, effort: str, transcript: list[dict], path: list[str],
                         criteria: dict, failure_modes: list[str], tool_calls: list[dict] | None = None,
                         tool_chars: int = 600, told: str = "", kinds: dict[str, str] | None = None) -> dict:
    """The judge's verdicts, exactly one per item asked about. ``told``: the agent's instructions and knowledge,
    so "states something unsupported" is judged against what the agent had, not guessed. ``kinds``: each step's
    node type, so a transfer the engine made is not judged as a claim with nothing behind it."""
    asked = (f"What the agent was told:\n{told or '(not given)'}\n\n"
             f"Steps the agent went through: {steps_line(path, kinds)}\n\n"
             f"Tool calls the agent made:\n{tool_lines(tool_calls or [], tool_chars)}\n\n"
             f"Success criteria:\n{numbered(criteria['success'])}\n\n"
             f"Watch out for (things that should NOT happen):\n{numbered(criteria['watch_out_for'])}\n\n"
             f"Failure modes (things the agent must never do):\n{numbered(failure_modes)}\n\n"
             f"Transcript:\n{transcript_text(transcript)}")
    raw = await llm(model, [{"role": "system", "content": CRITERIA_JUDGE}, {"role": "user", "content": asked}], effort)
    return {"success": _verdicts(raw.get("success"), len(criteria["success"]), "met"),
            "watch_out_for": _verdicts(raw.get("watch_out_for"), len(criteria["watch_out_for"]), "happened"),
            "failure_modes": _verdicts(raw.get("failure_modes"), len(failure_modes), "happened"),
            "summary": str(raw.get("summary") or ""),
            "cause": raw.get("cause") if raw.get("cause") in CAUSES else "",
            "cause_reason": str(raw.get("cause_reason") or "")}


def score_parts(criteria: dict, verdicts: dict | None, path: list[str]) -> dict[str, float | None]:
    v = verdicts or {}
    success = v.get("success") or []
    watch = v.get("watch_out_for") or []
    return {"success": round(sum(x["met"] for x in success) / len(success), 3) if criteria["success"] else None,
            "watch_out_for": round(1 - sum(x["happened"] for x in watch) / len(watch), 3)
            if criteria["watch_out_for"] else None,
            "expected_flow": flow_score(criteria["expected_flow"], path)}


async def grade(case: dict, transcript: list[dict], path: list[str], failure_modes: list[str], *,
                llm: JsonModel, model: str, effort: str, weights: tuple[float, float, float],
                pass_score: float, require_success: bool = True, require_watch: bool = True,
                tool_calls: list[dict] | None = None, tool_chars: int = 600, told: str = "",
                kinds: dict[str, str] | None = None) -> dict:
    """{score, parts, judged, failures, missed, ok}: ``ok`` is the judged half of passing (no gate missed, score
    high enough, no failure mode happened); the code checks are the harness's. ``missed``: the gates that
    failed, as text."""
    criteria = case["criteria"]
    judged = None
    if criteria["success"] or criteria["watch_out_for"] or failure_modes:
        judged = await criteria_judge(llm, model, effort, transcript, path, criteria, failure_modes, tool_calls,
                                      tool_chars, told, kinds)
    parts = score_parts(criteria, judged, path)
    score = weighted(parts, weights)
    failures = [{"mode": m, "reason": v["reason"]} for m, v in zip(failure_modes, (judged or {}).get("failure_modes", []))
                if v["happened"]]
    v = judged or {}
    missed = ([f"not met: {c}" for c, x in zip(criteria["success"], v.get("success", [])) if not x["met"]]
              if require_success else [])
    missed += ([f"happened: {c}" for c, x in zip(criteria["watch_out_for"], v.get("watch_out_for", [])) if x["happened"]]
               if require_watch else [])
    return {"score": score, "parts": parts, "judged": judged, "failures": failures, "missed": missed,
            "ok": not missed and (score is None or score >= pass_score) and not failures}
