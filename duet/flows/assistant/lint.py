"""Design problems in an agent that the validator allows but a person would want to know about.

``flow_config.validate`` answers "will this run"; this answers "will it run well": steps a call cannot
leave, details nothing collects, a flow with no way to end, tools a simulation cannot answer, components
no conversation will ever show. Each finding is one plain sentence naming the node, variable or tool.
What the validator already reports (unreachable nodes, unknown ids) is not repeated here.

The linter reads drafts the model is still building, so it never assumes a field is present or well formed.
"""

from __future__ import annotations

import json
import re

from duet.flows.agents import is_prompt
from duet.flows.flow_config import DEFAULTS, INPUT_COMPONENTS, RUNS_ON_ENTRY, TERMINAL
from duet.flows.mocks import mock_spec
from duet.flows.tools import TEMPLATE

EDGE_KEYS = ("else_edge", "always_edge", "failure_edge")
# An instruction to say a detail back ("read it back"), and one not to.
READ_BACK = re.compile(r"\bread(ing)?\b.{0,40}\bback\b", re.I)
NEGATED = re.compile(r"\b(don['\u2019]t|do not|never|without|not)\b", re.I)


def targets(node: dict) -> list[str]:
    """Every node id this node can move to."""
    out = [e.get("to") for e in node.get("edges") or [] if isinstance(e, dict)]
    out += [(node.get(k) or {}).get("to") for k in EDGE_KEYS]
    return [t for t in out if t]


def _conversation(node: dict) -> bool:
    return node.get("type", "conversation") == "conversation"


def lint(agent: dict) -> list[str]:
    if is_prompt(agent):
        return _unmarked_tool_findings(agent)   # what follows reads steps, and a prompt agent has none
    nodes = {n["id"]: n for n in agent.get("nodes") or [] if isinstance(n, dict) and n.get("id")}
    if not nodes:
        return ["The agent has no nodes yet."]
    found = []
    if not any(n.get("type") in TERMINAL for n in nodes.values()):
        found.append("No end or transfer node: a conversation has no way to finish.")
    for nid, n in nodes.items():
        returns = (n.get("global") or {}).get("go_back_when")   # an aside: the call goes back by itself
        if n.get("type") not in TERMINAL and not targets(n) and not returns:
            found.append(f"Node {nid} has no way out: a conversation that gets there stays there.")
    found += _detail_findings(agent, nodes)
    found += _tool_findings(agent, nodes)
    found += _unmarked_tool_findings(agent)
    found += _channel_findings(agent, nodes)
    found += _input_findings(agent, nodes)
    found += _routing_findings(agent, nodes)
    found += _early_read_back_findings(agent, nodes)
    found += _cut_off_findings(nodes)
    found += _unasked_findings(nodes)
    found += _change_of_mind_findings(nodes)
    found += _failed_step_findings(nodes)
    found += _no_person_findings(nodes)
    found += _done_twice_findings(agent, nodes)
    found += _kept_to_itself_findings(agent, nodes)
    if not agent.get("tests"):
        found.append("The agent has no tests: add a few so changes can be checked by simulation.")
    return found


def _detail_findings(agent: dict, nodes: dict) -> list[str]:
    found = []
    variables = [v for v in agent.get("variables") or [] if isinstance(v, dict)]
    tools = [t for t in agent.get("tools") or [] if isinstance(t, dict)]
    # Filled somehow: collected, extracted, set from a tool's reply or a code node, or known at the start.
    filled = {v["id"] for v in variables if v.get("start_value")}
    for n in nodes.values():
        filled.update(n.get("collects") or [])
        filled.update(n.get("variables") or [])
        filled.update((n.get("response_variables") or {}).keys())
        for c in n.get("components") or []:
            filled.update((c or {}).get("fills") or [])
    for t in tools:
        filled.update((t.get("response_variables") or {}).keys())
    used = {}
    for n in nodes.values():
        for e in n.get("edges") or []:
            for rule in ((e or {}).get("condition") or {}).get("rules") or []:
                if rule:
                    used.setdefault(rule[0], f"a condition on node {n['id']}")
    for t in agent.get("tests") or []:
        for k in ((t or {}).get("expect") or {}).get("values") or {}:
            used.setdefault(k, f"test {t.get('id')}")
    for var, where in used.items():
        if var not in filled:
            found.append(f"Variable {var} is checked in {where} but nothing collects or sets it.")

    # A step that leaves only once a detail is settled must have someone ask for it: a conversation step that
    # collects it, a start value or a tool. An extract node only reads what was already said, so it does not
    # count, and the step would never leave.
    known = {v.get("id") for v in variables}
    supplied = {v["id"] for v in variables if v.get("start_value")}
    supplied.update(k for t in tools for k in (t.get("response_variables") or {}))
    for n in nodes.values():
        supplied.update((n.get("response_variables") or {}).keys())
        if _conversation(n):
            supplied.update(n.get("collects") or [])
    for n in nodes.values():
        if not _conversation(n):
            continue
        for e in n.get("edges") or []:
            cond = (e or {}).get("condition") or {}
            for var in {r[0] for r in cond.get("rules") or [] if r} if cond.get("type") == "equation" else ():
                if var in known and var not in supplied:
                    found.append(f"Node {n['id']} leaves when {var} is settled, but no conversation step collects "
                                 f"{var}: add it to {n['id']}'s collects so the agent asks for it.")
    # A step that collects details but reaches a system step only by a prompt condition stalls whenever the
    # model forgets to move on: it says "let me book that" and nothing runs.
    for n in nodes.values():
        if not _conversation(n) or not n.get("collects"):
            continue
        conds = [((e or {}).get("condition") or {}).get("type") for e in n.get("edges") or []]
        system = [e["to"] for e in n.get("edges") or [] if ((e or {}).get("condition") or {}).get("type") == "prompt"
                  and nodes.get(e.get("to"), {}).get("type") in RUNS_ON_ENTRY]
        if system and "equation" not in conds:
            found.append(f"Node {n['id']} collects {', '.join(n['collects'])} but reaches {system[0]} only by a prompt "
                         f"condition: use an equation on what it collects, or the call stalls when the model forgets.")
    return found


def _unasked_findings(nodes: dict) -> list[str]:
    """A step that collects a detail and leaves once the others are there: a restaurant's step collected a severe allergy, left
    with the name and the number, and could book without asking about it."""
    found = []
    for nid, n in nodes.items():
        collects = n.get("collects") or [] if _conversation(n) else []
        for e in n.get("edges") or [] if collects else ():
            cond = (e or {}).get("condition") or {}
            rules = [r for r in cond.get("rules") or [] if r]
            if cond.get("type") != "equation" or cond.get("match") == "any" or not rules or any(r[1] != "exists" for r in rules):
                continue    # a condition on what a detail is may well be a way out before the rest is asked
            waits_for = {r[0] for r in rules}
            left = [v for v in collects if v not in waits_for]
            if left and waits_for & set(collects):
                found.append(f"Node {nid} collects {', '.join(left)} but goes on to {e.get('to')} without waiting for it, so the caller may "
                             f"never be asked. If it matters, add it to that condition; if it is optional, leave it.")
    return found


def _cut_off_findings(nodes: dict) -> list[str]:
    """A system step whose work done ends the call: a caller who asked for two things ("cancel this one, and book me a
    follow-up") is hung up on after the first."""
    found = []
    for nid, n in nodes.items():
        # Its normal way on is the else edge when it has no other: five of one agent's jobs ended the call unseen (2027-01-01).
        ways = dict.fromkeys(e.get("to") for e in n.get("edges") or [n.get("else_edge")] if isinstance(e, dict))
        ends = ", ".join(to for to in ways if nodes.get(to, {}).get("type") == "end")
        if n.get("type") == "function" and ends:
            found.append(f"Node {nid} leads straight to {ends}, which ends the call: a caller who also wanted something else is cut off. "
                         f"Lead to a step that says what was done and asks if there is anything else, and end from there.")
    return found


def _kept_to_itself_findings(agent: dict, nodes: dict) -> list[str]:
    """A detail the caller is asked for that no request sends and no condition checks. "No pet hair" was asked for and went
    nowhere: every booking was sent with one sentence written in the setup, and read back that way (2027-01-01)."""
    used = set(TEMPLATE.findall(json.dumps(agent, default=str)))
    for n in nodes.values():
        for e in n.get("edges") or []:
            used.update(rule[0] for rule in ((e or {}).get("condition") or {}).get("rules") or [] if rule)
    asked = dict.fromkeys(v for n in nodes.values() for v in n.get("collects") or [] if isinstance(v, str))
    return [f"Detail {v} is asked for, but no request sends it and no condition checks it: the answer stays in the conversation. "
            f"If a request or a person needs it, put it in what that request sends (inside a note, as {{{{{v}}}}}, when the "
            f"system has no field of its own for it)." for v in asked if v not in used]


def _failed_step_findings(nodes: dict) -> list[str]:
    """A system step that goes on to the same step whether it worked or failed: "I've passed this to a person" was the
    next line either way (2026-12-30)."""
    found = []
    for nid, n in nodes.items():
        failed = (n.get("failure_edge") or {}).get("to")
        worked = {e.get("to") for e in n.get("edges") or [] if isinstance(e, dict)} or {(n.get("else_edge") or {}).get("to")}
        handed_over = (nodes.get(failed) or {}).get("type") == "transfer"     # still put through when the preparation failed
        if n.get("type") == "function" and failed and failed in worked and not handed_over:
            found.append(f"Node {nid} goes to {failed} when it works and when it fails: the caller is told it was done either way. "
                         f"Lead the failure to a step that says it could not be done and what they can do instead.")
    return found


def _no_person_findings(nodes: dict) -> list[str]:
    """No way to a person that works at any moment. Someone with a question the agent had no answer to was sent round in
    circles for 14 messages (2026-12-30)."""
    if any(n.get("global") and n.get("type") in ("transfer", "function") for n in nodes.values()):
        return []
    return ["No global transfer: a caller who asks for a person, or asks what the agent cannot answer, has nowhere to go. Add one, or, "
            "when nobody can take over, say in the global prompt where such questions go (a number, a desk) using only what the business gave."]


def _done_twice_findings(agent: dict, nodes: dict) -> list[str]:
    """A step whose detail goes straight into a request that changes something, on a call that stays open afterwards. "Actually,
    make it 2:15" then sends a second one: the dentist's caller had two appointments and heard of one (2026-12-31). A tool
    that asks first is left out: it asks again, with the new detail in the question."""
    changing = {t["id"]: t for t in agent.get("tools") or [] if isinstance(t, dict) and t.get("id") and t.get("changes") and not t.get("ask_first")}
    found = []
    for fid, f in nodes.items():
        tool = changing.get(f.get("tool")) if f.get("type") == "function" else None
        worked = [nodes.get(e.get("to")) or {} for e in f.get("edges") or [] if isinstance(e, dict)]
        # With an ending among its ways, that is where it goes when done; the steps to talk in are for a refusal.
        if not tool or not any(n and _conversation(n) for n in worked) or any(n.get("type") == "end" for n in worked):
            continue
        sent, results = set(TEMPLATE.findall(str(f.get("args") or ""))), {**(tool.get("response_variables") or {}), **(f.get("response_variables") or {})}
        for nid, n in nodes.items():
            asked = [v for v in n.get("collects") or [] if v in sent] if _conversation(n) and fid in targets(n) else []
            looked = {r[0] for e in n.get("edges") or [] for r in ((e or {}).get("condition") or {}).get("rules") or [] if r}
            if asked and results and not looked & set(results):
                found.append(f"Node {nid} goes to {fid} each time {', '.join(asked)} is given, so a caller who corrects it afterwards gets a second "
                             f"one while the first stands. If that would be wrong, put a way out before it for when {next(iter(results))} exists: to a "
                             f"step that sends the change with a tool, to a person, or to a step that says plainly it cannot be changed "
                             f"here. Never to a step that only says the change was noted: nothing is sent there, and the caller is told "
                             f"it was. If a second one is fine because it replaces the first (a message, a call back), say so in the "
                             f"tool's description and keep the way straight to it.")
    return found


def _change_of_mind_findings(nodes: dict) -> list[str]:
    """A step where the caller says what they want, and no way from one choice to another: "just cancel it", said while a
    freeze was being set up, was answered with "how many months?", and a smell of gas while a time was being picked had no
    way to the safety step (2026-12-30). A choice kept in a detail needs no such way: changing it goes back by itself."""
    def choices_of(n: dict) -> list[str]:
        chosen = [e.get("to") for e in n.get("edges") or [] if ((e or {}).get("condition") or {}).get("type") == "prompt"]
        return [c for c in dict.fromkeys(chosen) if _conversation(n) and c in nodes and nodes[c].get("type") not in TERMINAL]

    def reached(start: str, menus: set[str]) -> set[str]:
        """The steps from there without going through the menu, or another with the same choices ("I couldn't find you: what
        would you like to do?"): those come once the first thing is done, or has failed."""
        seen, todo = set(menus), [start]
        while todo:
            nid = todo.pop()
            if nid in nodes and nid not in seen:
                seen.add(nid)
                todo += targets(nodes[nid])
        return seen - menus

    found = []
    for nid, n in nodes.items():
        choices = choices_of(n)
        if len(choices) < 2:
            continue
        menus = {m for m, other in nodes.items() if len(set(choices) & set(choices_of(other))) > 1}
        lost = [c for c in choices if not nodes[c].get("global") and any(
            c not in (steps := reached(other, menus)) and any(_conversation(nodes[r]) and nodes[r].get("collects") for r in steps)
            for other in choices if other != c)]
        if lost:
            found.append(f"Node {nid} lets the caller choose, but from one of those ways there is none to {', '.join(lost)}: a caller "
                         f"who changes their mind halfway is stuck. Make those steps global, or keep what they want in a detail that decides the way.")
    return found


def _routing_findings(agent: dict, nodes: dict) -> list[str]:
    """Decisions left to the model's judgement that should be rules. Found rebuilding a sales line's agent as a
    flow (2026-12-14): its transfers hung on prompt conditions such as "the lookup has run and the caller said
    yes", and in 9 of 20 test calls the model took the caller's yes to an email read-back as that yes, skipping
    both the lookup and the question. The same agent with a yes/no detail and equation edges did so once."""
    found = []
    # Only ids that cannot be ordinary words: "wants to cancel" is not about a tool called cancel.
    tool_ids = [str(t["id"]) for t in agent.get("tools") or [] if isinstance(t, dict) and "_" in str(t.get("id") or "")]
    for nid, n in nodes.items():
        for e in n.get("edges") or []:
            cond = (e or {}).get("condition") or {}
            if cond.get("type") != "prompt":
                continue
            to, text = e.get("to"), str(cond.get("text") or "")
            # A global transfer is reached by the model's judgement from every step already, so a way out to it adds no risk: "I
            # don't have the number" to a person is what a step should have. All four starters were told off for it (2026-12-31).
            if (nodes.get(to) or {}).get("type") == "transfer" and not nodes[to].get("global"):
                found.append(f"Node {nid} transfers to {to} when the model judges \"{text[:80]}\": ask a yes/no detail "
                             f"(\"Shall I put you through?\") and leave by an equation edge on it, so the transfer needs "
                             f"a clear yes.")
            named = [t for t in tool_ids if re.search(rf"\b{re.escape(t)}\b", text)]
            if named:
                found.append(f"Node {nid}'s condition to {to} names the tool {named[0]}, but the model cannot tell "
                             f"whether a tool ran: run it in a function node on the way, then go on by its result.")
    return found


def _early_read_back_findings(agent: dict, nodes: dict) -> list[str]:
    """A step told to read a detail back although a system step checks it next. A personal email was spelled back
    as if accepted, and only then rejected by the check (strict sales flow, 3 of 6 test calls, 2026-12-18). A detail marked confirm is fine: the engine holds the call in the step until it is confirmed."""
    found = []
    confirmed = {v.get("id") for v in agent.get("variables") or [] if isinstance(v, dict) and v.get("confirm")}
    for nid, n in nodes.items():
        if not _conversation(n) or not n.get("collects") or confirmed & set(n["collects"]):
            continue
        instruction = n.get("instruction")
        text = str(instruction.get("text") or "") if isinstance(instruction, dict) else str(instruction or "")
        told = any(READ_BACK.search(s) and not NEGATED.search(s) for s in re.split(r"(?<=[.!?;:])\s+", text))
        ways_on = [*(n.get("edges") or []), n.get("else_edge")]
        checks = [e["to"] for e in ways_on if isinstance(e, dict)
                  and (nodes.get(e.get("to")) or {}).get("type") in RUNS_ON_ENTRY]
        if told and checks:
            found.append(f"Node {nid} is told to read a detail back, but {checks[0]} runs on it next and may reject "
                         f"it: take the read-back out of {nid}, and mark the checked value for read-back instead.")
    return found


def _tool_findings(agent: dict, nodes: dict) -> list[str]:
    found = []
    used = {n.get("tool") for n in nodes.values()} | {t for n in nodes.values() for t in n.get("tools") or []}
    for t in agent.get("tools") or []:
        if not isinstance(t, dict) or not t.get("id"):
            continue
        if t["id"] not in used:
            found.append(f"Tool {t['id']} is defined but no node uses it.")
        if mock_spec({**t, "url": str(t.get("url") or "")}) is None:
            found.append(f"Tool {t['id']} has no mock reply: simulations cannot reach the steps after it.")
        asked, unsaid = str(t.get("question") or ""), []
        if t.get("ask_first") and asked.strip():
            unsaid = [p for p in t.get("parameters") or {} if p not in TEMPLATE.findall(asked)]
        if unsaid:
            found.append(f"The question of tool {t['id']} does not say {', '.join(unsaid)}, so the customer agrees "
                         "without hearing it.")
    return found


def _unmarked_tool_findings(agent: dict) -> list[str]:
    """A tool that does not say whether it changes something. The engine takes it for a lookup, so a booking may go out
    twice when the caller cuts in. Nothing in the request tells the two apart, so the agent has to say. None of the 11 tools
    that book, cancel or pass something on in five test agents did (2026-12-31)."""
    return [f"Tool {t['id']} does not say whether it changes something outside the conversation, so it is treated as a lookup and may be "
            f"sent twice. Set changes to true if it books, cancels, saves or passes something on (or ask_first, to get a yes before it), "
            f"and to false if it only looks something up."
            for t in agent.get("tools") or [] if isinstance(t, dict) and t.get("id") and not t.get("ask_first") and t.get("changes") is None]


def _input_findings(agent: dict, nodes: dict) -> list[str]:
    """Duet: buttons, pickers and forms that would not line up with what their step asks for."""
    found = []
    one_at_a_time = ((agent.get("component_inputs") or {}).get("one_at_a_time",
                                                              DEFAULTS["flow"]["component_inputs"]["one_at_a_time"]))
    for nid, n in nodes.items():
        collects = [v for v in n.get("collects") or [] if isinstance(v, str)]
        inputs = [c for c in n.get("components") or [] if isinstance(c, dict) and c.get("type") in INPUT_COMPONENTS]
        variables = {v.get("id"): v for v in agent.get("variables") or [] if isinstance(v, dict)}
        for c in inputs:
            for vid in c.get("fills") or []:
                v = variables.get(vid) or {}
                if v.get("type") == "enum" and len(v.get("options") or []) < 2:
                    found.append(f"Node {nid} component {c.get('id')} offers {vid}, which has "
                                 f"{'one option' if v.get('options') else 'no options'}: give the variable every choice.")
        # The model asks in the order of collects; the screen shows the inputs in their own order.
        shown = [v for c in inputs for v in c.get("fills") or [] if v in collects]
        asked = [v for v in collects if v in shown]
        if one_at_a_time and len(inputs) > 1 and shown != asked:
            found.append(f"Node {nid} shows its inputs in a different order ({', '.join(shown)}) from the order it "
                         f"collects them ({', '.join(asked)}): the agent may ask for one while another is on screen.")
    return found


def _channel_findings(agent: dict, nodes: dict) -> list[str]:
    """Duet: components that no conversation of this agent would ever show."""
    found = []
    channels = agent.get("channels") or DEFAULTS["flow"]["channels"]
    screen = bool(agent.get("screen", DEFAULTS["flow"]["screen"])) and "voice" in channels
    shown_somewhere = False
    for n in nodes.values():
        for c in n.get("components") or []:
            on = (c or {}).get("on") or DEFAULTS["component"]["on"]
            in_chat = on in ("chat", "both") and "chat" in channels
            on_screen = on in ("screen", "both") and screen
            shown_somewhere |= on_screen
            if not (in_chat or on_screen):
                found.append(f"Node {n['id']} component {c.get('id')} is shown {on}, which this agent never has: "
                             f"it runs in {', '.join(channels)}{' with a screen' if screen else ''}.")
    if screen and not shown_somewhere:
        found.append("The agent has a screen, but no component is shown on it: set a component's on to screen or both.")
    return found
