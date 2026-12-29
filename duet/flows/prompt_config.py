"""A prompt agent's whole configuration: a prompt, some tools, and it works.

The simpler of Duet's two kinds of agent. A flow (flow_config.py) is drawn as steps, and code decides which step a
conversation is in. A prompt agent has no steps: the model reads one prompt and decides by itself. Pick it when
there is little to get wrong; pick a flow when the order matters. Asking before a booking works the same in both (asking.py).

    {"kind": "prompt", "id", "name",
     "prompt",                        who the agent is and how it should handle people. {{current_time}} works, and
                                      so does any detail known when the conversation starts
     "first_message",                 what it says first, word for word; empty: the person speaks first
     "tools": [TOOL],                 as in a flow, "ask_first" included. A parameter whose description says "optional"
                                      may be left out; every other one is required
     "endings": [{"id", "type": "end"|"transfer", "when", "say", "destination"}],
                                      how a conversation can finish (default: one, "end_call"). The model picks one
                                      by its "when"; code says "say" and closes or transfers
     "details": [{"id", "description", "type", "options", "start_value"}],
                                      what is worth recording from the conversation (optional)
     "tool_rounds",                   how many times in one reply the model may call tools (default 5)
     "tool_result_chars",             how much of one tool's reply the model reads (default 4000)
     "fallback_line",                 said when the model came back with nothing it could say
     "knowledge_bases", "knowledge_lookup", "channels", "voice", "llm", "timezone", "events", "photos_kept", "messages_kept",
     "style", "chat_style", "rules", "tests", ...    as in a flow (flow_config.py)}

``load_prompt_agent`` returns the agent *compiled*: the same document plus the one-step flow it amounts to
(``nodes``, ``variables``, ``global_prompt``...). Everything that reads an agent by its steps (the agents page, the
test suite, coverage, the simulator) then works on it unchanged, while ``kind`` stays "prompt" and the conversation
itself is run by prompt_conversation.py. Only the document is ever stored; the compiled part is made on loading, so
loading twice gives the same agent.
"""

from __future__ import annotations

import copy

from .flow_config import ID_RE, TERMINAL, VAR_TYPES, ConfigError, validate, with_defaults

STEP = "main"                      # the compiled flow's one step
RECORD, POINT, ANSWER = "record_details", "point_at", "their_answer"    # tools every prompt agent may have (prompt_turn.py)
COMPILED = ("nodes", "start_node_id", "variables", "global_prompt", "start_speaker", "knowledge_base_ids")

DEFAULT_ENDING = {"id": "end_call", "type": "end", "when": "the person's request is dealt with, or they want to finish",
                  "say": "Thanks for getting in touch. Goodbye."}
DEFAULTS = {
    "first_message": "",
    "endings": [DEFAULT_ENDING],
    "details": [],
    "tool_rounds": 5,
    "tool_result_chars": 4000,
    "fallback_line": "Sorry, I lost my thread there. Could you say that again?",
}


def load_prompt_agent(raw: dict) -> dict:
    """The compiled agent, every default filled in. Raises ConfigError."""
    errors = prompt_errors(raw)
    if errors:
        raise ConfigError(errors)
    return compiled(raw)


def prompt_errors(raw: dict) -> list[str]:
    """What stops this agent from working, each as advice. A flow's own checks (tools, knowledge, voice) follow
    once the parts only a prompt agent has are right: before that there is no flow to check."""
    return _own_errors(raw) or validate(compiled(raw))


def compiled(raw: dict) -> dict:
    """The document with its defaults and the one-step flow it amounts to. Takes a draft with mistakes in it too, as
    long as its lists are lists of objects."""
    doc = {**copy.deepcopy(DEFAULTS), **{k: copy.deepcopy(v) for k, v in raw.items() if k not in COMPILED}}
    doc["kind"] = "prompt"
    doc["endings"] = [{"type": "end", **e} for e in doc["endings"] or [copy.deepcopy(DEFAULT_ENDING)]]
    doc["tools"] = doc.get("tools") or []
    # Every document given to the agent is used: there is no step to attach one to.
    doc["knowledge_base_ids"] = [k.get("id") for k in doc.get("knowledge_bases") or []]
    variables = _variables(doc)
    main = {"id": STEP, "type": "conversation", "name": "The prompt", "position": {"x": 0, "y": 0},
            "instruction": {"type": "prompt", "text": "Follow the agent's prompt. It has no other steps."},
            "collects": [d.get("id") for d in doc["details"]], "tools": [t.get("id") for t in doc["tools"]],
            "edges": [{"id": f"to_{e.get('id')}", "to": e.get("id"),
                       "condition": {"type": "prompt", "text": e.get("when", "")}} for e in doc["endings"]]}
    return with_defaults({**doc, "variables": variables, "start_node_id": STEP, "global_prompt": doc.get("prompt", ""),
                          "start_speaker": "agent" if str(doc["first_message"]).strip() else "user",
                          "nodes": [main, *(_ending_node(e, i) for i, e in enumerate(doc["endings"]))]})


def tool_filled(doc: dict) -> set[str]:
    """The details a tool's reply fills in (``response_variables``): the model reads them and never writes them."""
    return {v for t in doc.get("tools") or [] for v in t.get("response_variables") or {}}


def _ending_node(e: dict, i: int) -> dict:
    node = {"id": e.get("id"), "type": e.get("type"), "name": str(e.get("id") or "").replace("_", " ").capitalize(),
            "say": e.get("say", ""), "position": {"x": 420, "y": i * 160}}
    return {**node, "destination": e.get("destination", "")} if node["type"] == "transfer" else node


def _variables(doc: dict) -> list[dict]:
    """The details, then what the tools fill, then what only the tests name (a pretend caller's facts)."""
    known = {d.get("id"): d for d in doc["details"]}
    facts = [f for t in doc.get("tests") or [] for f in t.get("facts") or {}]
    more = [v for v in dict.fromkeys([*sorted(tool_filled(doc)), *facts]) if v not in known]
    return [*doc["details"], *({"id": v, "description": str(v).replace("_", " ")} for v in more)]


# ---- what can be wrong with it ---------------------------------------------------------------------

def _own_errors(raw: dict) -> list[str]:
    errors = [f"{key} must be a list" for key in ("tools", "endings", "details", "tests", "knowledge_bases")
              if not (isinstance(raw.get(key) or [], list) and all(isinstance(x, dict) for x in raw.get(key) or []))]
    if errors:
        return errors
    if not str(raw.get("name") or "").strip():
        errors.append("Give the agent a name.")
    if not str(raw.get("prompt") or "").strip():
        errors.append("Write a prompt: say who the agent is and how it should handle people.")
    for key in ("tool_rounds", "tool_result_chars"):
        value = raw.get(key, DEFAULTS[key])
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            errors.append(f"{key} must be a whole number, 1 or more.")
    if not str(raw.get("fallback_line", DEFAULTS["fallback_line"])).strip():
        errors.append("fallback_line is empty: write what the agent says when it has no answer.")
    return errors + _detail_errors(raw) + _ending_errors(raw) + _tool_errors(raw) + _test_errors(raw)


def _id_error(what: str, given, taken: set) -> str | None:
    """Endings and tools are both offered to the model by id, so they share one set of names."""
    if not ID_RE.match(str(given or "")):
        return f"{what}: use small letters, numbers and underscores for its id, like book_repair."
    if given in taken:
        return f"{what}: another tool or ending is already called '{given}'. Give this one its own id."
    if given in (RECORD, POINT, ANSWER, STEP):
        return f"{what}: '{given}' is a name Duet uses itself. Pick another id."
    return None


def _detail_errors(raw: dict) -> list[str]:
    errors, seen = [], set()
    for i, d in enumerate(raw.get("details") or []):
        what, did = f"Detail {d.get('id') or i + 1}", d.get("id")
        if not ID_RE.match(str(did or "")):
            errors.append(f"{what}: use small letters, numbers and underscores for its id, like phone_model.")
        elif did in seen:
            errors.append(f"{what}: it is listed twice.")
        elif did in tool_filled(raw):
            errors.append(f"{what}: a tool already fills this in from its reply. Remove it here, or in the tool.")
        seen.add(did)
        if not str(d.get("description") or "").strip():
            errors.append(f"{what}: describe it, so the agent knows what to listen for.")
        if d.get("type", "text") not in VAR_TYPES:
            errors.append(f"{what}: its type must be one of {', '.join(VAR_TYPES)}.")
        elif d.get("type") == "enum" and not (isinstance(d.get("options"), list) and d["options"]):
            errors.append(f"{what}: list the choices it can have.")
    return errors


def _ending_errors(raw: dict) -> list[str]:
    errors, taken = [], {t.get("id") for t in raw.get("tools") or []}
    for i, e in enumerate(raw.get("endings") or []):
        what = f"Ending {e.get('id') or i + 1}"
        if problem := _id_error(what, e.get("id"), taken):
            errors.append(problem)
        taken.add(e.get("id"))
        if e.get("type", "end") not in TERMINAL:
            errors.append(f"{what}: it either ends the conversation (end) or passes it on (transfer).")
        if not str(e.get("when") or "").strip():
            errors.append(f"{what}: say when the agent should use it.")
        if not str(e.get("say") or "").strip():
            errors.append(f"{what}: write the last thing the agent says.")
        if e.get("type") == "transfer" and not str(e.get("destination") or "").strip():
            errors.append(f"{what}: say where the conversation goes, such as a phone number or a team.")
    return errors


def _tool_errors(raw: dict) -> list[str]:
    errors, seen = [], set()
    for i, t in enumerate(raw.get("tools") or []):
        what = f"Tool {t.get('id') or i + 1}"
        if problem := _id_error(what, t.get("id"), seen):
            errors.append(problem)
        seen.add(t.get("id"))
        parameters = t.get("parameters") or {}
        if not isinstance(parameters, dict) or not all(ID_RE.match(p.lower()) for p in parameters):
            errors.append(f"{what}: name each thing it needs with letters, numbers and underscores, like order_number.")
    return errors


def _test_errors(raw: dict) -> list[str]:
    ends = {e.get("id") for e in raw.get("endings") or [DEFAULT_ENDING]}
    held = {d.get("id") for d in raw.get("details") or []} | tool_filled(raw)
    errors = []
    for t in raw.get("tests") or []:
        what, expect = f"Test {t.get('id') or '(no id)'}", t.get("expect") or {}
        if expect.get("outcome") not in ends:
            errors.append(f"{what}: say which ending it should reach ({', '.join(sorted(map(str, ends)))}).")
        errors += [f"{what}: it checks '{v}', which nothing records. Add it to the details."
                   for v in expect.get("values") or {} if v not in held]
        errors += [f"{what}: '{f}' needs an id in small letters, numbers and underscores."
                   for f in t.get("facts") or {} if not ID_RE.match(str(f))]
    return errors

