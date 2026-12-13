"""Flow components as A2UI surfaces, and A2UI user actions back as the values they fill.

Targets A2UI 1.0 (createSurface / updateComponents / updateDataModel, "@path" bindings) and its basic
catalog (checked against @a2ui/lit 0.17.1 on 2026-12-12), for any AG-UI client. A2UI moves fast, so a newer
spec version is a deliberate change here. Our own pages draw each activity's ``view`` instead, with the
React components in ui/ (built to web/vendor/duet-ui.js), which look better than the basic catalog allows.

One component (the dicts ``CallRun.show_components`` emits) is one surface:

    buttons  a Row of Buttons, one per option; a tap submits that option
    date     a DateTimeInput (date only) and a "Choose" Button
    form     a TextField per text or number field, a ChoicePicker (chips) per enum or boolean field,
             and a "Submit" Button that stays disabled until every field has a value
    card     a Card with a bold title and its text
    link     a Card with the title, the address and an "Open" Button calling openUrl (http(s) only)

Every input submits with one action, ``submit``, whose context is ``{variable: value}``: that is what
``FlowConversation.submit`` takes, so the round trip needs no per-type code on the way back.
An answered surface is drawn again with the choice shown (the picked button primary, a "You chose"
line); a closed one (the conversation left its step) with a "No longer needed" line. The page makes both
inert. What is open, and whether a submission is accepted, is decided in components.py.

Over AG-UI a surface travels as an ACTIVITY_SNAPSHOT whose activityType is ``a2ui-surface`` and whose
content is ``{"a2ui_operations": [A2UI messages]}``, and a user action comes back in the run input as
``forwardedProps.a2uiAction.userAction``: the convention of AG-UI's own A2UI middleware
(@ag-ui/a2ui-middleware), so an AG-UI client that knows A2UI renders these without Duet code.
"""

from __future__ import annotations

import re

from .components import AlreadyAnswered, ComponentError, Screen  # noqa: F401 (AlreadyAnswered: re-exported)

VERSION = "1.0"
CATALOG_ID = "https://a2ui.org/specification/v1_0/catalogs/basic/catalog.json"
ACTIVITY_TYPE = "a2ui-surface"
OPERATIONS_KEY = "a2ui_operations"
SUBMIT = "submit"           # the one action name every input component sends
VALUES = "/values"          # where a surface keeps what is being filled in: /values/<variable>

_MARKDOWN_PUNCTUATION = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~])")
_WEB_URL = re.compile(r"^https?://", re.IGNORECASE)


# A refused action: the shared errors (components.py), so every surface refuses the same way.
ActionError = ComponentError


# ---- small builders ---------------------------------------------------------------------------

def plain(text) -> str:
    """Text shown as itself: Text components render markdown, and a caller's words or an agent's
    option must not turn into a link or a heading."""
    return _MARKDOWN_PUNCTUATION.sub(r"\\\1", str(text))


def label(option) -> str:
    """How an option reads on screen: enum options are often lower case ("cleaning"); the value sent
    back stays the option itself."""
    text = str(option)
    return text[:1].upper() + text[1:]


def field_name(field: dict) -> str:
    """A field's label on screen. The engine's label is the variable's description, written for the
    model ("best phone number, written as digits only"); the variable's name reads better ("Phone")."""
    return label(field["id"].replace("_", " "))


def _text(cid: str, text: str, variant: str = "body") -> dict:
    return {"id": cid, "component": "Text", "text": text, "variant": variant}


def _button(cid: str, caption: str, action: dict, variant: str = "default", checks: list | None = None) -> list[dict]:
    """A Button and its label (a Button's content is a child component)."""
    button = {"id": cid, "component": "Button", "child": f"{cid}_label", "variant": variant, "action": action}
    if checks:
        button["@checks"] = checks
    return [button, _text(f"{cid}_label", plain(caption))]


def _submit(context: dict) -> dict:
    return {"event": {"name": SUBMIT, "context": context}}


def _path(variable: str) -> dict:
    return {"@path": f"{VALUES}/{variable}"}


def _required(variable: str, name: str) -> dict:
    return {"condition": {"@call": "required", "args": {"value": _path(variable)}}, "message": f"{name} is required"}


def _chosen_line(chosen: dict | None) -> list[dict]:
    if not chosen:
        return []
    return [_text("chosen", "You chose: " + ", ".join(label(v) for v in chosen.values()), "caption")]


def _closed_line() -> list[dict]:
    return [_text("closed", "No longer needed", "caption")]


def _column(head: list[dict], body: list[dict], children: list[str], cid: str = "root") -> list[dict]:
    """A Column (the root, unless inside a Card): an optional title, then the given children."""
    ids = [c["id"] for c in head] + children
    return [{"id": cid, "component": "Column", "children": ids}, *head, *body]


def _card_of(column: list[dict]) -> list[dict]:
    return [{"id": "root", "component": "Card", "child": column[0]["id"]}, *column]


def _title(item: dict) -> list[dict]:
    return [_text("title", f"**{plain(item['title'])}**")] if item.get("title") else []


# ---- one builder per component type: (components, data model) ----------------------------------

def _buttons(item: dict, chosen: dict | None) -> tuple[list[dict], dict]:
    field = item["fields"][0]["id"]
    picked = (chosen or {}).get(field)
    row, parts = [], []
    for i, option in enumerate(item.get("options") or []):
        variant = "primary" if picked is not None and str(picked).lower() == str(option).lower() else "default"
        row.append(f"option_{i}")
        parts += _button(f"option_{i}", label(option), _submit({field: option}), variant)
    extra = _chosen_line(chosen)
    body = [{"id": "options", "component": "Row", "children": row}, *parts, *extra]
    return _column(_title(item), body, ["options"] + [c["id"] for c in extra]), {}


def _date(item: dict, chosen: dict | None) -> tuple[list[dict], dict]:
    field = item["fields"][0]
    fid = field["id"]
    body = [{"id": "picker_row", "component": "Row", "align": "end", "children": ["picker", "choose"]},
            {"id": "picker", "component": "DateTimeInput", "value": _path(fid), "enableDate": True,
             "label": field_name(field), "weight": 1},
            *_button("choose", "Choose", _submit({fid: _path(fid)}), "primary", [_required(fid, field_name(field))]),
            *_chosen_line(chosen)]
    children = ["picker_row"] + (["chosen"] if chosen else [])
    return _column(_title(item), body, children), {fid: str((chosen or {}).get(fid, ""))}


def _choices(field: dict) -> list[str] | None:
    """A field answered by picking: an enum's options, or yes and no."""
    return field["options"] if field["type"] == "enum" else ["yes", "no"] if field["type"] == "boolean" else None


def _form_field(field: dict, chosen: dict | None, name: str) -> tuple[dict, object]:
    """One form input and its starting value: chips for a choice, a text field otherwise. Labels and chip
    captions are plain strings in A2UI (not markdown), so they are not escaped."""
    fid, value = field["id"], (chosen or {}).get(field["id"])
    options = _choices(field)
    if options:
        return ({"id": f"field_{fid}", "component": "ChoicePicker", "label": name, "value": _path(fid),
                 "variant": "mutuallyExclusive", "displayStyle": "chips",
                 "options": [{"label": label(o), "value": o} for o in options]},
                [str(value)] if value is not None else [])
    variant = "number" if field["type"] == "number" else "shortText"
    return ({"id": f"field_{fid}", "component": "TextField", "label": name, "value": _path(fid),
             "variant": variant}, "" if value is None else str(value))


def drawn_as(item: dict) -> str:
    """What a component looks like on screen. A form asking one choice is one tap: buttons, not chips and a
    Submit button. The pages style each kind by it (the activity's ``kind``)."""
    fields = item["fields"]
    one_choice = item["type"] == "form" and len(fields) == 1 and _choices(fields[0])
    return "buttons" if one_choice else item["type"]


def _form(item: dict, chosen: dict | None) -> tuple[list[dict], dict]:
    fields = item["fields"]
    if drawn_as(item) == "buttons":
        return _buttons({**item, "options": _choices(fields[0])}, chosen)
    # One field under a title: the title is its label, not said twice.
    single = len(fields) == 1 and item.get("title")
    head = [] if single else _title(item)
    inputs, data = [], {}
    for field in fields:
        component, data[field["id"]] = _form_field(field, chosen, item["title"] if single else field_name(field))
        inputs.append(component)
    checks = [_required(f["id"], field_name(f)) for f in item["fields"]]
    send = _button("send", "Submit", _submit({f["id"]: _path(f["id"]) for f in item["fields"]}), "primary", checks)
    extra = _chosen_line(chosen)
    children = [c["id"] for c in inputs] + ["send"] + [c["id"] for c in extra]
    return _column(head, [*inputs, *send, *extra], children), data


def _card(item: dict, chosen: dict | None) -> tuple[list[dict], dict]:
    body = [_text("body", plain(item["text"]))] if item.get("text") else []
    return _card_of(_column(_title(item), body, [c["id"] for c in body], "content")), {}


def _link(item: dict, chosen: dict | None) -> tuple[list[dict], dict]:
    url = item.get("url") or ""
    body = [_text("body", plain(item["text"]))] if item.get("text") else []
    # Only web links: a "javascript:" address from a misconfigured agent must not become a button.
    if _WEB_URL.match(url):
        body += [_text("address", url, "caption"),
                 *_button("open", "Open", {"functionCall": {"@call": "openUrl", "args": {"url": url}}}, "primary")]
    top = [c["id"] for c in body if not c["id"].endswith("_label")]
    head = _title(item) or [_text("title", f"**{plain('Link')}**")]
    return _card_of(_column(head, body, top, "content")), {}


BUILDERS = {"buttons": _buttons, "date": _date, "form": _form, "card": _card, "link": _link}


# ---- the public surface -------------------------------------------------------------------------

def surface_id(item: dict) -> str:
    """Unique within a conversation: a node's component, and which visit to its step showed it (``seq``)."""
    seq = item.get("seq", 0)
    return f"{item['node']}.{item['id']}" + (f".{seq}" if seq else "")


def operations(item: dict, chosen: dict | None = None) -> list[dict]:
    """The A2UI messages that draw one component; ``chosen``: what was submitted, for an answered one."""
    components, data = BUILDERS[item["type"]](item, chosen)
    if chosen is None and item.get("closed"):   # a line under the root's children saying it moved on
        root = components[0]
        if "children" in root:
            root["children"] = [*root["children"], "closed"]
            components = [*components, *_closed_line()]
    sid = surface_id(item)
    return [{"version": VERSION, "createSurface": {"surfaceId": sid, "catalogId": CATALOG_ID}},
            {"version": VERSION, "updateComponents": {"surfaceId": sid, "components": components}},
            {"version": VERSION, "updateDataModel": {"surfaceId": sid, "path": VALUES, "value": data}}]


def _offer(options) -> list[dict]:
    return [{"value": o, "label": label(o)} for o in options or []]


def view(item: dict, chosen: dict | None = None) -> dict:
    """What our own pages draw (web/vendor/duet-ui.js): the component as plain data, every label already as
    it reads and a link only if it is a web address, so the page decides nothing. Other AG-UI clients use
    the A2UI operations instead; both come from the same item."""
    kind = drawn_as(item)
    fields = item["fields"]
    options = _choices(fields[0]) if kind == "buttons" and item["type"] == "form" else item.get("options")
    url = item.get("url") or ""
    lone = len(fields) == 1 and bool(item.get("title"))
    return {"surface": surface_id(item), "id": item["id"], "kind": kind,
            "title": item.get("title") or "", "text": item.get("text") or "",
            "url": url if _WEB_URL.match(url) else "",
            "options": _offer(options),
            # a lone field under a title takes the title as its label, as the A2UI form does
            "fields": [{"id": f["id"], "name": item["title"] if lone else field_name(f), "type": f["type"],
                        "options": _offer(_choices(f))} for f in fields],
            "chosen": chosen, "closed": bool(item.get("closed")) and chosen is None}


def activity(item: dict, chosen: dict | None = None) -> dict:
    """The AG-UI activity message for one component: its id, type and content. ``chosen`` defaults to the
    item's own (components.Screen keeps it there); a closed item (the conversation moved on) is drawn inert."""
    chosen = item.get("chosen") if chosen is None else chosen
    content = {OPERATIONS_KEY: operations(item, chosen), "view": view(item, chosen)}
    if chosen is not None:
        content["answered"] = chosen
    elif item.get("closed"):
        content["closed"] = True
    return {"message_id": f"a2ui-surface-{surface_id(item)}", "activity_type": ACTIVITY_TYPE, "content": content}


def answer(action: dict, screen: Screen) -> tuple[dict, dict]:
    """A user action from the page -> (the component it answers, {variable: value} as accepted), the
    component marked answered on ``screen``.

    Refuses an action that is not a submit or names nothing this conversation showed (ActionError),
    one on a component already answered or closed (AlreadyAnswered), and values the component does not
    accept (ComponentError, from components.check_values): the page is not trusted to say what it may set."""
    if not isinstance(action, dict) or action.get("name") != SUBMIT:
        raise ActionError("unknown action")
    item = next((c for c in reversed(screen.items) if surface_id(c) == action.get("surfaceId")), None)
    if item is None or not item["fields"]:
        raise ActionError("that component is not in this conversation")
    context = action.get("context")
    if not isinstance(context, dict):
        raise ActionError("the action carries no values")
    return item, screen.answer(item, context)


# ---- the builder's preview: how a step's components will look ------------------------------------

# Stand-ins for choices only known when the step runs (a {{variable}} a tool fills).
SAMPLE_CHOICES = ["Choice 1", "Choice 2", "Choice 3"]


def preview(flow: dict, node_id: str) -> list[dict]:
    """Each component of a node as a conversation would draw it, read-only, for the builder: [{id, type, on,
    item, activity, notes}] (item: what the shells receive; activity: it drawn as A2UI). ``flow``: a draft with defaults filled in (flow_config.with_defaults). Values are the
    variables' start values; choices that come from a variable not known yet are shown as stand-ins, with
    a note. One broken component gives notes, not an error for the rest."""
    from .graph import DONE, CallState, component_item   # graph is the engine; a2ui only draws

    node = next((n for n in flow["nodes"] if n.get("id") == node_id), None)
    if node is None:
        return []
    st = CallState(flow, channel="chat")
    for v in flow["variables"]:
        if v.get("start_value"):
            st.vars[v["id"]].value, st.vars[v["id"]].status = str(v["start_value"]), DONE
    out = []
    for c in node.get("components") or []:
        entry = {"id": c.get("id"), "type": c.get("type"), "on": c.get("on"), "item": None, "activity": None, "notes": []}
        try:
            item = component_item(st, node_id, c)
            if c["type"] == "buttons" and isinstance(c["options"], str) and not item["options"]:
                item["options"] = SAMPLE_CHOICES
                entry["notes"].append(f"Its choices come from {c['options'].strip()} when the step runs; "
                                      "these stand in for them.")
            entry["notes"] += _choice_notes(item)
            entry["item"], entry["activity"] = item, activity(item)
        except Exception as e:  # a draft mid-edit: say what is missing instead of failing the preview
            entry["notes"].append(f"Cannot be drawn yet: {type(e).__name__}: {e}")
        out.append(entry)
    return out


def _choice_notes(item: dict) -> list[str]:
    """What would make it read badly: choices that are missing, or only one."""
    if item["type"] == "buttons":
        choices = item["options"] or []
        return [] if len(choices) > 1 else ["It has no choices yet." if not choices else "It offers only one choice."]
    return [f"{f['id']} has only one option: add the others to that variable (Global settings, Variables)."
            for f in item["fields"]
            if f["type"] == "enum" and len(f["options"] or []) == 1]
