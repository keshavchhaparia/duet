// One node card on the canvas: its header, its main text (editable in place), what it collects and
// calls, its components and channel overrides, and its transitions, each with a dot to drag to a node.
import { addComponentMenu, componentsReach } from "./components_editor.js";
import { h, icon } from "./dom.js";
import { addEdge, changed, deleteSelected, openGlobal, select } from "./edit.js";
import { openMenu } from "./menu.js";
import {
  CHANNEL_LABELS, NODE_INFO, NO_SPEECH, condText, isSelected, nodeErrors, state, terminal, varIds, ways,
} from "./state.js";

export const CARD_WIDTH = { conversation: 320, other: 290 };
export const MAX_TEXT_HEIGHT = 160;   // a card's text grows with its content up to this, then scrolls

export function fitText(ta) {
  ta.style.height = "auto";
  ta.style.height = `${Math.min(MAX_TEXT_HEIGHT, ta.scrollHeight + 2)}px`;
}

/** A textarea on the card that edits ``obj[key]`` without redrawing the card (the cursor stays). */
function inlineText(obj, key, placeholder, label) {
  const ta = h("textarea", { class: "inline", rows: 3, placeholder, "aria-label": label });
  ta.value = obj[key] || "";
  ta.addEventListener("input", () => { obj[key] = ta.value; fitText(ta); changed(false); });
  return ta;
}

function part(title, addLabel, onAdd, rows) {
  return h("div", { class: "part" },
    h("div", { class: "part-head" }, h("span", {}, title),
      onAdd ? h("button", { type: "button", class: "add", title: addLabel, "aria-label": addLabel, onclick: onAdd }, icon("plus")) : null),
    rows);
}

function item(glyph, text, onRemove, label) {
  return h("div", { class: "item" }, h("span", { class: "k", "aria-hidden": "true" }, glyph),
    h("span", { class: "txt" }, text),
    onRemove ? h("button", { type: "button", class: "x", title: `Remove ${label}`, "aria-label": `Remove ${label}`, onclick: onRemove }, icon("x")) : null);
}

function pickVariable(n, field, btn) {
  openMenu(btn, [
    ...varIds().filter((v) => !n[field].includes(v)).map((v) => [v, () => { n[field].push(v); changed(true); }]),
    "-", ["New variable...", () => openGlobal("variables")],
  ]);
}

function pickTool(n, btn) {
  openMenu(btn, [
    ...state.flow.tools.filter((t) => !n.tools.includes(t.id)).map((t) => [t.id, () => { n.tools.push(t.id); changed(true); }]),
    "-", ["New function...", () => openGlobal("tools")],
  ]);
}

function wayRow(n, w) {
  const sel = isSelected("edge", n.id, w.key);
  const handle = h("span", { class: `out ${w.e?.to ? "" : "open"}`, dataset: { node: n.id, key: String(w.key) },
    title: "Drag to a node to connect" });
  const remove = (label) => h("button", { type: "button", class: "x", title: `Remove ${label}`, "aria-label": `Remove ${label}`,
    onclick: (ev) => { ev.stopPropagation(); state.selected = { kind: "edge", node: n.id, key: w.key }; deleteSelected(); } }, icon("x"));
  const row = (glyph, body, removable) => h("div", { class: `item way ${sel ? "sel" : ""}`, dataset: { way: String(w.key) } },
    h("span", { class: "k", "aria-hidden": "true" }, glyph), body, removable ? remove(removable) : null, handle);
  if (w.kind === "else") return row("↳", h("span", { class: "txt" }, "Else"), null);
  if (w.kind === "failure") return row("!", h("span", { class: "txt fail" }, "If the call fails"), w.e?.to ? "the failure transition" : null);
  if (w.kind === "always") return row("↻", h("span", { class: "txt" }, "Always, after the caller replies"), "the always transition");
  const c = w.e.condition || {};
  if (c.type === "prompt") {
    const input = h("input", { class: "inline", value: c.text || "", placeholder: "When to take this transition",
      "aria-label": "When to take this transition", dataset: { edgeText: String(w.key) } });
    input.addEventListener("input", () => { c.text = input.value; changed(false); });
    return row("✦", input, "this transition");
  }
  return row("Σ", h("span", { class: "txt mono" }, condText(w.e) || "Add a rule"), "this transition");
}

function overrideChips(n, key) {
  const set = state.flow.channels?.length ? state.flow.channels : state.defaults.flow.channels;
  const own = set.filter((ch) => n[ch]?.[key]);
  if (!own.length) return null;
  return h("div", { class: "chips" }, own.map((ch) => h("span", { class: "chip accent" }, `${CHANNEL_LABELS[ch]} version`)));
}

function componentRows(n) {
  return (n.components || []).map((c) => item(icon(componentIcon(c.type)),
    [h("b", {}, c.type), " ", c.title || c.id || "", h("span", { class: "on" }, c.on || "both")], null));
}

const componentIcon = (type) => ({ buttons: "list", date: "history", form: "braces", card: "message", link: "globe" }[type] || "list");

function body(n) {
  const parts = [];
  if (n.type === "conversation") {
    const st = n.instruction.type === "static_text";
    parts.push(h("div", { class: "nb" }, st ? h("div", { class: "eyebrow" }, "Said word for word") : null,
      inlineText(n.instruction, "text", st ? "The line said word for word" : "What the agent does in this step",
        "Instruction"), overrideChips(n, "instruction")));
    parts.push(part("Collects", "Add a variable it collects", (ev) => pickVariable(n, "collects", ev.currentTarget),
      n.collects.map((v) => item("{}", v, () => { n.collects = n.collects.filter((x) => x !== v); changed(true); }, v))));
    parts.push(part("Functions", "Add a function the model may call", (ev) => pickTool(n, ev.currentTarget),
      n.tools.map((t) => item("ƒ", t, () => { n.tools = n.tools.filter((x) => x !== t); changed(true); }, t))));
    // Shown whenever a chat or a screen can show them, so they can be added from the card.
    if (n.components?.length || componentsReach()) {
      parts.push(part("Components", "Add a component (buttons, a date, a form, a card or a link)",
        (ev) => addComponentMenu(ev.currentTarget, n, () => select({ kind: "node", id: n.id })), componentRows(n)));
    }
  } else if (n.type === "function") {
    parts.push(h("div", { class: "nb" }, item("ƒ", h("b", {}, n.tool || "Pick a function"), null),
      n.speak_during ? h("p", { class: "hint" }, `Says "${n.speak_during}" if it runs long`) : null));
  } else if (n.type === "code") {
    parts.push(h("div", { class: "nb" },
      h("p", { class: "hint" }, `${Object.keys(n.response_variables || {}).length} response variable(s)`,
        n.speak_during ? `, says "${n.speak_during}"` : ""),
      h("button", { type: "button", class: "small", onclick: () => select({ kind: "node", id: n.id }) }, "Edit code")));
  } else if (n.type === "extract") {
    parts.push(part("Variables", "Add a variable it checks", (ev) => pickVariable(n, "variables", ev.currentTarget),
      n.variables.map((v) => item("{}", v, () => { n.variables = n.variables.filter((x) => x !== v); changed(true); }, v))));
  } else if (terminal(n)) {
    const prompted = n.say_type === "prompt";
    const seg = (value, label) => h("button", { type: "button", class: (n.say_type || "line") === value ? "on" : "",
      "aria-pressed": (n.say_type || "line") === value ? "true" : "false",
      onclick: () => { n.say_type = value; changed(true); } }, label);
    const ends = n.type === "transfer" ? "is transferred" : "ends";
    parts.push(h("div", { class: "nb" }, h("div", { class: "seg small", role: "group", "aria-label": "How the line is said" },
      seg("line", "Fixed line"), seg("prompt", "Prompt")),
    inlineText(n, "say", prompted ? `What to say before the conversation ${ends}, as an instruction` : `Line said before the conversation ${ends}`, "Closing line"),
    overrideChips(n, "say"),
    n.type === "transfer" ? h("span", { class: "chip" }, `to ${n.destination || "?"}`) : null));
  }
  if (!terminal(n)) {
    const add = NO_SPEECH.includes(n.type) ? () => addEdge(n, "equation") : (ev) => openMenu(ev.currentTarget, [
      ["Prompt transition", () => addEdge(n, "prompt")], ["Equation transition", () => addEdge(n, "equation")],
      ...(n.always_edge ? [] : [["Always transition", () => {
        n.always_edge = { to: "" }; select({ kind: "edge", node: n.id, key: "always" }); changed(true);
      }]])]);
    parts.push(part("Transitions", "Add a transition", add, ways(n).map((w) => wayRow(n, w))));
  }
  return parts;
}

/** How many saved conversations came to this step and stopped there, while the Calls drawer shows them. */
function came(id) {
  if (!state.counts) return null;
  const { reached = 0, left = 0 } = state.counts.steps[id] || {};
  return h("p", { class: "came" }, reached ? `Reached by ${reached} of ${state.counts.conversations}` : "Never reached",
    left ? h("b", {}, `${left} left here`) : null);
}

export function card(n) {
  const info = NODE_INFO[n.type] || { label: n.type, icon: "message" };
  const errs = nodeErrors(n.id);
  const cls = ["node", `t-${n.type}`, n.type === "conversation" ? "wide" : "",
    isSelected("node", n.id) ? "sel" : "", state.hot.has(n.id) ? "visited" : "", state.now === n.id ? "now" : "", errs.length ? "err" : ""].join(" ");
  const el = h("div", { class: cls, dataset: { id: n.id }, style: { left: `${n.position.x}px`, top: `${n.position.y}px` } },
    state.now === n.id ? h("div", { class: "tag now" }, "The call is here")
      : n.global ? h("div", { class: "tag" }, icon("globe"), "Global") : null,
    h("span", { class: "in", "aria-hidden": "true" }),
    h("div", { class: "nh" }, h("span", { class: "type-icon", "aria-hidden": "true" }, icon(info.icon)),
      h("b", {}, n.name || n.id), h("span", { class: "tname" }, info.label),
      errs.length ? h("span", { class: "badge-err", title: errs.join("\n"), "aria-label": `${errs.length} problem(s)` }, "!") : null),
    came(n.id), body(n));
  return el;
}
