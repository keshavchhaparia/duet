// A conversation node's components (Duet): buttons, a date picker, a form, a card or a link, shown in a
// chat or on the screen beside a voice call when the conversation enters the node. Input components fill
// variables when submitted, with no model call.
import { api } from "./api.js";
import { h, icon, nextId } from "./dom.js";
import { changed } from "./edit.js";
import { area, checklist, choice, field, iconButton, optionList, text } from "./fields.js";
import { openMenu } from "./menu.js";
import { channels, on, setting, state, varIds } from "./state.js";

const ABOUT = {
  buttons: "Tap one choice; fills one variable.",
  date: "Pick a date; fills one variable.",
  form: "A few fields at once; fills each variable.",
  card: "Shows a title and text.",
  link: "Shows a link to open.",
};
const SHOWN_ON = { chat: "Chat only", screen: "Screen beside a call only", both: "Chat and screen" };
// Where a button's choices come from: the variable's own options, a typed list, or another variable's value.
const OPTION_SOURCES = [["variable", "The variable's own options"], ["list", "A list typed here"], ["from", "Another variable's value"]];

const optionSource = (c) => (c.options == null ? "variable" : Array.isArray(c.options) ? "list" : "from");
const VAR_REF = /^\{\{\s*([a-z][a-z0-9_]*)\s*\}\}$/;

function newComponentId(n, type) {
  let i = 1;
  while (n.components.some((c) => c.id === `${type}_${i}`)) i++;
  return `${type}_${i}`;
}

function optionsEditor(c, rerender) {
  const src = optionSource(c);
  const sel = h("select", { "aria-label": "Where the choices come from" },
    OPTION_SOURCES.map(([v, label]) => h("option", { value: v, selected: v === src }, label)));
  sel.addEventListener("change", () => {
    c.options = sel.value === "variable" ? null : sel.value === "list" ? [] : `{{${varIds()[0] || ""}}}`;
    changed(true);
    rerender();
  });
  const parts = [field("Choices", sel)];
  if (src === "list") parts.push(optionList(c, "options", { label: "Choices", hint: "Press Enter after each one." }));
  if (src === "from") {
    const cur = (String(c.options).match(VAR_REF) || [])[1] || "";
    const pick = h("select", { "aria-label": "Variable holding the choices" },
      h("option", { value: "" }, "(pick a variable)"),
      varIds().map((v) => h("option", { value: v, selected: v === cur }, v)));
    pick.addEventListener("change", () => { c.options = `{{${pick.value}}}`; changed(true); });
    parts.push(field("Variable whose value lists the choices", pick,
      "Its value is read when the step is entered, as comma-separated text (a tool's reply, for example)."));
  }
  if (src === "variable") {
    const v = state.flow.variables.find((x) => x.id === c.fills[0]);
    parts.push(h("p", { class: "hint" }, v?.options?.length ? `Choices: ${v.options.join(", ")}`
      : "The first variable it fills needs options (an enum), or pick another source."));
  }
  return parts;
}

function componentBox(n, c, i, rerender) {
  const inputs = state.defaults.input_components;
  const move = (d) => {
    const j = i + d;
    if (j < 0 || j >= n.components.length) return;
    [n.components[i], n.components[j]] = [n.components[j], n.components[i]];
    changed(true);
    rerender();
  };
  const head = h("div", { class: "box-head" },
    h("span", { class: "chip" }, c.type),
    h("input", { class: "mono grow", value: c.id || "", "aria-label": "Component id", placeholder: "id",
      oninput: (ev) => { c.id = ev.target.value; changed(true); } }),
    iconButton("arrowUp", "Move up", () => move(-1)),
    iconButton("arrowDown", "Move down", () => move(1)),
    iconButton("trash", "Remove this component", () => { n.components.splice(i, 1); changed(true); rerender(); }, "ghost icon-only danger"));
  const fields = [h("p", { class: "hint" }, ABOUT[c.type] || "")];
  fields.push(choice(c, "on", Object.entries(SHOWN_ON), { label: "Shown in", fallback: "both", redraw: true }));
  if (inputs.includes(c.type)) {
    fields.push(field("Fills", checklist(varIds(), c.fills || [], (next) => { c.fills = next; changed(true); rerender(); },
      "Add variables under Global settings first.")));
  }
  if (c.type === "buttons") fields.push(...optionsEditor(c, rerender));
  const preview = h("div", { class: "comp-preview", "aria-label": "How it looks in a chat" });
  previews.set(c, preview);
  fields.push(text(c, "title", { label: "Title", placeholder: "Shown above it", redraw: true, hint: "{{variable}} is filled in." }));
  if (c.type === "card" || c.type === "link") fields.push(area(c, "text", { label: "Text", rows: 2 }));
  if (c.type === "link") fields.push(text(c, "url", { label: "URL", placeholder: "https://" }));
  if (channels().includes("voice")) {
    fields.push(text(c, "spoken", { label: "Said on a voice call instead (optional)",
      hint: "On a call with no screen, the agent says this in place of showing it." }));
  }
  return h("div", { class: "box" }, head, fields, h("div", { class: "comp-preview-head" }, "How it looks in a chat"), preview);
}

// ---- the preview: each component drawn by the chat's own renderer, read-only ----------------------------
// The server builds it as a conversation would (POST /preview/{node}), so what shows here is what a person
// sees, choices and labels included. Redrawn a moment after the node changes.
const previews = new Map();   // component -> its preview element, for the node on screen
let previewTimer = null, previewAsked = "", renderer = null, previewNode = null;
// Any edit (a field typed in, a variable's options) may change how it looks.
on("status", () => { if (previewNode && [...previews.values()].some((el) => el.isConnected)) refreshPreviews(previewNode); });

function refreshPreviews(n) {
  previewNode = n;
  clearTimeout(previewTimer);
  previewTimer = setTimeout(async () => {
    const asked = JSON.stringify([n.id, state.flow]);
    if (asked === previewAsked && [...previews.values()].every((el) => el.childElementCount)) return;
    previewAsked = asked;
    const [res, mod] = await Promise.all([api.preview(n.id, state.flow), renderer || import("/static/flows-components.js")]);
    renderer = mod;
    const drawn = new Map((res.ok ? res.body.components : []).map((p) => [p.id, p]));
    for (const [c, el] of previews) {
      if (!el.isConnected) { previews.delete(c); continue; }
      const p = drawn.get(c.id);
      const notes = !res.ok ? [res.body.detail || "The preview could not be made."] : p ? p.notes : [];
      const surface = p?.activity ? new mod.Surfaces(() => {}).show(p.activity).el : null;
      if (surface) surface.inert = true;   // a picture of it: nothing to tap here
      el.replaceChildren(...(surface ? [surface] : []), ...notes.map((t) => h("p", { class: "hint warn-text" }, t)));
    }
  }, 250);
}

/** Whether components show anywhere: in a chat, or on the screen beside a call. */
export const componentsReach = () => channels().includes("chat") || Boolean(setting("screen"));

/** The menu of component types; picking one adds it to the node, then ``after()``. */
export function addComponentMenu(anchor, n, after) {
  openMenu(anchor, state.defaults.component_types.map((type) => [
    `${type[0].toUpperCase()}${type.slice(1)}: ${ABOUT[type]}`,
    () => {
      (n.components ||= []).push({ id: newComponentId(n, type), type, fills: [], title: "", on: "both" });
      changed(true);
      after();
    }]));
}

export function componentsEditor(n, rerender) {
  n.components ||= [];
  const reach = componentsReach();
  const add = (ev) => addComponentMenu(ev.currentTarget, n, rerender);
  return h("div", { class: "components" },
    reach ? null : h("p", { class: "note warn" }, icon("alert"),
      "This agent is voice only with no screen, so components are never shown. Turn on chat or the screen under Agent settings."),
    n.components.map((c, i) => componentBox(n, c, i, rerender)),
    (queueMicrotask(() => refreshPreviews(n)), null),
    h("button", { type: "button", class: "small", onclick: add, id: nextId("add-comp") }, icon("plus"), "Add a component"));
}
