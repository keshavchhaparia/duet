// The new agent dialog (from the rail): blank or from a template.
import { api, problem } from "./api.js";
import { fill, h, icon } from "./dom.js";
import { createAgent } from "./edit.js";
import { field } from "./fields.js";
import { CHANNEL_LABELS, HELPER, state } from "./state.js";
import { flowThumb } from "./thumb.js";

const slug = (text) => String(text).toLowerCase().replace(/\.json$/, "").replace(/[^a-z0-9]+/g, "_")
  .replace(/^_+|_+$/g, "").replace(/^(?=[0-9])/, "agent_");

export function dialog(title, ...content) {
  return openDialog(title, "", content);
}

function openDialog(title, cls, content) {
  const el = h("dialog", { class: `dialog ${cls}`, "aria-label": title }, h("form", { method: "dialog", class: "dialog-body" },
    h("h2", {}, title), content));
  el.addEventListener("close", () => el.remove());
  document.body.append(el);
  el.showModal();
  return el;
}

const discardOk = () => !state.dirty || confirm("Discard your unsaved changes?");

// New agent: pick a starting point (Blank, or a template), then a name. Templates come from the server.
/** An id for a new agent, made from its name and not taken yet ("Front desk" -> front_desk, then front_desk_2). */
function freeId(name) {
  const base = slug(name) || "agent";
  const taken = new Set(state.agents.map((a) => a.id));
  let id = base;
  for (let i = 2; taken.has(id); i++) id = `${base}_${i}`;
  return id;
}

export function newAgentDialog() {
  const name = h("input", { placeholder: "Front desk", required: true, maxlength: 200 });
  const out = h("p", { class: "field-error", role: "alert" });
  const picker = h("div", { class: "tpl-grid", role: "radiogroup", "aria-label": "Start from" }, h("p", { class: "hint" }, "Loading templates..."));
  let chosen = "blank";
  name.addEventListener("input", () => { name.dataset.touched = "1"; });

  const choose = (t, el) => {
    chosen = t.id;
    for (const b of picker.querySelectorAll(".tpl")) b.setAttribute("aria-checked", String(b === el));
    // Until the person types a name, suggest one from the template.
    if (!name.dataset.touched) name.value = t.id === "blank" ? "" : t.title;
  };
  const card = (t) => {
    const el = h("button", { type: "button", class: "tpl", role: "radio", "aria-checked": String(t.id === chosen), onclick: () => choose(t, el) },
      h("div", { class: "tpl-thumb" }, t.id === "blank" ? icon("plus", "icon lg") : flowThumb(t.shape, 240, 84)),
      h("b", {}, t.title), h("span", { class: "hint" }, t.summary),
      h("span", { class: "tpl-chips" }, (t.channels || []).map((c) => h("span", { class: "chip" }, CHANNEL_LABELS[c] || c)),
        t.screen ? h("span", { class: "chip" }, "Screen") : null, t.tests ? h("span", { class: "chip" }, `${t.tests} tests`) : null));
    return el;
  };
  api.templates().then((res) => {
    if (!res.ok) { fill(picker, h("p", { class: "field-error" }, problem(res))); return; }
    fill(picker, res.body.templates.map(card));
  });

  const go = async (ev) => {
    ev.preventDefault();
    if (!name.value.trim()) { out.textContent = "Give it a name."; return; }
    if (!discardOk()) return;
    const err = await createAgent(freeId(name.value), name.value.trim(), chosen);
    if (err) out.textContent = err; else dlg.close();
  };
  const dlg = openDialog("New agent", "wide", [
    h("p", { class: "hint" }, `Start from scratch or from a template. Either way you can change everything after, by hand or with ${HELPER}.`),
    picker,
    h("div", { class: "row tpl-fields" }, field("Name", name)), out,
    h("div", { class: "row end" },
      h("span", { class: "grow" }),
      h("button", { type: "button", class: "ghost", onclick: () => dlg.close() }, "Cancel"),
      h("button", { type: "submit", class: "primary", onclick: go }, "Create agent"))]);
  name.focus();
}
