// The persona library: who plays the caller in a run. Shared by every agent. Traits are the harness's
// (urgency, terseness, politeness, language); the personality adds what traits cannot say.
import { problem, suite } from "./api.js";
import { add, h, icon, nextId } from "./dom.js";
import { reloadPersonas, tests } from "./tests_panel.js";

const TRAIT_LABELS = { urgency: "Urgency", terseness: "Answers", politeness: "Manner", language: "Language" };
const VALUE_LABELS = {
  low: "No hurry", normal: "Normal", high: "In a hurry", terse: "Terse", chatty: "Chatty", curt: "Curt", neutral: "Civil",
  polite: "Warm", plain: "Plain words", everyday: "Everyday", second_language: "Second language",
};

async function savePersona(rerender) {
  const p = tests.persona;
  const res = await suite.savePersona(p.id, p, !p.existing);
  if (!res.ok) { p.errors = res.body.errors || [problem(res)]; return rerender(); }
  await reloadPersonas();
  tests.persona = null;
  rerender();
}

async function deletePersona(p, rerender) {
  if (!confirm(`Delete the persona "${p.name}"? Cases that pin it will need another.`)) return;
  const res = await suite.deletePersona(p.id);
  if (!res.ok) { alert(problem(res)); return; }
  await reloadPersonas();
  tests.persona = null;
  rerender();
}

function editor(body, rerender) {
  const p = tests.persona;
  const input = (key, opts = {}) => {
    const el = h(opts.rows ? "textarea" : "input", { id: nextId("p"), type: opts.rows ? null : "text", rows: opts.rows, value: p[key] || "",
      class: opts.mono ? "mono" : null, disabled: opts.disabled, placeholder: opts.placeholder, oninput: (ev) => { p[key] = ev.target.value; } });
    return h("div", { class: "field" }, h("label", { for: el.id }, opts.label), el, opts.hint ? h("p", { class: "hint" }, opts.hint) : null);
  };
  const traits = Object.entries(tests.options.traits).map(([trait, values]) => {
    const id = nextId("t");
    const cur = p.traits[trait] || tests.options.trait_defaults[trait];
    return h("div", { class: "field" }, h("label", { for: id }, TRAIT_LABELS[trait] || trait),
      h("select", { id, onchange: (ev) => { p.traits[trait] = ev.target.value; } },
        values.map((v) => h("option", { value: v, selected: v === cur }, VALUE_LABELS[v] || v))));
  });
  add(body,
    h("div", { class: "row set-bar" },
      h("button", { type: "button", class: "ghost small", onclick: () => { tests.persona = null; rerender(); } }, icon("back"), "All personas"),
      h("span", { class: "grow" }),
      p.existing ? h("button", { type: "button", class: "ghost small danger", onclick: () => deletePersona(p, rerender) }, icon("trash"), "Delete") : null,
      h("button", { type: "button", class: "primary small", onclick: () => savePersona(rerender) }, icon("save"), "Save persona")),
    p.errors?.length ? h("div", { class: "note bad", role: "alert" }, h("ul", {}, p.errors.map((e) => h("li", {}, e)))) : null,
    h("div", { class: "grid2" }, input("name", { label: "Name" }), input("id", { label: "Id", mono: true, disabled: p.existing })),
    input("description", { label: "Description", placeholder: "One line, shown when choosing personas" }),
    h("div", { class: "grid2" }, traits),
    input("personality", { label: "Personality", rows: 3,
      hint: "Sentences added to the caller's prompt for what the traits cannot say, e.g. \"You ask why a detail is needed before giving it.\"" }));
}

export function renderPersonas(body, rerender) {
  if (tests.persona) return editor(body, rerender);
  add(body,
    h("p", { class: "hint" }, "Every run plays each case once per persona it picks. Real callers are mostly brief and not effusive, and some are in a hurry; a library of patient, polite callers makes an agent look better than it is."),
    h("div", { class: "row list-head" }, h("h3", {}, "Personas"), h("span", { class: "grow" }),
      h("button", { type: "button", class: "small", onclick: () => {
        tests.persona = { id: `persona_${tests.personas.length + 1}`, name: "", description: "", traits: {}, personality: "" };
        rerender();
      } }, icon("plus"), "New persona")),
    h("div", { class: "set-list" }, tests.personas.map((p) => h("button", { type: "button", class: "set-item",
      onclick: () => { tests.persona = { ...structuredClone(p), existing: true }; rerender(); } },
    h("span", { class: "grow" }, h("b", {}, p.name), h("span", { class: "hint" }, p.description)),
    h("span", { class: "traits" }, Object.values(p.traits).filter((v) => !["normal", "neutral", "everyday"].includes(v))
      .map((v) => h("span", { class: "chip" }, VALUE_LABELS[v] || v)))))));
}
