// Test sets and their cases: open a set, edit its cases, save it as a new version; or generate cases from the
// agent, review the drafts (each shown with what is wrong with it against the agent) and save the ones kept.
import { problem, suite } from "./api.js";
import { add, h, icon, nextId } from "./dom.js";
import { iconButton } from "./fields.js";
import { state, terminal } from "./state.js";
import { COVERAGE_KINDS, KIND_LABELS, MODE_LABELS, coverageView, kindChip, reloadSets, tests, ticks } from "./tests_panel.js";

const CHECK_MS = 500;   // pause after typing before the open set is checked against the agent

const blankCase = (n) => ({ id: `case_${n}`, title: "", kind: "manual", caller: "", facts: {}, persona: "", modes: [],
  start_values: {}, tool_overrides: {}, expect: { outcome: "", values: {} },
  criteria: { success: [], watch_out_for: [], expected_flow: [] } });

// "key: value" lines <-> an object, for facts, start values and expected values.
const dictLines = (d) => Object.entries(d || {}).map(([k, v]) => `${k}: ${v}`).join("\n");
function linesDict(text) {
  const out = {};
  for (const line of text.split("\n")) {
    const at = line.indexOf(":");
    if (at > 0 && line.slice(0, at).trim()) out[line.slice(0, at).trim()] = line.slice(at + 1).trim();
  }
  return out;
}
const listLines = (xs) => (xs || []).join("\n");
const linesList = (text) => text.split("\n").map((x) => x.trim()).filter(Boolean);

/** Errors for one case, from the set's checked errors ("case <id>: ..."). */
const errorsOf = (c, errors) => errors.filter((e) => e.startsWith(`case ${c.id}: `)).map((e) => e.slice(`case ${c.id}: `.length));
const unprefix = (xs) => xs.map((e) => e.replace(/^case [^:]+: /, ""));

// ---- one case's editor ------------------------------------------------------------------------------

function labelled(label, control, hint) {
  control.id ||= nextId("c");
  return h("div", { class: "field" }, h("label", { for: control.id }, label), control, hint ? h("p", { class: "hint" }, hint) : null);
}

function textIn(value, onInput, opts = {}) {
  return h(opts.rows ? "textarea" : "input", { type: opts.rows ? null : "text", rows: opts.rows, value, placeholder: opts.placeholder,
    class: opts.mono ? "mono" : null, spellcheck: opts.mono ? "false" : null, oninput: (ev) => onInput(ev.target.value) });
}

function caseEditor(c, changed) {
  const flow = state.flow;
  const endings = flow.nodes.filter(terminal).map((n) => n.id);
  const set = (fn) => (v) => { fn(v); changed(); };
  const overrides = textIn(Object.keys(c.tool_overrides).length ? JSON.stringify(c.tool_overrides, null, 2) : "", (v) => {
    try {
      c.tool_overrides = v.trim() ? JSON.parse(v) : {};
      overrides.removeAttribute("aria-invalid");
      changed();
    } catch { overrides.setAttribute("aria-invalid", "true"); }
  }, { rows: 3, mono: true, placeholder: '{"book_appointment": {"error": "503"}}' });
  const outcome = h("select", { onchange: (ev) => { c.expect.outcome = ev.target.value; changed(); } },
    h("option", { value: "" }, "Any (not checked)"), endings.map((id) => h("option", { value: id, selected: c.expect.outcome === id }, id)));
  const persona = h("select", { onchange: (ev) => { c.persona = ev.target.value; changed(); } },
    h("option", { value: "" }, "Every persona the run picks"),
    tests.personas.map((p) => h("option", { value: p.id, selected: c.persona === p.id }, p.name)));
  const kind = h("select", { onchange: (ev) => { c.kind = ev.target.value; changed(); } },
    tests.options.kinds.map((k) => h("option", { value: k, selected: c.kind === k }, KIND_LABELS[k] || k)));
  return h("div", { class: "case-edit" },
    h("div", { class: "grid2" },
      labelled("Title", textIn(c.title, set((v) => { c.title = v; }))),
      labelled("Id", textIn(c.id, set((v) => { c.id = v; }), { mono: true }))),
    labelled("Caller's goal and script", textIn(c.caller, set((v) => { c.caller = v; }), { rows: 3 }),
      "Second person, with the moment each twist happens: \"You want a cleaning on Tuesday. When asked your name, say...\""),
    h("div", { class: "grid2" },
      labelled("Facts", textIn(dictLines(c.facts), set((v) => { c.facts = linesDict(v); }), { rows: 3, mono: true, placeholder: "caller_name: Ana Ruiz" }),
        "One variable: value per line. Given when asked."),
      labelled("Start values", textIn(dictLines(c.start_values), set((v) => { c.start_values = linesDict(v); }), { rows: 3, mono: true }),
        "Known when the call starts, as a caller id would give.")),
    labelled("Tool overrides", overrides, "JSON: a tool's reply in this case, instead of its mock. {\"error\": ...} makes it fail."),
    h("div", { class: "grid2" },
      labelled("Ends at", outcome),
      labelled("Expected values", textIn(dictLines(c.expect.values), set((v) => { c.expect.values = linesDict(v); }), { rows: 2, mono: true }))),
    labelled("Success criteria", textIn(listLines(c.criteria.success), set((v) => { c.criteria.success = linesList(v); }), { rows: 3 }),
      `One per line, judged. ${weightNote("success")}`),
    labelled("Watch out for", textIn(listLines(c.criteria.watch_out_for), set((v) => { c.criteria.watch_out_for = linesList(v); }), { rows: 2 }),
      `Mistakes that must not happen, one per line. ${weightNote("watch_out_for")}`),
    labelled("Expected flow", textIn(c.criteria.expected_flow.join(", "), set((v) => { c.criteria.expected_flow = v.split(",").map((x) => x.trim()).filter(Boolean); }), { mono: true }),
      `Node ids the conversation must visit, in any order, checked against the path taken. ${weightNote("expected_flow")}`),
    h("div", { class: "grid2" }, labelled("Persona", persona), labelled("Kind", kind)),
    h("div", { class: "field" }, h("span", { class: "label" }, "Modes"),
      ticks(tests.options.modes.map((m) => [m, MODE_LABELS[m]]), c.modes, (next) => { c.modes = next; changed(true); }),
      h("p", { class: "hint" }, "None ticked: every mode the run picks.")));
}

const weightNote = (part) => `Weight ${tests.options.weights[part]}.`;

function caseRow(c, i, errors, opts, warnings = []) {
  const open = opts.isOpen(i);
  const errs = errorsOf(c, errors).concat(c.errors || []);
  const warns = errorsOf(c, warnings).concat(c.warnings || []);
  const review = c.review || [];
  const head = h("button", { type: "button", class: "case-head", "aria-expanded": open ? "true" : "false", onclick: () => opts.toggle(i) },
    opts.pick ? null : icon("chevron", "icon cv"),
    h("span", { class: "grow case-title" }, c.title || h("i", {}, "Untitled case")),
    errs.length ? h("span", { class: "chip bad" }, icon("alert"), `${errs.length}`) : null,
    !errs.length && warns.length ? h("span", { class: "chip warn", title: "Could grade unfairly" }, icon("alert"), `${warns.length}`) : null,
    kindChip(c.kind),
    c.modes.length ? h("span", { class: "chip" }, c.modes.map((m) => MODE_LABELS[m]).join(", ")) : null,
    c.expect.outcome ? h("span", { class: "chip mono" }, `→ ${c.expect.outcome}`) : null);
  return h("div", { class: `case ${open ? "open" : ""} ${errs.length ? "has-errors" : ""}` },
    h("div", { class: "case-bar" },
      opts.pick ? h("input", { type: "checkbox", checked: opts.picked(i), "aria-label": `Keep ${c.title || "this case"}`,
        onchange: (ev) => opts.pick(i, ev.target.checked) }) : null,
      head,
      opts.remove ? iconButton("trash", "Remove this case", () => opts.remove(i)) : null),
    errs.length && (open || opts.pick) ? h("ul", { class: "case-errors" }, errs.map((e) => h("li", {}, e))) : null,
    warns.length && (open || opts.pick) ? h("ul", { class: "case-warnings" }, warns.map((e) => h("li", {}, e))) : null,
    review.length && open ? h("p", { class: "hint case-review" }, h("b", {}, "The reviewer fixed: "), review.join(" ")) : null,
    open ? caseEditor(c, opts.changed) : (opts.pick && c.caller ? h("p", { class: "hint case-sum" }, c.caller) : null));
}

// ---- the open set --------------------------------------------------------------------------------

let checkTimer = null;
function scheduleCheck(rerender) {
  clearTimeout(checkTimer);
  checkTimer = setTimeout(async () => {
    const set = tests.set;
    if (!set) return;
    const res = await suite.check(tests.agentId, set.cases);
    if (tests.set !== set || !res.ok) return;
    tests.setErrors = res.body.errors;
    tests.setWarnings = res.body.warnings || [];
    rerender();
  }, CHECK_MS);
}

async function openSet(setId, rerender) {
  if (tests.setDirty && !confirm("Discard the unsaved changes to this set?")) return;
  const res = await suite.set(setId);
  if (!res.ok) { alert(problem(res)); return; }
  Object.assign(tests, { setId, set: res.body, setDirty: false, setErrors: [], setWarnings: [], openCase: null, gen: null,
    coverage: null });
  rerender();
  scheduleCheck(rerender);
  const cov = await suite.coverage(setId);
  if (tests.setId !== setId) return;
  tests.coverage = cov.ok ? cov.body : { error: problem(cov) };
  rerender();
}

async function saveSet(rerender) {
  const s = tests.set;
  const body = { name: s.name, description: s.description, cases: s.cases };
  const res = s.id ? await suite.saveSet(s.id, body) : await suite.createSet(tests.agentId, { ...body, kind: s.kind || "manual" });
  if (!res.ok) { tests.setErrors = res.body.errors || [problem(res)]; return rerender(); }
  await reloadSets();
  tests.setDirty = false;
  await openSet(res.body.id, rerender);
}

async function deleteSet(rerender) {
  if (!confirm(`Delete the set "${tests.set.name}"? Runs that used it keep their results.`)) return;
  const res = await suite.deleteSet(tests.set.id);
  if (!res.ok) { alert(problem(res)); return; }
  Object.assign(tests, { setId: null, set: null, setDirty: false });
  await reloadSets();
  rerender();
}

function setEditor(body, rerender) {
  const s = tests.set;
  const changed = (redraw) => { tests.setDirty = true; scheduleCheck(rerender); if (redraw) rerender(); else saveBtn.disabled = false; };
  const saveBtn = h("button", { type: "button", class: "primary small", disabled: !tests.setDirty, onclick: () => saveSet(rerender) }, icon("save"), "Save set");
  const general = tests.setErrors.filter((e) => !e.startsWith("case "));
  add(body,
    h("div", { class: "row set-bar" },
      h("button", { type: "button", class: "ghost small", onclick: () => {
        if (tests.setDirty && !confirm("Discard the unsaved changes to this set?")) return;
        Object.assign(tests, { setId: null, set: null, setDirty: false }); rerender();
      } }, icon("back"), "All sets"),
      h("span", { class: "grow" }),
      s.id && s.kind !== "imported" ? h("button", { type: "button", class: "ghost small danger", onclick: () => deleteSet(rerender) }, icon("trash"), "Delete") : null,
      s.kind !== "imported" ? saveBtn : null),
    labelledName(s, changed),
    s.kind === "imported" ? h("p", { class: "note" }, icon("alert"), "These are the agent file's own tests. Edit them in the agent (Global settings, Tests): this set follows them.") : null,
    general.length ? h("div", { class: "note bad", role: "alert" }, h("ul", {}, general.map((e) => h("li", {}, e)))) : null,
    h("div", { class: "row list-head" }, h("h3", {}, `${s.cases.length} case${s.cases.length === 1 ? "" : "s"}`), h("span", { class: "grow" }),
      tests.setErrors.length ? h("span", { class: "chip bad" }, `${tests.setErrors.length} problem${tests.setErrors.length === 1 ? "" : "s"}`) : h("span", { class: "chip accent" }, icon("check"), "Valid"),
      tests.setWarnings.length ? h("span", { class: "chip warn", title: "Valid, but may grade unfairly: open the cases marked" }, `${tests.setWarnings.length} to look at`) : null,
      s.kind !== "imported" ? h("button", { type: "button", class: "small", onclick: () => startGenerate(rerender, true) }, icon("sparkles"), "Generate into this set") : null,
      h("button", { type: "button", class: "small", onclick: () => {
        s.cases.push(blankCase(s.cases.length + 1)); tests.openCase = s.cases.length - 1; changed(true);
      } }, icon("plus"), "Add case")),
    s.id ? coverageView(tests.coverage, "aims at", s.kind !== "imported" && tests.coverage?.items?.some((i) => !i.by.length)
      ? h("button", { type: "button", class: "small", disabled: tests.setDirty, title: tests.setDirty ? "Save the set first" : "",
        onclick: () => startGenerate(rerender, true, true) }, icon("sparkles"), "Generate for the gaps") : null) : null,
    h("div", { class: "cases" }, s.cases.map((c, i) => caseRow(c, i, tests.setErrors, {
      isOpen: (j) => tests.openCase === j,
      toggle: (j) => { tests.openCase = tests.openCase === j ? null : j; rerender(); },
      remove: (j) => { if (confirm("Remove this case from the set?")) { s.cases.splice(j, 1); tests.openCase = null; changed(true); } },
      changed,
    }, tests.setWarnings))));
}

function labelledName(s, changed) {
  const name = h("input", { type: "text", value: s.name, class: "set-name", "aria-label": "Set name",
    oninput: (ev) => { s.name = ev.target.value; changed(); } });
  const desc = h("input", { type: "text", value: s.description || "", placeholder: "What this set is for (optional)", "aria-label": "Set description",
    oninput: (ev) => { s.description = ev.target.value; changed(); } });
  return h("div", { class: "set-head" }, name, desc);
}

// ---- generation and review -------------------------------------------------------------------------

function startGenerate(rerender, intoOpen = false, gaps = false) {
  tests.gen = { kinds: gaps ? [...COVERAGE_KINDS] : [...tests.options.generate_kinds], perKind: tests.options.per_kind,
    busy: false, error: "", drafts: null, chosen: new Set(), into: intoOpen && tests.set?.id ? tests.set.id : "", open: null, gaps };
  rerender();
  if (gaps) generate(rerender);
}

async function generate(rerender) {
  const g = tests.gen;
  Object.assign(g, { busy: true, error: "", drafts: null });
  rerender();
  const res = await suite.generate(tests.agentId, { kinds: g.kinds, per_kind: g.perKind, set_id: g.into || null,
    gaps: Boolean(g.gaps && g.into) });
  if (tests.gen !== g) return;
  g.busy = false;
  if (!res.ok) { g.error = problem(res); return rerender(); }
  g.drafts = res.body.cases;
  g.chosen = new Set(g.drafts.map((d, i) => (d.errors.length ? null : i)).filter((i) => i !== null));
  rerender();
}

/** Review the case drafted from a conversation a person played, with the same review as generated drafts. */
export function reviewPlayed(draft, into, rerender) {
  tests.gen = { kinds: [], perKind: tests.options.per_kind, busy: false, error: "", drafts: [draft],
    chosen: new Set(draft.errors.length ? [] : [0]), into, open: 0, gaps: false, played: true };
  tests.tab = "sets";
  rerender();
}

async function keepDrafts(rerender) {
  const g = tests.gen;
  const kept = g.drafts.filter((_, i) => g.chosen.has(i)).map(({ errors, warnings, review, ...c }) => c);
  let res;
  if (g.into) {
    const current = await suite.set(g.into);
    if (!current.ok) { g.error = problem(current); return rerender(); }
    res = await suite.saveSet(g.into, { cases: [...current.body.cases, ...kept],
      note: g.played ? "added a played conversation" : `added ${kept.length} generated cases` });
  } else {
    const stamp = new Date().toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
    res = await suite.createSet(tests.agentId, g.played
      ? { name: `Played ${stamp}`, kind: "recorded", cases: kept, description: "Conversations played by a person", note: "played" }
      : { name: `Generated ${stamp}`, kind: "generated", cases: kept,
          description: `Generated: ${g.kinds.map((k) => KIND_LABELS[k]).join(", ")}`, note: "generated" });
  }
  if (!res.ok) { g.error = problem(res); return rerender(); }
  tests.setDirty = false;
  await reloadSets();
  await openSet(res.body.id, rerender);
}

function generator(body, rerender) {
  const g = tests.gen;
  const per = h("input", { type: "number", min: 1, max: 12, value: g.perKind, oninput: (ev) => { g.perKind = Number(ev.target.value) || 1; } });
  const into = h("select", { onchange: (ev) => { g.into = ev.target.value; } },
    h("option", { value: "" }, "A new set"),
    tests.sets.filter((s) => s.kind !== "imported").map((s) => h("option", { value: s.id, selected: g.into === s.id }, s.name)));
  const back = h("div", { class: "row set-bar" },
    h("button", { type: "button", class: "ghost small", onclick: () => { tests.gen = null; rerender(); } }, icon("back"), "Back"),
    h("span", { class: "grow" }));
  if (g.played) {
    add(body, back, h("h3", { class: "view-title" }, "Your conversation, as a test"),
      h("p", { class: "hint" }, "Check the caller's script and what it is graded on, then keep it."),
      h("div", { class: "grid2" }, labelled("Save into", into)),
      g.error ? h("p", { class: "note bad", role: "alert" }, g.error) : null);
  } else {
    const kindToggle = (k) => h("button", { type: "button", class: `toggle-chip${g.kinds.includes(k) ? " on" : ""}`, "aria-pressed": String(g.kinds.includes(k)),
      disabled: g.busy, onclick: () => { g.kinds = g.kinds.includes(k) ? g.kinds.filter((x) => x !== k) : [...g.kinds, k]; rerender(); } }, KIND_LABELS[k]);
    add(body,
      back,
      h("h3", { class: "view-title" }, g.gaps ? "Generate for the gaps" : "Generate tests"),
      h("p", { class: "hint" }, g.gaps ? "Only what this set does not cover yet." : "Cases are written from the saved agent and reviewed. Nothing is saved until you keep it."),
      g.drafts && !g.busy ? null : h("div", { class: "gen-form" },
        h("div", { class: "field" }, h("span", { class: "label" }, "What to test"), h("div", { class: "chip-toggles" }, tests.options.generate_kinds.map(kindToggle))),
        h("div", { class: "grid2" }, labelled("Tricky callers per kind", per, "corrections, vague answers, abuse"), labelled("Save into", into))),
      h("div", { class: "row end" }, h("button", { type: "button", class: g.drafts ? "" : "primary", disabled: g.busy || !g.kinds.length,
        onclick: () => generate(rerender) }, icon("sparkles"), g.busy ? "Writing cases..." : (g.drafts ? "Generate again" : "Generate"))),
      g.busy ? h("div", { class: "gen-busy", "aria-live": "polite" }, h("span", { class: "spin" }), "Writing and reviewing each case. This takes a few minutes.") : null,
      g.error ? h("p", { class: "note bad", role: "alert" }, g.error) : null);
  }
  if (!g.drafts) return;
  const bad = g.drafts.filter((d) => d.errors.length).length;
  const warned = g.drafts.filter((d) => !d.errors.length && d.warnings?.length).length;
  add(body,
    h("div", { class: "row list-head" },
      h("h3", {}, `Review ${g.drafts.length} draft${g.drafts.length === 1 ? "" : "s"}`), h("span", { class: "grow" }),
      bad ? h("span", { class: "chip bad" }, `${bad} with problems`) : null,
      warned ? h("span", { class: "chip warn" }, `${warned} to look at`) : null,
      h("button", { type: "button", class: "primary small", disabled: !g.chosen.size, onclick: () => keepDrafts(rerender) },
        icon("save"), `Keep ${g.chosen.size}`)),
    bad || warned ? h("p", { class: "hint" }, "Open a draft to fix or check it. Ones with problems start unticked.") : null,
    h("div", { class: "cases" }, g.drafts.map((c, i) => caseRow(c, i, [], {
      isOpen: (j) => g.open === j,
      toggle: (j) => { g.open = g.open === j ? null : j; rerender(); },
      pick: (j, on) => { on ? g.chosen.add(j) : g.chosen.delete(j); rerender(); },
      picked: (j) => g.chosen.has(j),
      changed: async () => {
        // Re-check the edited draft on its own, so its problems update as it is fixed.
        const res = await suite.check(tests.agentId, [c]);
        if (res.ok) { c.errors = unprefix(res.body.errors); c.warnings = unprefix(res.body.warnings || []); }
      },
    }))));
}

// ---- the list of sets ------------------------------------------------------------------------------

export function renderSets(body, rerender) {
  if (tests.gen) return generator(body, rerender);
  if (tests.set) return setEditor(body, rerender);
  add(body,
    h("div", { class: "row list-head" }, h("h3", {}, "Test sets"), h("span", { class: "grow" }),
      h("button", { type: "button", class: "small", onclick: () => {
        Object.assign(tests, { setId: null, set: { id: null, name: "New set", description: "", kind: "manual", cases: [blankCase(1)] },
          setDirty: true, setErrors: [], openCase: 0 });
        rerender();
      } }, icon("plus"), "New set"),
      h("button", { type: "button", class: "primary small", onclick: () => startGenerate(rerender) }, icon("sparkles"), "Generate")),
    tests.sets.length ? h("div", { class: "set-list" }, tests.sets.map((s) => h("button", { type: "button", class: "set-item",
      onclick: () => openSet(s.id, rerender) },
    h("span", { class: "grow" }, h("b", {}, s.name), s.description ? h("span", { class: "hint" }, s.description) : null),
    s.kind ? kindChip(s.kind) : null,
    h("span", { class: "count" }, `${s.cases} case${s.cases === 1 ? "" : "s"}`))))
      : h("div", { class: "empty" }, h("p", {}, "No test sets yet."), h("p", { class: "hint" }, "Generate a set from the agent, write one by hand, or talk to the agent and save the conversation.")));
}
