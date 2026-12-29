// The Tests area: test sets and their cases (edit, generate, review), eval runs (start one, their history,
// one run's results, one conversation with the judge's reasons and its path lit on the canvas, two runs
// compared) and personas. Talking to the agent yourself is its own drawer (talk_panel.js).
// Its data lives in the test suite (duet/flows/suite, routes in suite_api.py), not in the agent document:
// only runs need the agent saved, since they test its saved version.
import { problem, suite } from "./api.js";
import { reveal } from "./canvas.js";
import { add, h, icon } from "./dom.js";
import { renderPersonas } from "./tests_personas.js";
import { renderRuns } from "./tests_runs.js";
import { renderSets } from "./tests_sets.js";
import { emit, setting, state } from "./state.js";

export const MODE_LABELS = { voice: "Voice", chat: "Chat", screen: "Voice + screen" };
export const KIND_LABELS = {
  happy: "Happy path", branch: "Branch", values: "Choice value", knowledge: "Knowledge", edge: "Edge case",
  tool_failure: "Tool failure", adversarial: "Adversarial", channel: "Channel", imported: "From the agent file",
  manual: "Written by hand", recorded: "Played by a person",
};
// The kinds that come from the agent's definition: "Generate for the gaps" asks for these.
export const COVERAGE_KINDS = ["happy", "branch", "values", "knowledge", "tool_failure"];
const COVERAGE_LABELS = { node: "Steps", edge: "Branches", fail: "Failed calls", option: "Choice values", fact: "Knowledge facts" };
export const CAUSE_LABELS = { agent: "the agent", caller: "the simulated caller", case: "the case itself" };
const TABS = [["sets", "Test sets", "folder"], ["runs", "Runs", "play"], ["personas", "Personas", "users"]];

/** The Tests area's state, reset when another agent is opened. */
export const tests = {
  agentId: null, loading: false, error: "",
  tab: "sets", options: null, personas: [], sets: [],
  setId: null, set: null, setDirty: false, setErrors: [], setWarnings: [], openCase: null,
  coverage: null,     // the open set's coverage report (what its cases aim at)
  runCoverage: null,  // the open run's (what its conversations reached)
  gen: null,          // {kinds, perKind, busy, error, drafts, chosen: Set}
  launch: { sets: [], personas: [], modes: [], runs: 1, tag: "" },
  failureModes: null, fmDirty: false, launching: false,   // launching: the new-run form is open
  runs: [], runId: null, detail: null, convo: null, compareWith: "", compared: null,
  persona: null,      // the persona open for editing (a copy)
};

/** The modes this agent can run in (the server checks the same). */
export function agentModes() {
  const ch = setting("channels");
  return tests.options.modes.filter((m) => (m === "chat" ? ch.includes("chat") : ch.includes("voice") && (m === "voice" || setting("screen"))));
}

/** Load what every tab needs, once per agent. */
async function load(rerender) {
  const agentId = state.agentId;
  Object.assign(tests, { agentId, loading: true, error: "", setId: null, set: null, setDirty: false, gen: null,
    runId: null, detail: null, convo: null, compared: null, failureModes: null, launching: false });
  const [opts, personas, sets, runs, modes] = await Promise.all([suite.options(), suite.personas(), suite.sets(agentId),
    suite.runs(agentId), suite.failureModes(agentId)]);
  if (state.agentId !== agentId) return;
  tests.loading = false;
  const failed = [opts, personas, sets, runs, modes].find((r) => !r.ok);
  if (failed) { tests.error = problem(failed); return rerender(); }
  tests.options = opts.body;
  tests.personas = personas.body.personas;
  tests.sets = sets.body.sets;
  tests.runs = runs.body.runs;
  tests.failureModes = modes.body.failure_modes;
  rerender();
  emit("details");
}

export async function reloadSets() {
  const res = await suite.sets(tests.agentId);
  if (res.ok) tests.sets = res.body.sets;
}

export async function reloadRuns() {
  const res = await suite.runs(tests.agentId);
  if (res.ok) tests.runs = res.body.runs;
  emit("details");
}

export async function reloadPersonas() {
  const res = await suite.personas();
  if (res.ok) tests.personas = res.body.personas;
}

/** Light a conversation's path on the canvas (and clear it with the canvas's own button). ``now``: the step a call is
 * on, marked and brought to the middle once, so the map can still be moved while the call stays there. */
export function lightPath(path, now = null) {
  const p = path || [];
  state.hot = new Set(p);
  state.hotEdges = new Set(p.slice(1).map((x, i) => `${p[i]}>${x}`));
  const moved = now && now !== state.now;
  state.now = now;
  emit("canvas");
  if (moved) reveal(now);
}

// ---- small shared pieces --------------------------------------------------------------------------

export const pct = (x) => (x == null ? "-" : `${Math.round(x * 100)}%`);
export const when = (iso) => (iso ? new Date(iso).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "");
export const kindChip = (kind) => h("span", { class: `chip kind-${kind}` }, KIND_LABELS[kind] || kind);

/** A score as a coloured figure: green at or over the pass score, amber within 0.2 of it, red under. */
export function scoreCell(x, passScore) {
  if (x == null) return h("span", { class: "score none" }, "-");
  const cls = x >= passScore ? "good" : x >= passScore - 0.2 ? "mid" : "low";
  return h("span", { class: `score ${cls}` }, x.toFixed(2));
}

export function rateCell(rate) {
  if (rate == null) return h("span", { class: "score none" }, "-");
  const cls = rate >= 0.9 ? "good" : rate >= 0.6 ? "mid" : "low";
  return h("span", { class: `score ${cls}` }, pct(rate));
}

/** Big numbers in a row: [[value, label], ...]. */
/** What a set aims at, or a run reached: a count per kind of item, and the items nothing covers. */
export function coverageView(report, what, action = null) {
  if (!report) return null;
  if (report.error) return h("p", { class: "note bad" }, report.error);
  const missing = report.items.filter((i) => !i.by.length);
  const groups = Object.entries(report.totals);
  return h("section", { class: "coverage", "aria-label": "Coverage" },
    h("div", { class: "row list-head" }, h("h3", {}, "Coverage"), h("span", { class: "grow" }), action),
    h("div", { class: "cov-totals" }, groups.map(([kind, t]) => h("span", { class: `chip ${t.covered === t.items ? "accent" : t.covered ? "" : "bad"}` },
      `${COVERAGE_LABELS[kind] || kind} ${t.covered}/${t.items}`))),
    missing.length
      ? h("details", { class: "cov-missing" }, h("summary", {}, `${missing.length} thing${missing.length === 1 ? "" : "s"} no case ${what}`),
        h("ul", {}, missing.map((i) => h("li", {}, h("span", { class: "chip" }, COVERAGE_LABELS[i.kind] || i.kind), " ", i.label))))
      : h("p", { class: "hint" }, `Every step, branch, tool failure, choice value and knowledge fact is ${what === "aims at" ? "aimed at by a case" : "reached"}.`));
}

export function statRow(items) {
  return h("div", { class: "stats", style: { gridTemplateColumns: `repeat(${items.length}, 1fr)` } },
    items.map(([v, label]) => h("div", {}, h("b", {}, v), h("span", {}, label))));
}

/** A ticked list of [value, label] pairs; ``chosen`` is replaced through ``onChange``. */
export function ticks(list, chosen, onChange, empty = "Nothing to choose yet.") {
  if (!list.length) return h("p", { class: "hint" }, empty);
  return h("div", { class: "checklist" }, list.map(([value, label, hint]) => {
    const id = `tk-${Math.random().toString(36).slice(2, 9)}`;
    const el = h("input", { type: "checkbox", id, checked: chosen.includes(value),
      onchange: () => onChange(list.map((x) => x[0]).filter((x) => (x === value ? el.checked : chosen.includes(x)))) });
    return h("div", { class: "check" }, el, h("label", { for: id, title: hint || null }, label));
  }));
}

/** Start loading this agent's tests if they are not loaded; whether they are ready. */
export function loadTests(rerender) {
  if (tests.agentId !== state.agentId && !tests.loading) load(rerender);
  return Boolean(tests.options && tests.agentId === state.agentId && !tests.loading) || Boolean(tests.error);
}

export function renderTests(body, rerender) {
  loadTests(rerender);
  const tab = (key, label, iconName) => h("button", { type: "button", role: "tab", class: tests.tab === key ? "on" : "",
    "aria-selected": tests.tab === key ? "true" : "false", onclick: () => { tests.tab = key; rerender(); } }, icon(iconName), label);
  add(body,
    h("div", { class: "panel-head" }, h("span", { class: "type-icon" }, icon("flask")), h("h2", {}, "Tests")),
    h("div", { class: "tabs inner", role: "tablist", "aria-label": "Tests" }, TABS.map(([k, label, ic]) => tab(k, label, ic))));
  if (tests.error) return add(body, h("p", { class: "note bad", role: "alert" }, tests.error));
  if (!tests.options || tests.agentId !== state.agentId) return add(body, h("p", { class: "hint", "aria-busy": "true" }, "Loading tests..."));
  if (tests.tab === "sets") renderSets(body, rerender);
  else if (tests.tab === "personas") renderPersonas(body, rerender);
  else renderRuns(body, rerender);
}
