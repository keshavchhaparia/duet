// Calls: the saved conversations with this agent (duet/history.py). The list shows how each one ended, and the canvas how
// many came to each step and stopped there. One conversation replays: every line of it shows the map, and what the engine
// knew, as they were at that moment. It is read from the same events a live call shows (engine_view.js). Any of them can
// be saved as a test.
import { history, problem, suite } from "./api.js";
import { reveal } from "./canvas.js";
import { add, h, icon } from "./dom.js";
import { engineNow, replay } from "./engine_view.js";
import { blankTest, reviewDraft, testForm } from "./save_test.js";
import { emit, isPrompt, nodeById, state } from "./state.js";
import { lightPath, loadTests, when } from "./tests_panel.js";

const TOP = 5;     // steps listed under "Where people leave"

const blank = () => ({ agentId: null, customers: false, loading: false, error: "", list: [], counts: null,
  call: null, lines: [], at: 0, form: blankTest() });
export const calls = blank();
let redraw = () => {};

const stepName = (id) => nodeById(id)?.name || id;

function showCounts(on) {
  const counts = on && !isPrompt() && calls.counts?.conversations ? calls.counts : null;
  if (state.counts === counts) return;
  state.counts = counts;
  emit("canvas");
}

/** Another drawer was opened: the canvas goes back to how it was, and the list is read again next time. */
export function leaveCalls() {
  if (!calls.agentId) return;
  const lit = calls.call && !isPrompt();
  Object.assign(calls, blank(), { customers: calls.customers });
  showCounts(false);
  if (lit) lightPath([]);
}

async function load() {
  const agentId = state.agentId;
  Object.assign(calls, blank(), { agentId, customers: calls.customers, loading: true });
  redraw();
  const [list, counts] = await Promise.all([history.list(agentId, calls.customers), history.steps(agentId, calls.customers)]);
  if (calls.agentId !== agentId) return;
  const failed = [list, counts].find((r) => !r.ok);
  Object.assign(calls, { loading: false, error: failed ? problem(failed) : "", list: failed ? [] : list.body, counts: failed ? null : counts.body });
  showCounts(true);
  redraw();
}

async function open(id) {
  const res = await history.get(id);
  if (!calls.agentId) return;
  if (!res.ok) { calls.error = problem(res); return redraw(); }
  const lines = replay(res.body.messages, stepName);
  Object.assign(calls, { call: res.body, lines, error: "", form: blankTest() });
  showCounts(false);
  goTo(lines.length - 1);
}

function close() {
  Object.assign(calls, { call: null, lines: [], error: "" });
  if (!isPrompt()) lightPath([]);
  showCounts(true);
  redraw();
}

/** Show the conversation as it stood at one of its lines. */
function goTo(i) {
  calls.at = Math.max(0, Math.min(i, calls.lines.length - 1));
  const at = calls.lines[calls.at]?.at;
  if (at && !isPrompt()) lightPath(at.path, at.node);
  redraw();
}

async function saveAsTest() {
  const { call, form, agentId } = calls;
  Object.assign(form, { drafting: true });
  calls.error = "";
  redraw();
  const res = await suite.callCase(agentId, { note: form.note, set_id: form.into || null, mode: call.channel, path: call.path,
    ended: call.outcome, values: calls.lines.at(-1)?.at.values || {},
    transcript: call.messages.filter((m) => m.role === "user" || m.role === "agent").map(({ role, text }) => ({ role, text })),
    tools: call.messages.filter((m) => m.role === "tool").map((m) => ({ tool: m.kind, args: m.data.arguments, result: m.data.result })) });
  form.drafting = false;
  if (calls.call !== call) return;      // they went on to something else meanwhile
  if (!res.ok) { calls.error = problem(res); return redraw(); }
  reviewDraft(res.body.case, form.into);
}

// ---- the view ------------------------------------------------------------------------------------------

/** How it ended, in words: "Hung up at Pick a time". */
export function endingOf(c, nameOf = stepName, steps = true) {
  if (c.open) return "Still going on";
  const last = c.path.at(-1);
  const at = steps && last ? ` at ${nameOf(last)}` : "";
  return { agent: `Finished${c.outcome ? `: ${nameOf(c.outcome)}` : ""}`, quiet: `Went quiet${at}`, cut_off: `Cut off${at}`,
    person: `${c.channel === "chat" ? "Stopped writing" : "Hung up"}${at}` }[c.ended_how] || "Over";
}

/** Steps people stopped at, the most first: [[id, {reached, left}], ...]. */
export const leaks = (counts) => Object.entries(counts?.steps || {}).filter(([, s]) => s.left).sort(([, a], [, b]) => b.left - a.left);

const length = (c) => {
  const s = Math.round((new Date(c.ended_at) - new Date(c.started_at)) / 1000);
  return c.ended_at ? `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}` : "";
};

function listView() {
  const who = (customers, label) => h("button", { type: "button", class: calls.customers === customers ? "on" : "",
    "aria-pressed": String(calls.customers === customers), onclick: () => { calls.customers = customers; load(); } }, label);
  const top = isPrompt() ? [] : leaks(calls.counts).slice(0, TOP);
  return [
    h("div", { class: "row" }, h("div", { class: "seg small", role: "group", "aria-label": "Whose conversations" }, who(false, "All"), who(true, "Customers only")),
      h("span", { class: "grow" }), h("button", { type: "button", class: "ghost small", onclick: load }, icon("refresh"), "Refresh")),
    calls.error ? h("p", { class: "note bad", role: "alert" }, calls.error) : null,
    calls.loading ? h("p", { class: "hint", "aria-busy": "true" }, "Loading...") : null,
    top.length ? h("section", { class: "calls-left" }, h("h3", {}, "Where people leave"),
      top.map(([id, s]) => h("button", { type: "button", class: "call-row", onclick: () => reveal(id) },
        h("span", { class: "grow" }, stepName(id)), h("span", {}, `${s.left} of ${s.reached}`)))) : null,
    !calls.loading && !calls.error && !calls.list.length ? h("div", { class: "empty" },
      h("p", {}, calls.customers ? "No customer has talked to this agent yet." : "No conversations yet. Call the agent, and it shows here when it is over.")) : null,
    calls.list.length ? h("section", {}, h("h3", {}, "Conversations"), calls.list.map((c) =>
      h("button", { type: "button", class: "call-row", onclick: () => open(c.id) },
        h("span", { class: "grow" }, h("b", {}, endingOf(c, stepName, !isPrompt())),
          h("span", { class: "hint" }, [when(c.started_at), c.channel === "chat" ? "Chat" : "Call", c.test ? "test" : ""].filter(Boolean).join(", "))),
        h("span", {}, length(c))))) : null,
  ];
}

function callView() {
  const c = calls.call, now = calls.lines[calls.at], step = !isPrompt() && now?.at.node ? stepName(now.at.node) : "";
  return [
    h("div", { class: "talk-head" }, h("button", { type: "button", class: "ghost small", onclick: close }, icon("back"), "All"),
      h("span", { class: "grow" }, `${when(c.started_at)}, ${length(c)}`),
      h("button", { type: "button", class: "small", disabled: calls.at <= 0, onclick: () => goTo(calls.at - 1) }, "Back"),
      h("button", { type: "button", class: "small", disabled: calls.at >= calls.lines.length - 1, onclick: () => goTo(calls.at + 1) }, "Next")),
    now ? engineNow(now.at, step) : null,
    h("div", { class: "talk-log" }, calls.lines.length ? null : h("p", { class: "hint" }, "Nothing was said."),
      calls.lines.map((l, i) => h("button", { type: "button", class: `bubble ${l.role}${i === calls.at ? " here" : ""}`,
        "aria-current": i === calls.at ? "step" : null, title: "Show the map at this moment", onclick: () => goTo(i) }, l.text))),
    calls.error ? h("p", { class: "note bad talk-error", role: "alert" }, calls.error) : null,
    h("section", { class: "talk-end", "aria-label": "Save it as a test" }, h("p", { class: "talk-end-title" }, `${endingOf(c, stepName, !isPrompt())}.`),
      loadTests(redraw) && c.messages.some((m) => m.role === "user") ? testForm(calls.form, saveAsTest) : null),
  ];
}

export function renderCalls(body, rerender) {
  redraw = () => { if (state.mode === "calls") rerender(); };
  if (calls.agentId !== state.agentId) queueMicrotask(load);
  if (calls.call) {
    body.classList.add("talk-body");
    const was = document.querySelector(".panel-body .talk-log")?.scrollTop;     // null the first time
    add(body, ...callView());
    requestAnimationFrame(() => {
      const log = body.querySelector(".talk-log"), here = log?.querySelector(".here");
      if (!log) return;
      if (was != null) log.scrollTop = was;
      here?.scrollIntoView({ block: "nearest" });
    });
    return;
  }
  add(body, h("div", { class: "panel-head" }, h("span", { class: "type-icon" }, icon("list")), h("h2", {}, "Calls")), ...listView());
}
