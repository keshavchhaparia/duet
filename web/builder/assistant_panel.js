// Pilot's drawer (duet/flows/assistant/api.py): a chat that builds, edits, tests and explains agents, built
// without markup strings.
//
// It is there in the editor (the rail) and beside the Agents and Knowledge pages (the sidebar). Beside the list
// pages a conversation starts with no agent open; when Pilot opens or creates one (the "agent" event), the
// builder opens that agent with the drawer still showing the same conversation.
//
// The assistant works on the saved agent. While it works the drawer shows what it is doing live: its own
// one-line updates, the steps under them, and a "now" line with the time so far. When a turn ends with a
// draft that validates, the server saves it as a new version; the drawer reloads the agent, lights the nodes
// that changed on the canvas, lists the changes and offers Undo (a revert to the version before). A draft
// with problems is not saved: the drawer says why, and the next message can ask for a fix.
//
// The drawer's elements are built once and moved into the panel whenever it shows, so a half-typed message
// survives switching panels, and a turn keeps streaming while another panel is open. The Pilot workspace
// (workspace.js) shows the same elements full height on its left, beside a preview of the agent.
//
// Pilot's plan (its todo tool) shows as a checklist, and a question it asks with ask_person as a card whose
// answers send themselves as the person's next message.
import { api, assistantApi, problem } from "./api.js";
import { applyView } from "./canvas.js";
import { $, $$, add, fill, h, icon } from "./dom.js";
import { isAgentId, loadAgents, openAgent, save } from "./edit.js";
import { HELPER, agentLink, emit, nodeById, state } from "./state.js";
import { tests } from "./tests_panel.js";

const FRESH_S = 30;   // a replayed event older than this does not move the canvas or reload the agent again
const TOOL_WORDS = {
  read_agent: "Read the agent", read_node: "Read a node", read_knowledge: "Read a knowledge base", read_defaults: "Read the defaults",
  list_agents: "Looked across the agents", read_other_agent: "Read another agent", open_agent: "Opened an agent",
  create_agent: "Started a new agent", check: "Checked the draft", propose: "Proposed changes",
  withdraw: "Withdrew changes", list_proposals: "Listed its changes", simulate: "Ran simulations",
  list_simulations: "Listed simulations", read_simulation: "Read a simulation", show_on_canvas: "Pointed at nodes",
  write_todos: "Updated its plan", task: "Handed part of the work to a helper", ls: "Looked through its guides",
  read_file: "Read a guide", write_file: "Wrote notes", edit_file: "Edited notes", glob: "Searched its guides", grep: "Searched its guides",
};
const NOW_WORDS = {
  read_agent: "Reading the agent", read_node: "Reading the nodes", read_knowledge: "Reading the knowledge base",
  check: "Checking the draft", propose: "Drafting changes", simulate: "Running simulated conversations",
  read_simulation: "Reading a simulation", write_todos: "Planning", task: "A helper is working on part of it",
  read_file: "Reading a guide", ls: "Looking through its guides",
};
const STARTERS = [
  "What does this agent do, step by step?",
  "What edge cases is this agent missing?",
  "Run the tests and fix what fails",
  "Add a test for a caller who corrects their phone number",
];
const HOME_STARTERS = [
  "Which agents have no tests, or failing ones?",
  "Compare the latest test results across my agents",
  "Which agent handles bookings, and how?",
  "Build a new agent for a dental clinic's front desk",
];

const as = {
  sid: null, agent: null, isNew: false, newName: "", events: [], lastSeq: -1, es: null, busy: false,
  status: null, openWork: new Set(), undone: new Set(), composingNew: false, news: false,
  channels: null,   // where customers reach the agent the person asked for on the Pilot home, until it exists
};
let els = null;

const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const duration = (s) => (s < 60 ? `${Math.max(1, Math.round(s))}s` : `${Math.floor(s / 60)}m ${String(Math.round(s % 60)).padStart(2, "0")}s`);
const fresh = (e) => Date.now() / 1000 - e.t < FRESH_S;
const slug = (text) => String(text).toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "").replace(/^(?=[0-9])/, "agent_");

/** For the rail: "busy" while a turn runs, "news" when one finished while the drawer was closed. */
export const assistantBadge = () => (as.busy ? "busy" : as.news ? "news" : "");

// ---- the drawer's elements --------------------------------------------------------------------------

function build() {
  const text = h("textarea", { rows: 2, "aria-label": `Message ${HELPER}` });
  const send = h("button", { type: "button", class: "primary small", title: "Send (Enter)" }, icon("arrowUp"), "Send");
  const stop = h("button", { type: "button", class: "small", title: `Stop ${HELPER}` }, icon("x"), "Stop");
  text.addEventListener("input", () => grow(text));
  text.addEventListener("keydown", (ev) => { if (ev.key === "Enter" && !ev.shiftKey) { ev.preventDefault(); send.click(); } });
  send.addEventListener("click", async () => { if (await sendMessage(text.value)) { text.value = ""; grow(text); } });
  stop.addEventListener("click", () => as.sid && assistantApi.stop(as.sid));
  els = {
    root: h("div", { class: "assistant" }),
    sub: h("span", { class: "hint" }),
    log: h("div", { class: "as-log", "aria-live": "polite" }),
    hint: h("p", { class: "hint as-hint" }),
    text, send, stop,
  };
  const head = h("div", { class: "panel-head" }, h("span", { class: "type-icon" }, icon("sparkle")),
    h("div", { class: "grow" }, h("h2", {}, HELPER), els.sub),
    h("button", { type: "button", class: "ghost icon-only", title: "Build a new agent", "aria-label": "Build a new agent",
      onclick: () => { as.composingNew = !as.composingNew; drawLog(); } }, icon("plus")),
    h("button", { type: "button", class: "ghost icon-only", title: "New conversation (the old one is kept)", "aria-label": "New conversation",
      onclick: () => newConversation() }, icon("message")));
  // The "now" line's clock ticks between events.
  setInterval(() => $$(".as-now [data-since]").forEach((el) => { el.textContent = duration(Date.now() / 1000 - Number(el.dataset.since)); }), 1000);
  add(els.root, head, els.log, h("div", { class: "as-composer" }, text, h("div", { class: "row" }, els.hint, h("span", { class: "grow" }), stop, send)));
}

function grow(t) { t.style.height = "auto"; t.style.height = `${Math.min(t.scrollHeight, 200)}px`; }

/** Show the drawer in the panel body (panel.js calls this when the rail picks the assistant). */
export function renderAssistant(body) {
  if (!els) build();
  as.news = false;
  body.classList.add("as-body");
  // Moving the chat resets its scroll, so it is moved only when it is elsewhere, and then shows the latest.
  if (els.root.parentNode !== body) { body.append(els.root); requestAnimationFrame(() => { els.log.scrollTop = els.log.scrollHeight; }); }
  if (!as.status) loadStatus();
  const here = state.agentId || "";   // "" beside the list pages
  if (as.agent !== here && !as.isNew && !(here === "" && as.home)) connectToAgent(here);
  drawAll();
  setTimeout(() => els.text.focus({ preventScroll: true }), 50);
}

async function loadStatus() {
  const res = await assistantApi.status();
  as.status = res.ok ? res.body : { available: false, hint: problem(res) };
  drawComposer();
}

// ---- sessions and the event stream -------------------------------------------------------------------

/** The agent's latest conversation with Pilot, if any ("": the latest one started beside the list pages). */
export async function connectToAgent(agentId) {
  if (agentId === null || agentId === undefined || (as.isNew && as.busy)) return;   // a new agent being built keeps its drawer
  reset(agentId);
  const res = await assistantApi.sessions(agentId);
  if (as.agent !== agentId) return;
  const latest = res.ok ? res.body.sessions[0] : null;
  if (latest) { as.sid = latest.session; listen(); }
  drawAll();
}

function reset(agentId) {
  as.es?.close();
  Object.assign(as, { sid: null, agent: agentId, isNew: false, newName: "", events: [], lastSeq: -1, es: null, busy: false,
    openWork: new Set(), composingNew: false, home: agentId === "", channels: null });
}

function listen(fresh = false) {
  as.es?.close();
  // After the stream reconnects, the server may have restarted: a turn cut off there ends with an event whose
  // seq can be below what this page saw. So a reconnect reads the whole conversation again from the server.
  if (fresh) { Object.assign(as, { events: [], lastSeq: -1, busy: false }); drawAll(); }
  const es = new EventSource(assistantApi.eventsUrl(as.sid, as.lastSeq));
  let opened = false;
  es.onopen = () => { if (opened) listen(true); opened = true; };
  es.onmessage = (m) => onEvent(JSON.parse(m.data));
  as.es = es;
}

function onEvent(e) {
  if (e.seq <= as.lastSeq) return;
  as.lastSeq = e.seq;
  as.events.push(e);
  if (e.type === "user") as.busy = true;
  if (e.type === "done" || e.type === "error") {
    as.busy = false;
    if (state.mode !== "assistant" && fresh(e)) as.news = true;
  }
  if (e.type === "applied" && e.created) as.isNew = false;   // also when replayed: the agent exists now
  if (e.type === "applied" && fresh(e)) applied(e);
  if (e.type === "ui" && e.action === "focus" && fresh(e)) focusNodes(e.nodes);
  if (e.type === "agent") movedTo(e);
  if (e.type === "tests_saved" && fresh(e)) tests.agentId = null;   // the Tests drawer loads them afresh
  emit("rail");
  emit("pilot");
  drawLog();
  drawComposer();
}

async function newConversation() {
  if (as.busy) return;
  reset(state.agentId || "");
  drawAll();
}

/** Pilot opened or created an agent. A fresh move opens it in the builder, keeping this conversation. */
function movedTo(e) {
  as.agent = e.agent_id;
  as.isNew = e.is_new;
  as.newName = e.is_new ? e.name : "";
  if (!fresh(e) || e.is_new || e.agent_id === state.agentId) return;   // a new agent opens at its first save
  if (state.dirty && !confirm(`${HELPER} opened ${e.name}. Leave this agent? Your unsaved edits here would be lost.`)) return;
  state.dirty = false;
  if (!state.workspace) state.mode = "assistant";
  location.hash = agentLink(e.agent_id);
}

/** What the person is looking at, sent with every message. */
function screen() {
  const sel = state.selected;
  if (state.workspace && state.flow) return { page: "pilot_workspace", agent: state.agentId };
  if (!state.flow) {
    return { page: location.hash.startsWith("#knowledge") ? "knowledge" : "agents", agent: null,
      ...(as.channels ? { new_agent_reaches_customers_by: as.channels } : {}) };
  }
  return {
    page: "builder", agent: state.agentId, side_panel: state.mode, unsaved_changes: state.dirty, problems_shown: state.errors.slice(0, 10),
    selected: !sel ? null : sel.kind === "node" ? { node: sel.id, name: nodeById(sel.id)?.name }
      : { transition_from: sel.node, transition: sel.key },
  };
}

async function sendMessage(text) {
  text = text.trim();
  if (!text || as.busy || !as.status?.available) return false;
  if (!as.isNew && state.flow && state.dirty) {
    if (!confirm(`${HELPER} works on the saved agent. Save your changes first?`)) return false;
    if (!(await save())) return false;
  }
  if (!as.sid) {
    const res = await assistantApi.start(state.agentId ? { agent_id: state.agentId } : { home: true });
    if (!res.ok) { alert(problem(res)); return false; }
    as.sid = res.body.session;
    listen();
  }
  as.busy = true;
  drawComposer();
  const res = await assistantApi.turn(as.sid, text, screen());
  if (!res.ok) { as.busy = false; drawComposer(); alert(problem(res)); return false; }
  return true;
}

/** Have Pilot build a flow from the open prompt agent, as a new agent. Returns why it could not start, or "". */
export async function turnIntoFlow() {
  if (!as.status) await loadStatus();
  if (!as.status.available) return `${HELPER} is not available. ${as.status.hint || ""}`.trim();
  if (as.busy) return `${HELPER} is still working. Try again when it has finished.`;
  if (state.dirty && !(await save())) return "Fix the problems first, so the flow is built from what you see here.";
  const from = state.agentId, taken = new Set(state.agents.map((a) => a.id)), name = `${state.flow.name || from} flow`;
  let id = `${from}_flow`;
  for (let i = 2; taken.has(id); i++) id = `${from}_flow_${i}`;
  state.mode = "assistant";
  emit("rail");
  emit("panel");
  await buildNewAgent(name, id, `Build this new agent as a flow that does the same job as the prompt agent "${from}". `
    + "Read that one first and carry over its tools, documents, endings and tests. Leave it unchanged.");
  return "";
}

async function buildNewAgent(name, id, brief) {
  if (state.dirty && !confirm("Discard your unsaved changes here?")) return;
  const res = await assistantApi.start({ new: { id, name } });
  if (!res.ok) { alert(problem(res)); return; }
  reset(id);
  Object.assign(as, { sid: res.body.session, isNew: true, newName: name });
  listen();
  drawAll();
  await sendMessage(brief);
}

// ---- what a save does on the page ----------------------------------------------------------------------

async function applied(e) {
  if (e.agent_id === state.agentId && state.dirty
      && !confirm(`${HELPER} saved its changes to this agent. Reload it? Your unsaved edits here would be lost.`)) return;
  state.dirty = false;
  if (e.created) as.isNew = false;
  await loadAgents();
  await openAgent(e.agent_id);
  // A new agent is all new: lighting every node says nothing, so only changes to an existing one are lit.
  state.hot = e.created ? new Set() : new Set((e.touched || []).filter((id) => nodeById(id)));
  state.hotEdges = new Set();
  emit("canvas");
  if (e.touched?.length) focusNodes(e.touched);
}

async function undo(e) {
  if (state.dirty && !confirm(`Undo ${HELPER}'s change? Your unsaved edits here would be lost.`)) return;
  const res = await api.revert(e.agent_id, e.undo_to);
  if (!res.ok) { alert(problem(res)); return; }
  as.undone.add(e.seq);
  state.dirty = false;
  await loadAgents();
  await openAgent(e.agent_id);
  state.saveNote = `Undone: version ${e.undo_to} restored as version ${res.body.version}`;
  emit("status");
  drawLog();
}

/** Scroll the canvas to the first of the nodes and light them all. */
function focusNodes(ids) {
  if (!state.flow) return;
  const nodes = (ids || []).map(nodeById).filter(Boolean);
  if (!nodes.length) return;
  state.hot = new Set(nodes.map((n) => n.id));
  const c = $("#canvas").getBoundingClientRect(), p = nodes[0].position, k = state.view.k;
  state.view.x = c.width / 2 - (p.x + 150) * k;
  state.view.y = c.height / 3 - p.y * k;
  applyView();
  emit("canvas");
}

// ---- drawing -------------------------------------------------------------------------------------------

function drawAll() { if (!els) return; drawHead(); drawLog(); drawComposer(); }

function drawHead() {
  const open = state.agents.find((a) => a.id === as.agent);
  els.sub.textContent = as.isNew ? `Building ${as.newName || as.agent} (not saved yet)`
    : state.flow ? (state.flow.name || state.agentId) : open ? `All agents, working on ${open.name}` : "All agents";
}

function drawComposer() {
  if (!els) return;
  const ready = Boolean(as.status?.available);
  els.text.disabled = !ready;
  els.send.disabled = !ready || as.busy;
  els.stop.hidden = !as.busy;
  els.send.hidden = as.busy;
  els.text.placeholder = !ready ? `${HELPER} is not available` : as.busy ? `${HELPER} is working...`
    : state.workspace ? `Ask ${HELPER} to change anything, in your own words`
    : state.flow ? "Ask for a change, a new test, a review, or why a conversation went wrong"
      : "Ask about any agent, compare them, or build a new one";
  els.hint.textContent = !as.status ? "" : !ready ? as.status.hint
    : state.workspace ? `${HELPER} keeps working if you close this tab. Every change can be undone.`
      : as.busy ? "You can keep looking around while it works" : "Enter sends, Shift+Enter adds a line";
}

/** The little markdown the assistant writes (paragraphs, bullets, headings, bold, code) as elements. */
function md(text) {
  const inline = (line) => line.split(/(\*\*[^*]+\*\*|`[^`]+`)/g).filter(Boolean).map((part) =>
    part.startsWith("**") ? h("b", {}, part.slice(2, -2)) : part.startsWith("`") ? h("code", {}, part.slice(1, -1)) : part);
  const out = [];
  let list = null, para = [];
  const flush = () => { if (para.length) out.push(h("p", {}, para.flatMap((l, i) => (i ? [h("br"), ...inline(l)] : inline(l))))); para = []; };
  for (const line of String(text).split("\n")) {
    const li = line.match(/^\s*(?:[-*]|\d+[.)])\s+(.*)/), head = line.match(/^#{1,4}\s+(.*)/);
    if (li) { flush(); if (!list) { list = h("ul"); out.push(list); } list.append(h("li", {}, inline(li[1]))); continue; }
    list = null;
    if (head) { flush(); out.push(h("p", { class: "as-h" }, inline(head[1]))); } else if (!line.trim()) flush(); else para.push(line);
  }
  flush();
  return out;
}

function args(e) { try { return JSON.parse(e.args); } catch { return {}; } }   // a long preview is cut and does not parse

function actLabel(e, n) {
  const a = args(e);
  const guide = (a.file_path || "").match(/\/skills\/([^/]+)\//)?.[1]?.replace(/-/g, " ");
  if (e.name === "read_node") return n === 1 ? `Read ${a.node_id || "a node"}` : `Read ${n} nodes`;
  if (e.name === "read_file" && guide) return n === 1 ? `Read the ${guide} guide` : `Read ${n} guides`;
  if (e.name === "propose") return a.ops ? `Proposed ${plural(a.ops.length, "change")}` : "Proposed changes";
  if (e.name === "simulate") return a.caller ? "Ran a probe conversation" : a.tests?.length ? `Ran ${plural(a.tests.length, "test")}` : "Ran the tests";
  return (TOOL_WORDS[e.name] || e.name) + (n > 1 ? ` x${n}` : "");
}

function turnsOf(events) {   // a turn runs from the person's message to done or error
  const turns = [];
  for (const e of events) {
    if (e.type === "user" || !turns.length) turns.push({ start: e.type === "user" ? e : null, items: [], end: null });
    const t = turns[turns.length - 1];
    if (e.type === "user") continue;
    if (e.type === "done") t.end = e; else t.items.push(e);
    if (e.type === "error") t.end = e;
  }
  return turns;
}

function stepsOf(turn) {   // its own updates, each with the actions under it; text after the last action is the answer
  const steps = [];
  let cur = null;
  const step = () => { cur = { say: "", acts: [] }; steps.push(cur); return cur; };
  for (const e of turn.items) {
    if (e.type === "text") {
      if (!cur || cur.acts.length) step();
      if (cur.say && e.msg && cur.msg && e.msg !== cur.msg) cur.say += "\n\n";   // a new message is a new paragraph
      cur.msg = e.msg;
      cur.say += e.delta;
    }
    else if (e.type === "tool") {
      if (["write_todos", "ask_person"].includes(e.name)) continue;   // shown as the checklist and the question card
      const s = cur || step(), prev = s.acts[s.acts.length - 1];
      if (prev?.e?.name === e.name && !["propose", "simulate", "read_file"].includes(e.name)) prev.n++;
      else s.acts.push({ e, n: 1 });
    } else if (e.type === "draft") {
      (cur || step()).acts.push({ text: `Draft: ${plural(e.changes, "change")}${e.errors.length ? `, ${plural(e.errors.length, "problem")}` : ", no problems"}`, cls: e.errors.length ? "bad" : "ok" });
    } else if (e.type === "simulated") {
      (cur || step()).acts.push({ text: `Tried ${plural(e.total, "pretend conversation")}: ${e.passed} went well`, cls: e.passed === e.total ? "ok" : "bad" });
    }
  }
  const answer = steps.length && !steps[steps.length - 1].acts.length ? steps.pop().say : "";
  return { steps, answer };
}

function nowLine(turn) {
  const last = [...turn.items].reverse().find((e) => !["tool_result", "ui"].includes(e.type));
  if (!last) return "Thinking";
  if (last.type === "status") return last.text;
  if (last.type === "tool") return NOW_WORDS[last.name] || TOOL_WORDS[last.name] || "Working";
  if (last.type === "text") return "Writing";
  return "Working";
}

function noteFor(e) {
  if (e.type === "applied") {
    const head = e.created ? `Created the agent with ${plural(e.changes.length, "change")}.`
      : `Saved ${plural(e.changes.length, "change")} as version ${e.version}.`;
    const undone = as.undone.has(e.seq);
    return h("div", { class: "note ok as-applied" }, h("div", { class: "grow" },
      h("p", {}, head, " ", e.undo_to && !undone ? h("button", { type: "button", class: "link", onclick: () => undo(e) }, "Undo") : null,
        undone ? " Undone." : null),
      h("ul", {}, e.changes.map((c) => h("li", {},
        c.kind === "node" && nodeById(c.id) ? h("button", { type: "button", class: "link", onclick: () => focusNodes([c.id]) }, c.label) : c.label,
        c.why ? h("span", { class: "hint" }, ` ${c.why}`) : null)))));
  }
  if (e.type === "not_applied") {
    return h("div", { class: "note bad" }, h("div", {},
      h("p", {}, `Not saved: ${plural(e.errors.length, "problem")} in the draft. Ask ${HELPER} to fix them, or start a new conversation to drop the draft.`),
      h("ul", {}, e.errors.slice(0, 4).map((x) => h("li", {}, x)))));
  }
  if (e.type === "error") return h("div", { class: "note bad" }, e.text);
  if (e.type === "discarded") return h("div", { class: "note" }, "The unsaved draft was dropped.");
  return null;
}

function turnView(turn, live) {
  const { steps, answer } = stepsOf(turn);
  const key = turn.start?.seq ?? -1, start = turn.start?.t ?? turn.items[0]?.t ?? 0;
  const actions = steps.reduce((n, s) => n + s.acts.reduce((m, a) => m + (a.n || 1), 0), 0);
  const open = live || as.openWork.has(key);
  const work = steps.length ? h("div", { class: `as-work ${open ? "open" : ""}` },
    live ? null : h("button", { type: "button", class: "as-work-head", "aria-expanded": String(open),
      onclick: () => { as.openWork.has(key) ? as.openWork.delete(key) : as.openWork.add(key); drawLog(); } },
    icon("chevron"), `Worked for ${duration((turn.end?.t || start) - start)}, ${plural(actions, "step")}`),
    h("div", { class: "as-work-body" }, steps.map((s) => h("div", { class: "as-step" }, s.say.trim() ? md(s.say) : null,
      s.acts.length ? h("div", { class: "as-acts" }, s.acts.map((a) => h("span", { class: `chip ${a.cls || ""}` }, a.text || actLabel(a.e, a.n)))) : null)))) : null;
  const now = live ? h("div", { class: "as-now" }, h("span", { class: "spin", "aria-hidden": "true" }), h("span", {}, nowLine(turn)),
    h("span", { class: "hint", dataset: { since: String(start) } }, duration(Date.now() / 1000 - start))) : null;
  const plan = [...turn.items].reverse().find((e) => e.type === "plan");
  const question = turn.items.find((e) => e.type === "question");
  return h("div", { class: "as-turn" }, turn.start ? h("div", { class: "as-user" }, turn.start.text) : null,
    plan?.items.length ? planView(plan.items, live) : null, work, now,
    answer.trim() ? h("div", { class: "as-answer" }, h("div", { class: "as-who" }, icon("sparkle"), HELPER), md(answer)) : null,
    question ? questionView(question, !live && key === (lastTurn()?.start?.seq ?? -1)) : null, turn.items.map(noteFor));
}

/** Pilot's plan as a checklist: done, being done now, still to do. */
function planView(items, live) {
  const tick = (status) => h("span", { class: `as-tick ${status === "completed" ? "done" : status === "in_progress" && live ? "now" : ""}`,
    "aria-hidden": "true" }, status === "completed" ? icon("check") : null);
  const said = { completed: "Done: ", in_progress: live ? "Doing now: " : "Started: ", pending: "To do: " };
  return h("ul", { class: "as-plan", "aria-label": `${HELPER}'s plan` }, items.map((t) => h("li", { class: t.status },
    tick(t.status), h("span", {}, h("span", { class: "visually-hidden" }, said[t.status] || ""), t.text))));
}

/** A question from ask_person; its answers send themselves while it is the last thing said. */
function questionView(e, open) {
  return h("div", { class: "as-question", role: "group", "aria-label": `${HELPER} asks` },
    h("p", {}, h("b", {}, "One question: "), e.text),
    e.options.length ? h("div", { class: "as-options" }, e.options.map((o) => h("button", { type: "button", class: "small",
      disabled: !open || as.busy, onclick: () => sendMessage(o) }, o))) : null,
    open ? h("p", { class: "hint" }, "Or type your own answer below.") : null);
}

const lastTurn = () => { const t = turnsOf(as.events); return t[t.length - 1]; };

function newAgentForm() {
  const name = h("input", { placeholder: "Riverside Plumbing receptionist" });
  const brief = h("textarea", { rows: 8, placeholder: "Describe the agent like you would to a colleague, or paste the prompt of a single-prompt agent: the business, why people get in touch, what to collect, the tools, how conversations end." });
  const out = h("p", { class: "field-error", role: "alert" });
  const go = () => {
    const id = slug(name.value);
    if (!name.value.trim() || !brief.value.trim()) { out.textContent = "Give it a name and a description."; return; }
    if (!isAgentId(id) || state.agents.some((a) => a.id === id)) { out.textContent = `Pick another name: ${id || "that"} is taken or not usable as an id.`; return; }
    as.composingNew = false;
    buildNewAgent(name.value.trim(), id, brief.value.trim());
  };
  return h("div", { class: "box as-new" }, h("b", {}, "Build a new agent"),
    h("p", { class: "hint" }, `${HELPER} builds the whole flow with tests, runs them, and saves it when the draft is clean.`),
    h("label", { class: "label" }, "Name", name), h("label", { class: "label" }, "Description or prompt", brief), out,
    h("div", { class: "row end" }, h("button", { type: "button", class: "ghost", onclick: () => { as.composingNew = false; drawLog(); } }, "Cancel"),
      h("button", { type: "button", class: "primary", onclick: go }, "Build it")));
}

function drawLog() {
  if (!els) return;
  drawHead();
  const box = els.log, stick = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
  if (as.composingNew) { fill(box, newAgentForm()); return; }
  if (!as.events.length) {
    fill(box, h("div", { class: "empty as-empty" },
      h("p", {}, h("b", {}, "What should we work on?")),
      h("p", {}, state.flow
        ? "It reads the agent, makes the changes, tests them on simulated conversations and saves them when it is done. Every save can be undone."
        : "It sees every agent with its tests. Ask across them, or have it open one and change it: the builder follows it there."),
      h("div", { class: "as-starters" }, (state.flow ? STARTERS : HOME_STARTERS).map((text) => h("button", { type: "button", class: "small", onclick: () => sendMessage(text) }, text)))));
    return;
  }
  const turns = turnsOf(as.events);
  fill(box, turns.map((t, i) => turnView(t, as.busy && i === turns.length - 1)));
  if (stick) box.scrollTop = box.scrollHeight;
}

// ---- for the Pilot home and workspace -------------------------------------------------------------------

/** Start a new conversation from the Pilot home with the person's brief. ``channels``: where customers reach
 *  the agent ("voice", "chat"), passed to Pilot beside the message. Whether it was sent. */
export async function startPilot(text, channels) {
  if (as.busy) return false;
  reset("");
  as.channels = channels;
  if (!as.status) await loadStatus();
  return sendMessage(text);
}

/** The plan's steps not done yet in the latest turn that has a plan, for the preview's "next on the plan". */
export function pendingPlan() {
  const plan = [...as.events].reverse().find((e) => e.type === "plan");
  return plan ? plan.items.filter((t) => t.status !== "completed") : [];
}

/** The newest save Pilot made to the open agent that can still be undone, as a function that undoes it. */
export function lastUndo() {
  const e = [...as.events].reverse().find((x) => x.type === "applied" && x.agent_id === state.agentId);
  return e && e.undo_to && !as.undone.has(e.seq) ? () => undo(e) : null;
}

const DRAFT_EVENTS = ["draft", "applied", "not_applied", "discarded"];   // the draft changed, was saved, or dropped

/** The seq of the last event that changed what the draft is, or -1. */
export const lastDraftSeq = () => [...as.events].reverse().find((e) => DRAFT_EVENTS.includes(e.type))?.seq ?? -1;

/** Pilot's draft while it has changes not saved yet: {doc, touched}, or null once they are saved (or none). */
export async function liveDraft() {
  const last = [...as.events].reverse().find((e) => DRAFT_EVENTS.includes(e.type));
  if (!as.sid || last?.type !== "draft") return null;
  const res = await assistantApi.review(as.sid);
  return res.ok ? { doc: res.body.draft, touched: new Set(res.body.touched || []) } : null;
}

/** Whether Pilot is working, and on which agent ("" when on none yet), for the workspace's top bar. */
export const pilotState = () => ({ busy: as.busy, agent: as.agent, isNew: as.isNew, newName: as.newName });
