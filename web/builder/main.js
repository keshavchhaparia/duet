// The flow builder: draw an agent's flow on a canvas, edit every setting, save versions, run its tests.
// Small modules with no build step.
// The server API is duet/flows/builder_api.py. A link to #<agent id> opens that agent.
import { api, problem } from "./api.js";
import {
  applyView, centerPosition, drawMinimap, fit, markErrors, markSelection, mountCanvas, organize, renderCanvas, zoomIn, zoomOut,
} from "./canvas.js";
import { assistantBadge } from "./assistant_panel.js";
import { newAgentDialog } from "./dialogs.js";
import { $, $$, fill, h, icon } from "./dom.js";
import { addNode, changed, loadAgents, openAgent, save } from "./edit.js";
import { channelSummary } from "./global_panel.js";
import { renderHome } from "./home.js";
import { leaveKnowledge, renderKnowledge, renderKnowledgeBase } from "./knowledge.js";
import { mountPanel, panelHasFocus, renderPanel } from "./panel.js";
import { mountSidebar, renderSidebar } from "./sidebar.js";
import { HELPER, NODE_INFO, emit, on, setting, state } from "./state.js";
import { tests } from "./tests_panel.js";
import { talkTo } from "./talk_panel.js";

const RAIL = [
  ["settings", "Agent", "bot"], ["assistant", HELPER, "sparkle"], ["talk", "Talk", "message"], ["sim", "Tests", "flask"],
  ["versions", "Versions", "history"], ["website", "Website", "globe"], ["calls", "Calls", "list"],
];

// ---- header ------------------------------------------------------------------------------------------

function renderAgentName() {
  if (state.flow) $("#agentName").value = state.flow.name || state.agentId;
}

// ---- pages: Agents, Knowledge, and the editor, switched by the link -------------------------------------
// ""  the Agents page    "knowledge"  the Knowledge page    "knowledge/<id>"  one knowledge base    "<agent id>"  the editor

let page = "agents";
const atHome = () => document.body.classList.contains("at-home");

function markSection(section) {
  for (const [el, key] of [[$("#toAgents"), "agents"], [$("#toKnowledge"), "knowledge"]]) {
    el.classList.toggle("on", section === key);
    el.setAttribute("aria-current", section === key ? "page" : "false");
  }
}

/** Pilot's drawer beside the list pages. It stays open (or shut) across them and into an agent. */
function setHomePilot(open) {
  state.homePilot = open;
  if (!open && state.mode === "assistant") state.mode = "settings";
  document.body.classList.toggle("pilot-open", open);
  $("#toPilot").setAttribute("aria-pressed", String(open));
  renderPanel();
}

function showHome(view = "agents", kbId = null) {
  const pilot = state.mode === "assistant" || state.homePilot;   // Pilot open in the editor stays open here
  document.body.classList.add("at-home");
  $("#home").hidden = false;
  $("#errList").hidden = true;
  state.agentId = null;   // so following a link back to the same agent opens it afresh
  state.flow = null;
  state.dirty = false;
  page = view;
  markSection(view === "agents" ? "agents" : "knowledge");
  setHomePilot(pilot);
  if (view === "agents") {
    leaveKnowledge();
    renderHome();
    loadAgents();   // fresh "last saved" times; redraws the list when they arrive
  } else if (kbId) renderKnowledgeBase(kbId);
  else renderKnowledge();
}

function leaveHome() {
  leaveKnowledge();
  if (state.homePilot) state.mode = "assistant";   // and Pilot open on the list pages stays open in the editor
  state.homePilot = false;
  document.body.classList.remove("at-home", "pilot-open");
  $("#home").hidden = true;
  markSection("agents");
}

/** Show what the link names; false when it names no known page or agent. */
async function route(hash) {
  const [head, ...rest] = hash.split("/");
  if (!hash) showHome("agents");
  else if (head === "knowledge") showHome("knowledge", rest.join("/") || null);
  else if (state.agents.some((a) => a.id === hash)) await openAgent(hash);
  else return false;
  return true;
}

/** "Call": a voice call to the saved agent, in the Talk drawer. */
function renderTryLinks() {
  const voice = state.flow?.channels?.includes("voice");
  fill($("#tryLinks"), voice ? h("button", { type: "button", class: "ghost small", title: "Call the saved version, here in the Talk drawer",
    onclick: () => { talkTo("call"); openMode("talk"); } }, icon("phone"), h("span", { class: "lbl" }, "Call")) : []);
}

function renderStatus() {
  renderTryLinks();
  $("#saveState").textContent = state.saveNote;
  const btn = $("#errBtn"), n = state.errors.length;
  btn.className = `status-btn ${n ? "bad" : "ok"}`;
  fill(btn, icon(n ? "alert" : "check"), n ? `${n} problem${n > 1 ? "s" : ""}` : "No problems");
  btn.setAttribute("aria-expanded", $("#errList").hidden ? "false" : "true");
  fill($("#errList"), n
    ? [h("b", {}, "Fix these to save"), h("ul", {}, state.errors.map((e) => h("li", {}, e)))]
    : h("p", {}, "Ready to save."));
  $("#save").disabled = !state.dirty;
}

// ---- left: rail, palette, details -----------------------------------------------------------------------

function openMode(mode) { state.mode = mode; renderRail(); renderPanel(); }

function renderRail() {
  // New agent sits first, apart from the views (it opens a dialog, not a panel). The assistant's button shows
  // when it is working, or finished while its drawer was closed.
  fill($("#rail"),
    h("button", { type: "button", class: "rail-new", title: "New agent", onclick: newAgentDialog },
      icon("plus"), h("span", {}, "New agent")),
    h("span", { class: "rail-sep", "aria-hidden": "true" }),
    RAIL.map(([mode, label, iconName]) => h("button", { type: "button",
      class: [state.mode === mode ? "on" : "", mode === "assistant" ? assistantBadge() : ""].join(" ").trim(),
      title: mode === "assistant" ? `${HELPER} (Ctrl or Cmd + J)` : null,
      "aria-current": state.mode === mode ? "page" : null, onclick: () => openMode(mode) },
    icon(iconName), h("span", {}, label))));
}

function renderPalette() {
  fill($("#palette"), h("h2", { class: "float-title" }, "Add a node"),
    Object.entries(NODE_INFO).map(([type, info]) => h("button", { type: "button", class: `pal t-${type}`, draggable: "true",
      title: info.about, onclick: () => addNode(type, centerPosition()),
      ondragstart: (ev) => ev.dataTransfer.setData("text/node-type", type) },
    h("span", { class: "type-icon", "aria-hidden": "true" }, icon(info.icon)), h("span", {}, info.label))));
}

function renderDetails() {
  if (!state.flow) return;
  const last = tests.agentId === state.agentId ? tests.runs.find((r) => r.status === "done") : null;
  const row = (k, v) => h("div", { class: "row" }, h("span", {}, k), h("b", {}, v));
  fill($("#details"), h("h2", { class: "float-title" }, "This agent"),
    row("Runs in", channelSummary()),
    row("Model", setting("llm").model || state.defaults.flow.llm.model),
    row("Nodes", String(state.flow.nodes.length)),
    row("Tests", last?.overall ? `${Math.round(last.overall.pass_rate * 100)}% passed` : `${state.flow.tests.length} in the agent`));
}

// ---- wiring --------------------------------------------------------------------------------------------

on("canvas", () => { renderCanvas(); renderDetails(); });
on("selection", markSelection);
on("panel", renderPanel);
on("status", renderStatus);
on("agents", () => { renderAgentName(); renderSidebar(); if (atHome() && page === "agents") renderHome(); });
on("details", renderDetails);
on("rail", renderRail);
// An agent card's Chat or Call: open that agent with the Talk drawer on a fresh conversation of that kind.
on("talk", (agentId, kind) => {
  talkTo(kind);
  state.mode = "talk";
  if (state.agentId === agentId) { renderRail(); renderPanel(); } else location.hash = `#${encodeURIComponent(agentId)}`;
});
on("errors", () => {
  markErrors();
  // The node tab lists the node's problems; refresh it unless someone is typing there.
  if (state.mode === "settings" && state.settingsTab === "node" && !panelHasFocus()) renderPanel();
});
on("showErrors", () => { $("#errList").hidden = false; renderStatus(); });
on("opened", () => { leaveHome(); renderAgentName(); renderCanvas(); renderPanel(); renderDetails(); renderRail(); renderStatus(); fit(); });

$("#agentName").addEventListener("input", (ev) => { state.flow.name = ev.target.value; changed(false); });
$("#save").addEventListener("click", () => save());
$("#toPilot").addEventListener("click", () => setHomePilot(!state.homePilot));
$("#errBtn").addEventListener("click", () => { $("#errList").hidden = !$("#errList").hidden; renderStatus(); });
$("#organize").addEventListener("click", organize);
$("#fit").addEventListener("click", fit);
$("#zoomIn").addEventListener("click", zoomIn);
$("#zoomOut").addEventListener("click", zoomOut);
$("#clearHot").addEventListener("click", () => { state.hot = new Set(); state.hotEdges = new Set(); emit("canvas"); drawMinimap(); });
window.addEventListener("keydown", (ev) => {
  if ((ev.metaKey || ev.ctrlKey) && ev.key === "s") { ev.preventDefault(); save(); }
  if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === "j") {
    ev.preventDefault();
    if (atHome()) setHomePilot(!state.homePilot);
    else openMode(state.mode === "assistant" ? "settings" : "assistant");
  }
  if (ev.key === "Escape" && !$("#errList").hidden) { $("#errList").hidden = true; renderStatus(); }
});
window.addEventListener("beforeunload", (ev) => { if (state.dirty) ev.preventDefault(); });
window.addEventListener("hashchange", async () => {
  const id = decodeURIComponent(location.hash.slice(1));
  if (state.agentId && id === state.agentId) return;   // the editor wrote its own link
  if (state.dirty && !confirm("Discard your unsaved changes?")) {   // stay, and put the link back
    history.replaceState(null, "", `#${encodeURIComponent(state.agentId)}`);
    return;
  }
  if (!(await route(id))) { history.replaceState(null, "", "#"); showHome(); }
});

async function boot() {
  mountCanvas($("#canvas"));
  mountPanel($("#right"));
  renderRail();
  mountSidebar();
  const res = await api.defaults();
  if (!res.ok) { fill($("#right"), h("p", { class: "note bad" }, problem(res))); return; }
  state.defaults = res.body;
  renderPalette();
  applyView();
  await loadAgents();
  const wanted = decodeURIComponent(location.hash.slice(1));
  if (!(await route(wanted))) showHome();
}

boot();
