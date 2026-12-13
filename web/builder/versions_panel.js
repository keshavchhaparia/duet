// The Versions panel: every saved version of the agent, newest first. Restoring one saves it again as a
// new version, so a restore can itself be undone.
import { api, problem } from "./api.js";
import { h, icon } from "./dom.js";
import { loadAgents, openAgent } from "./edit.js";
import { emit, state } from "./state.js";

const when = (iso) => new Date(iso).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit" });

async function restore(v) {
  const ask = state.dirty ? `Restore version ${v.id}? Your unsaved changes will be lost.`
    : `Restore version ${v.id}? It is saved as a new version, so you can undo this too.`;
  if (!confirm(ask)) return;
  const res = await api.revert(state.agentId, v.id);
  if (!res.ok) { alert(problem(res)); return; }
  await loadAgents();
  await openAgent(state.agentId);   // redraws everything, this list included
  state.saveNote = `Restored version ${v.id} as version ${res.body.version}`;
  emit("status");
}

export async function renderVersions(body) {
  const agentId = state.agentId;
  body.append(h("div", { class: "panel-head" }, h("span", { class: "type-icon" }, icon("history")), h("h2", {}, "Versions")),
    h("p", { class: "hint" }, "Every save is kept. Restoring a version saves it again as the newest."));
  const list = h("div", { class: "versions", "aria-busy": "true" }, h("p", { class: "hint" }, "Loading..."));
  body.append(list);
  const res = await api.versions(agentId);
  if (state.agentId !== agentId || !list.isConnected) return;
  list.removeAttribute("aria-busy");
  if (!res.ok) { list.replaceChildren(h("p", { class: "note bad" }, problem(res))); return; }
  list.replaceChildren(...res.body.versions.map((v) => h("div", { class: `version ${v.current ? "current" : ""}` },
    h("div", { class: "grow" }, h("b", {}, `Version ${v.id}`), v.current ? h("span", { class: "chip accent" }, "Current") : null,
      h("p", { class: "hint" }, `${when(v.saved_at)}: ${v.note}`)),
    v.current ? null : h("button", { type: "button", class: "small", onclick: () => restore(v) }, "Restore"))));
}
