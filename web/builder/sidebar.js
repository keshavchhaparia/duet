// The list pages' sidebar: New agent, the two sections with their counts, the agents saved most recently,
// and whether Quarry (knowledge bases) is reachable. Everything in it comes from the same lists the pages use.
import { kbApi } from "./api.js";
import { newAgentDialog } from "./dialogs.js";
import { $, fill, h, icon } from "./dom.js";
import { CHANNEL_LABELS, state } from "./state.js";

const RECENT = 5;   // agents listed under Recent

let knowledge = null;   // {enabled, reachable, count} from the last knowledge list; null until it is known

const count = (n) => (n == null ? null : h("span", { class: "side-count" }, n));

function recent() {
  const list = [...state.agents].sort((x, y) => String(y.updated_at || "").localeCompare(String(x.updated_at || ""))).slice(0, RECENT);
  if (!list.length) return null;
  return h("div", { class: "side-group" }, h("p", { class: "side-label" }, "Recent"),
    list.map((a) => h("a", { class: "side-agent", href: `#${encodeURIComponent(a.id)}`,
      title: `${a.name} (${(a.channels || []).map((c) => CHANNEL_LABELS[c] || c).join(", ")})` },
      icon(a.channels?.includes("voice") ? "phone" : "message", "icon"), h("span", {}, a.name))));
}

function status() {
  const [cls, text, why] = knowledge === null ? ["", "Checking Quarry...", ""]
    : !knowledge.enabled ? ["off", "Quarry not set up", "Set DUET_QUARRY_URL and DUET_QUARRY_TOKEN, then restart Duet."]
    : !knowledge.reachable ? ["bad", "Quarry unreachable", "Duet has a Quarry address but nothing answers there. Start Quarry, or check DUET_QUARRY_URL."]
    : ["ok", "Quarry connected", ""];
  return h("div", { class: "side-status", title: why || null }, h("span", { class: `side-dot ${cls}`, "aria-hidden": "true" }), text);
}

/** Redraw the parts that change: counts, Recent, and the Quarry line. */
export function renderSidebar() {
  fill($("#agentCount"), count(state.agents.length || null));
  fill($("#kbCount"), count(knowledge?.reachable ? knowledge.count : null));
  fill($("#sideRecent"), recent());
  fill($("#sideStatus"), status());
}

/** Ask Quarry once how many knowledge bases there are; the Knowledge page reports again when it loads. */
export async function refreshKnowledge() {
  noteKnowledge(await kbApi.list());
}

/** The Knowledge page passes its list's response here, so the sidebar agrees with it without asking again.
 *  A failed list means Quarry is set up but did not answer (the API says "off" with a 200, not an error). */
export function noteKnowledge(res) {
  knowledge = res.ok ? { enabled: Boolean(res.body.enabled), reachable: Boolean(res.body.enabled), count: (res.body.kbs || []).length }
    : { enabled: true, reachable: false, count: 0 };
  renderSidebar();
}

export function mountSidebar() {
  $("#sideNew").addEventListener("click", newAgentDialog);
  renderSidebar();
  refreshKnowledge();
}
