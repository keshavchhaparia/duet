// The Agents page: every saved agent as a card with its flow drawn small (a prompt agent as lines of writing), plus a New agent card. The builder opens here when no agent is named in the link (#<agent id> opens one).
import { newAgentDialog } from "./dialogs.js";
import { $, fill, h, icon } from "./dom.js";
import { CHANNEL_LABELS, HELPER, emit, state } from "./state.js";
import { flowThumb, promptThumb } from "./thumb.js";

let query = "";

export const ago = (iso) => {
  const s = (Date.now() - Date.parse(iso)) / 1000;
  if (!Number.isFinite(s)) return "";
  if (s < 60) return "just now";
  const [n, unit] = s < 3600 ? [s / 60, "minute"] : s < 86400 ? [s / 3600, "hour"] : [s / 86400, "day"];
  if (unit === "day" && n >= 7) return new Date(iso).toLocaleDateString(undefined, { day: "numeric", month: "short" });
  const k = Math.floor(n);
  return `${k} ${unit}${k > 1 ? "s" : ""} ago`;
};

const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

const counts = (a) => [
  a.kind === "prompt" ? "Prompt" : plural(a.nodes ?? 0, "step"),
  a.knowledge_bases ? `${a.knowledge_bases} KB` : null,
  a.tools ? plural(a.tools, "tool") : null,
  plural(a.tests ?? 0, "test"),
].filter(Boolean).join(" · ");

/** Chat or Call on a card: opens the agent with its Talk drawer (main.js listens for "talk"). */
function tryLink(agentId, kind, label, iconName) {
  return h("button", { type: "button", class: "ghost small", onclick: () => emit("talk", agentId, kind) }, icon(iconName), label);
}

// A card per agent. The whole card opens the agent (a stretched link); the try links sit above it.
function card(a) {
  const id = encodeURIComponent(a.id);
  const channels = (a.channels || []).map((c) => h("span", { class: "chip" }, CHANNEL_LABELS[c] || c));
  if (a.screen) channels.push(h("span", { class: "chip" }, "Screen"));
  if (a.websites) channels.push(h("span", { class: "chip" }, a.websites > 1 ? `${a.websites} websites` : "Website"));
  return h("article", { class: "agent-card" },
    h("div", { class: "agent-thumb" }, a.kind === "prompt" ? promptThumb() : a.shape?.nodes?.length ? flowThumb(a.shape) : h("p", { class: "thumb-none" }, "Open it to see the flow"),
      h("div", { class: "agent-try" },
        a.channels?.includes("chat") ? tryLink(a.id, "chat", "Chat", "message") : null,
        a.channels?.includes("voice") ? tryLink(a.id, "call", "Call", "phone") : null)),
    h("div", { class: "agent-body" },
      h("a", { class: "agent-open", href: `#${id}` }, a.name),
      a.about ? h("p", { class: "agent-about" }, a.about) : null,
      h("div", { class: "agent-chips" }, channels),
      h("div", { class: "agent-meta" }, h("span", {}, counts(a)), a.updated_at ? h("span", {}, ago(a.updated_at)) : null)));
}

function newCard() {
  return h("div", { class: "agent-card new" },
    h("button", { type: "button", class: "new-main", onclick: newAgentDialog }, icon("plus", "icon lg"), h("b", {}, "New agent"),
      h("span", { class: "hint" }, `Start blank, then build it with ${HELPER}`)));
}

function renderList(list) {
  const q = query.trim().toLowerCase();
  const shown = state.agents.filter((a) => !q || a.name.toLowerCase().includes(q) || a.id.includes(q))
    .sort((x, y) => String(y.updated_at || "").localeCompare(String(x.updated_at || "")));
  if (q && !shown.length) fill(list, h("p", { class: "empty" }, `No agent matches "${query}".`));
  else fill(list, q ? null : newCard(), shown.map(card));
}

export function renderHome() {
  const list = h("div", { class: "agent-grid" });
  const search = h("input", { type: "search", placeholder: "Search agents", "aria-label": "Search agents", value: query,
    oninput: (ev) => { query = ev.target.value; renderList(list); } });
  fill($("#home"), h("div", { class: "home-inner" },
    h("div", { class: "home-top" },
      h("div", { class: "grow" }, h("h1", {}, "Your agents"),
        h("p", { class: "hint" }, "Each one runs as a voice call, a chat, or both. Open one to change it.")),
      state.agents.length > 1 ? search : null),
    list));
  renderList(list);
}
