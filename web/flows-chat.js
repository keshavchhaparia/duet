// A web chat with a flow agent (duet/flows/chat_api.py). ?agent=<id> picks the agent.
//
// The conversation is CopilotKit's chat window (ui/src/chat.tsx, built to /static/vendor/duet-chat.js),
// which speaks AG-UI to /api/flows/run and draws Duet's components under the replies. This page keeps
// what is Duet's own: the agent picker, New chat, and the Flow state panel fed by each STATE_SNAPSHOT.

import { mountChat } from "/static/vendor/duet-chat.js";

const API = "/api/flows";
const PANEL_KEY = "flows-chat-panel";
const $ = (id) => document.getElementById(id);

let chat = null;   // the mounted chat window: {restart, unmount}

function notice(text) {
  $("notice").textContent = text || "";
  $("notice").hidden = !text;
}

// ---- the side panel: where the flow is -------------------------------------------------------

function showState({ node, values, path, ended } = {}) {
  $("node").textContent = node || "Not started";
  $("path").replaceChildren(...(path || []).map((step, i, all) => {
    const li = document.createElement("li");
    li.textContent = step;
    if (i === all.length - 1) li.setAttribute("aria-current", "step");
    return li;
  }));
  const entries = Object.entries(values || {});
  $("values").replaceChildren(...entries.flatMap(([k, v]) => [
    Object.assign(document.createElement("dt"), { textContent: k }),
    Object.assign(document.createElement("dd"), { textContent: v }),
  ]));
  $("noValues").hidden = entries.length > 0;
  $("status").textContent = ended ? endedText(ended) : "Online";
}

function endedText(end) {
  if (end.action?.type === "transfer") return `Handed over${end.action.to ? " to " + end.action.to : ""}. Start a new chat to talk again.`;
  return "Conversation ended. Start a new chat to talk again.";
}

// ``remember``: the person chose it, so the next visit opens the same way. A narrow screen starting
// with the drawer closed is not a choice, and must not close the panel on a wide screen later.
function setPanel(open, remember = true) {
  document.body.classList.toggle("panel-closed", !open);
  $("panelToggle").setAttribute("aria-expanded", String(open));
  if (remember) localStorage.setItem(PANEL_KEY, open ? "open" : "closed");
}

// ---- agent choice ----------------------------------------------------------------------------

async function chooseAgent(agentId) {
  const url = new URL(location.href);
  url.searchParams.set("agent", agentId);
  history.replaceState(null, "", url);
  const option = [...$("agentSelect").options].find((o) => o.value === agentId);
  const name = option ? option.textContent : agentId;
  $("title").textContent = name;
  $("avatar").textContent = name.trim().charAt(0).toUpperCase() || "A";
  document.title = `${name} - Duet flow chat`;
  notice("");
  showState();
  chat?.unmount();
  chat = await mountChat($("chat"), {
    agentId, api: API, onState: showState, onError: notice,
    labels: { chatInputPlaceholder: "Type a message", chatDisclaimerText: "" },
  });
}

async function init() {
  $("panelToggle").onclick = () => setPanel(document.body.classList.contains("panel-closed"));
  $("panelClose").onclick = () => setPanel(false);
  // On a narrow screen the panel is a drawer over the chat: Escape closes it, as a dialog would.
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && matchMedia("(max-width: 900px)").matches) setPanel(false);
  });
  const narrow = matchMedia("(max-width: 900px)").matches;
  setPanel(!narrow && localStorage.getItem(PANEL_KEY) !== "closed", false);

  let agents = [];
  try { agents = (await (await fetch(`${API}/agents`)).json()).filter((a) => a.channels.includes("chat")); }
  catch (e) { notice(`Could not list agents: ${e.message}`); }
  for (const a of agents) $("agentSelect").appendChild(Object.assign(document.createElement("option"), { value: a.id, textContent: a.name }));
  const wanted = new URLSearchParams(location.search).get("agent");
  const agentId = agents.some((a) => a.id === wanted) ? wanted : agents[0]?.id;
  if (!agentId) { notice("No chat agents found."); $("status").textContent = "Offline"; return; }
  $("agentSelect").value = agentId;
  $("agentSelect").onchange = () => chooseAgent($("agentSelect").value);
  $("restart").onclick = () => chooseAgent($("agentSelect").value || agentId);
  chooseAgent(agentId);
}

init();
