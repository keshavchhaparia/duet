// The right-hand panel: what the rail picked (settings, the assistant, talk, tests, versions, website), or a
// "coming soon" note. Its width follows what it holds (builder.css: .wide, .wider), and animates between them.
import { renderAssistant } from "./assistant_panel.js";
import { $, fill, h, icon } from "./dom.js";
import { renderGlobal } from "./global_panel.js";
import { renderTalk } from "./talk_panel.js";
import { renderEdgeSettings, renderNodeSettings } from "./node_panel.js";
import { isPrompt, state } from "./state.js";
import { renderTests } from "./tests_panel.js";
import { renderVersions } from "./versions_panel.js";
import { renderWebsite } from "./website_panel.js";

const COMING_SOON = {
  calls: ["Calls", "list", "Past conversations with this agent, with their path on the canvas. Coming soon."],
};

let root = null;
export function mountPanel(el) { root = el; }

export function renderPanel() {
  if (!root || state.workspace) return;   // the workspace draws its own tabs (workspace.js)
  if (!state.flow) { renderHomePanel(); return; }
  const scroll = $(".panel-body", root)?.scrollTop || 0;
  root.classList.toggle("wide", ["sim", "assistant", "talk"].includes(state.mode));
  root.classList.toggle("wider", state.mode === "sim");
  const body = h("div", { class: "panel-body" });
  const rerender = () => renderPanel();
  if (state.mode === "settings" && isPrompt()) {
    fill(root);   // its settings are the form in the middle of the page (prompt_form.js); empty, the panel folds away
    return;
  }
  if (state.mode === "settings") {
    const tab = (key, label) => h("button", { type: "button", role: "tab", class: state.settingsTab === key ? "on" : "",
      "aria-selected": state.settingsTab === key ? "true" : "false",
      onclick: () => { state.settingsTab = key; renderPanel(); } }, label);
    fill(root, h("div", { class: "tabs", role: "tablist", "aria-label": "Settings" }, tab("global", "Global"), tab("node", "Node")), body);
    if (state.settingsTab === "global") renderGlobal(body, rerender);
    else if (!state.selected) {
      body.append(h("div", { class: "empty" }, h("p", {}, "Select a node or a transition on the canvas."),
        h("p", { class: "hint" }, "Drag a node from the left onto the canvas, or click it to add one in the middle. Drag a transition's dot onto another node to connect them. Delete removes what is selected.")));
    } else if (state.selected.kind === "node") renderNodeSettings(body, rerender);
    else renderEdgeSettings(body, rerender);
  } else {
    fill(root, body);
    if (state.mode === "assistant") renderAssistant(body);
    else if (state.mode === "sim") renderTests(body, rerender);
    else if (state.mode === "talk") renderTalk(body, rerender);
    else if (state.mode === "versions") renderVersions(body);
    else if (state.mode === "website") renderWebsite(body, rerender);
    else {
      const [title, iconName, text] = COMING_SOON[state.mode];
      body.append(h("div", { class: "panel-head" }, h("span", { class: "type-icon" }, icon(iconName)), h("h2", {}, title)),
        h("div", { class: "empty" }, h("p", {}, text)));
    }
  }
  body.scrollTop = scroll;
}

/** Beside the Agents and Knowledge pages the panel holds only Pilot, when it is open. */
function renderHomePanel() {
  root.classList.add("wide");
  root.classList.remove("wider");
  if (!state.homePilot) { fill(root); return; }
  const body = h("div", { class: "panel-body" });
  fill(root, body);
  renderAssistant(body);
}

/** Whether the person is typing in the panel (then a background redraw would take their cursor), also inside a
 * chat window, whose input is in its shadow root. */
export function panelHasFocus() {
  let el = document.activeElement;
  if (!root || !el || !root.contains(el)) return false;
  while (el.shadowRoot?.activeElement) el = el.shadowRoot.activeElement;
  return el.matches("input, textarea, select");
}
