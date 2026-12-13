// The editor's Website panel: put this agent on a website. Each website gets a site key; the panel shows
// the one script tag to paste, which origins may use it, the app events the website can report, and a way
// to try it on the demo dashboard. Sites live on the server (duet/flows/sites.py, routes in embed.py).
import { api, problem } from "./api.js";
import { add, h, icon } from "./dom.js";
import { field } from "./fields.js";
import { channels, emit, setting, state } from "./state.js";

const DEMO_PAGE = "/demo-dashboard";   // a made-up product's dashboard with the embed on it (web/demo-dashboard)

let loaded = null;   // {agentId, sites} or {agentId, error}; reloaded when another agent is open

const scriptTag = (key) => `<script type="module" src="${location.origin}/static/embed/duet-embed.js" data-site-key="${key}"></script>`;

function copyButton(text, label = "Copy") {
  const b = h("button", { type: "button", class: "small ghost" }, icon("copy"), h("span", {}, label));
  b.addEventListener("click", async () => {
    await navigator.clipboard?.writeText(text);
    b.lastChild.textContent = "Copied";
    setTimeout(() => { b.lastChild.textContent = label; }, 1500);
  });
  return b;
}

function code(text) {
  return h("div", { class: "snippet" }, h("code", { class: "mono" }, text), copyButton(text));
}

function siteBox(site, rerender) {
  const title = h("input", { value: site.title, placeholder: state.flow.name, maxlength: 120 });
  const origins = h("textarea", { class: "mono", rows: 2, placeholder: "https://app.example.com", spellcheck: "false" }, site.origins.join("\n"));
  const out = h("p", { class: "hint", "aria-live": "polite" });
  const saveSite = async () => {
    const res = await api.editSite(site.key, { title: title.value, origins: origins.value.split(/\s+/).filter(Boolean) });
    out.textContent = res.ok ? "Saved." : problem(res);
    if (res.ok) Object.assign(site, res.body);
  };
  const remove = async () => {
    if (!confirm("Remove this website? Its script tag stops working.")) return;
    const res = await api.removeSite(site.key);
    if (!res.ok) { out.textContent = problem(res); return; }
    loaded.sites = loaded.sites.filter((s) => s.key !== site.key);
    rerender();
  };
  return h("div", { class: "box site" },
    h("div", { class: "box-head" }, h("b", { class: "grow" }, site.title || state.flow.name),
      h("a", { class: "small button ghost", href: `${DEMO_PAGE}?site=${encodeURIComponent(site.key)}`, target: "_blank", rel: "noopener" },
        icon("play"), "Try on the demo page")),
    field("Paste this before </body> on your website", code(scriptTag(site.key))),
    field("Panel title", title, "Shown at the top of the panel. Empty: the agent's name."),
    field("Websites allowed to use it (one per line)", origins, "For example https://app.example.com. Empty: any website, for local testing only."),
    h("div", { class: "row" }, h("button", { type: "button", class: "small", onclick: saveSite }, "Save"), h("span", { class: "grow" }),
      h("button", { type: "button", class: "small ghost danger", onclick: remove }, icon("trash"), "Remove")),
    out);
}

function eventsBox() {
  const events = state.flow.events || [];
  const open = () => { state.mode = "settings"; state.settingsTab = "global"; state.openSections.add("events"); emit("rail"); emit("panel"); };
  return h("div", { class: "subgroup" },
    h("h3", {}, "What the website reports"),
    events.length
      ? [h("p", { class: "hint" }, "Your website calls these when the person does something, and the flow moves on:"),
        events.map((e) => h("div", { class: "event-line" }, code(`duet.event("${e.id}")`), h("span", { class: "hint" }, e.description)))]
      : h("p", { class: "hint" }, "No app events yet. Add them in Global, App events, so your website can tell the agent what the person did (\"project_created\")."),
    h("button", { type: "button", class: "small ghost", onclick: open }, "Edit app events"));
}

function needs() {
  const ch = channels();
  if (!ch.includes("chat")) return h("p", { class: "note warn" }, "The panel chats with the agent: turn on Chat in Global, Agent, Runs in.");
  if (ch.includes("voice") && !setting("screen")) return h("p", { class: "hint" }, "Turn on \"Screen beside a call\" to offer Talk in the panel too.");
  return null;
}

export function renderWebsite(body, rerender) {
  const agentId = state.agentId;
  body.append(h("div", { class: "panel-head" }, h("span", { class: "type-icon" }, icon("globe")), h("h2", {}, "Website")),
    h("p", { class: "hint" }, "Put this agent on your website or dashboard. People chat with it (and talk, if it takes calls) in a small panel; it sees the page they have open and can point at things on it."));
  if (!loaded || loaded.agentId !== agentId) {
    body.append(h("p", { class: "hint" }, "Loading..."));
    api.sites(agentId).then((res) => {
      loaded = res.ok ? { agentId, sites: res.body.sites } : { agentId, error: problem(res) };
      if (state.agentId === agentId && state.mode === "website") rerender();
    });
    return;
  }
  const addSite = async () => {
    const res = await api.addSite(agentId, { title: "", origins: [] });
    if (!res.ok) { alert(problem(res)); return; }
    loaded.sites.push(res.body);
    rerender();
  };
  add(body, needs(),
    loaded.error ? h("p", { class: "note bad" }, loaded.error) : loaded.sites.map((s) => siteBox(s, rerender)),
    h("button", { type: "button", class: "small", onclick: addSite }, icon("plus"), loaded.sites?.length ? "Add another website" : "Add a website"),
    eventsBox());
}
