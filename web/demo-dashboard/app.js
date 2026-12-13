// Tidewell, a made-up project planning app: a small single-page dashboard to try the Duet embed on.
// Pages change with history.pushState (no reloads), the way most dashboards do, and the app reports
// what the person does to the embed with window.duet.event(...).

const BASE = "/demo-dashboard";
const state = { projects: [], members: [
  { name: "Jamie Rivera", email: "jamie@example.com", role: "Admin" },
], invites: [], tab: "general" };

function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c != null && c !== false) el.append(c);
  return el;
}

function report(name, values) {
  window.duet?.event(name, values);
}

// ---- pages ----------------------------------------------------------------------------------------

function home() {
  const done = [state.projects.length > 0, state.invites.length > 0, state.tab === "billing" || state.sawBilling];
  const item = (ok, text, href) => h("li", { class: ok ? "done" : "" }, h("a", { href, "data-link": true }, text), ok ? " (done)" : "");
  return [
    h("h1", {}, "Welcome to Tidewell"),
    h("p", { class: "lead" }, "Plan projects with your team. Here's how to get set up."),
    h("section", { class: "card" },
      h("h2", {}, "Setup checklist"),
      h("ul", { class: "checklist" },
        item(done[0], "Create your first project", `${BASE}/projects`),
        item(done[1], "Invite a teammate", `${BASE}/team`),
        item(done[2], "Review your plan", `${BASE}/settings/billing`))),
    h("section", { class: "card" }, h("h2", {}, "Recent activity"), h("p", { class: "muted" }, "Nothing yet.")),
  ];
}

function projects() {
  const list = state.projects.length
    ? h("div", { class: "grid" }, state.projects.map((p) => h("article", { class: "card project" },
        h("h3", {}, p.name), h("p", { class: "muted" }, `${p.template} template, ${p.visibility.toLowerCase()}`))))
    : h("p", { class: "empty" }, "No projects yet. Create one to get started.");
  return [
    h("div", { class: "pagehead" }, h("h1", {}, "Projects"),
      h("button", { class: "primary", type: "button", onclick: openNewProject }, "New project")),
    list,
  ];
}

function openNewProject() {
  const error = h("p", { class: "error", id: "name-error", role: "alert", hidden: true });
  const name = h("input", { id: "project-name", name: "name", required: true, autocomplete: "off" });
  const template = h("select", { id: "template" }, ["Blank", "Marketing launch", "Product roadmap"].map((t) => h("option", {}, t)));
  const radio = (value, checked) => h("label", { class: "radio" },
    h("input", { type: "radio", name: "visibility", value, checked }), value);
  // A native modal dialog: everything outside it is inert, so the help panel moves into it while it is open.
  const close = () => dialog.close();
  // Closed by a button or by Escape: gone either way, so a new one does not repeat its ids.
  const dialog = h("dialog", { "aria-labelledby": "new-project-title", onclose: () => dialog.remove() },
    // novalidate: the app shows its own error in the page. A browser's own bubble is not in the DOM, so the
    // help panel could not read it.
    h("form", { method: "dialog", novalidate: true, onsubmit: (e) => {
      e.preventDefault();
      if (!name.value.trim()) {
        error.textContent = "Project name is required";
        error.hidden = false;
        name.setAttribute("aria-invalid", "true");
        name.setAttribute("aria-errormessage", "name-error");
        return;
      }
      const visibility = dialog.querySelector("input[name=visibility]:checked").value;
      state.projects.push({ name: name.value.trim(), template: template.value, visibility });
      close();
      render();
      report("project_created", { project_created: "yes", project_name: name.value.trim() });
    } },
      h("h2", { id: "new-project-title" }, "Create project"),
      h("label", { for: "project-name" }, "Project name"), name, error,
      h("label", { for: "template" }, "Template"), template,
      h("fieldset", {}, h("legend", {}, "Who can see it"), radio("Private", true), radio("Team", false)),
      h("div", { class: "actions" },
        h("button", { type: "button", onclick: close }, "Cancel"),
        h("button", { class: "primary", type: "submit" }, "Create project"))));
  document.body.append(dialog);
  dialog.showModal();
}

function team() {
  const email = h("input", { id: "invite-email", type: "email", required: true, autocomplete: "off" });
  const role = h("select", { id: "invite-role" }, ["Member", "Admin", "Viewer"].map((r) => h("option", {}, r)));
  const note = h("p", { class: "muted", role: "status" });
  return [
    h("h1", {}, "Team"),
    h("section", { class: "card" },
      h("h2", {}, "Invite a teammate"),
      h("form", { class: "inline", onsubmit: (e) => {
        e.preventDefault();
        if (!email.checkValidity()) { email.reportValidity(); return; }
        state.invites.push({ email: email.value, role: role.value });
        render();
        report("teammate_invited", { teammate_invited: "yes" });
      } },
        h("label", { for: "invite-email" }, "Email address"), email,
        h("label", { for: "invite-role" }, "Role"), role,
        h("button", { class: "primary", type: "submit" }, "Send invite")), note),
    h("section", { class: "card", "data-duet-private": true },
      h("h2", {}, "Members"),
      h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Name"), h("th", {}, "Email"), h("th", {}, "Role"))),
        h("tbody", {}, state.members.map((m) => h("tr", {}, h("td", {}, m.name), h("td", {}, m.email), h("td", {}, m.role)))))),
    state.invites.length ? h("section", { class: "card", "data-duet-private": true }, h("h2", {}, "Pending invites"),
      h("ul", {}, state.invites.map((i) => h("li", {}, `${i.email} (${i.role})`)))) : null,
  ];
}

const TABS = { general: "General", notifications: "Notifications", billing: "Billing" };

function settings() {
  const tabs = h("div", { role: "tablist", "aria-label": "Settings" }, Object.entries(TABS).map(([id, label]) =>
    h("button", { role: "tab", type: "button", "aria-selected": String(state.tab === id),
      onclick: () => navigate(`${BASE}/settings${id === "general" ? "" : "/" + id}`) }, label)));
  const panels = {
    general: [h("label", { for: "workspace" }, "Workspace name"), h("input", { id: "workspace", value: "Tidewell workspace" }),
      h("label", { for: "timezone" }, "Time zone"), h("select", { id: "timezone" }, h("option", {}, "UTC"), h("option", {}, "Europe/London"))],
    notifications: [h("label", { class: "radio" }, h("input", { type: "checkbox", checked: true }), "Email me about mentions"),
      h("label", { class: "radio" }, h("input", { type: "checkbox" }), "Weekly summary")],
    billing: [
      h("h2", {}, "Plan"), h("p", {}, "You're on the Starter plan (free, up to 5 members and 3 projects)."),
      h("button", { class: "primary", type: "button" }, "Change plan"),
      h("h2", {}, "Payment method"), h("p", { "data-duet-private": true }, "Visa ending 4242, expires 08/29"),
      h("button", { type: "button" }, "Update payment method"),
      h("h2", {}, "Invoices"), h("p", { class: "muted" }, "No invoices yet."),
    ],
  };
  return [h("h1", {}, "Settings"), tabs, h("section", { class: "card", role: "tabpanel" }, panels[state.tab])];
}

const PAGES = { home: [home, "Home"], projects: [projects, "Projects"], team: [team, "Team"], settings: [settings, "Settings"] };

// ---- routing --------------------------------------------------------------------------------------

function route() {
  const [page = "home", sub] = location.pathname.slice(BASE.length).split("/").filter(Boolean);
  return { page: PAGES[page] ? page : "home", sub };
}

function render() {
  const { page, sub } = route();
  if (page === "settings") {
    state.tab = TABS[sub] ? sub : "general";
    if (state.tab === "billing" && !state.sawBilling) {
      state.sawBilling = true;
      report("billing_opened", { billing_found: "yes" });
    }
  }
  const [build, title] = PAGES[page];
  document.title = `${title} - Tidewell`;
  for (const a of document.querySelectorAll("[data-route]")) {
    if (a.dataset.route === page) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  }
  document.getElementById("main").replaceChildren(...build());
}

function navigate(href) {
  history.pushState({}, "", href);
  render();
}

document.addEventListener("click", (e) => {
  const a = e.target.closest("a[data-link]");
  if (!a || e.metaKey || e.ctrlKey) return;
  e.preventDefault();
  navigate(a.getAttribute("href"));
});
addEventListener("popstate", render);
render();
