// The Knowledge page: knowledge bases in Quarry (duet/flows/knowledge_api.py). Create one, drop in files, and
// Quarry reads, splits and indexes them; Duet builds the index once every file is read and switches to it.
// Quarry does not call back, so an open knowledge base refreshes while files are read or the index builds.
// Agents link a knowledge base from their settings (Global, Knowledge base) and search it as they talk.
import { kbApi, problem } from "./api.js";
import { dialog } from "./dialogs.js";
import { $, fill, h, icon } from "./dom.js";
import { field } from "./fields.js";
import { noteKnowledge } from "./sidebar.js";

const POLL_MS = 2500;              // how often an open knowledge base refreshes while Quarry works
const SEARCH_K = 5;                // passages shown when trying a search
const WORKING = ["parsing", "indexing"];
const ACCEPT = ".pdf,.docx,.doc,.md,.markdown,.txt,.html,.htm";

let timer = null;
let openId = null;                 // the knowledge base on screen; a refresh for another one is dropped
let listOpen = false;              // the list is on screen; it refreshes while a base is being read or indexed

const stop = () => { clearTimeout(timer); timer = null; };
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const size = (bytes) => (bytes < 1024 ? `${bytes} B` : bytes < 1048576 ? `${(bytes / 1024).toFixed(0)} KB` : `${(bytes / 1048576).toFixed(1)} MB`);
const badge = (st) => h("span", { class: `kb-state s-${st.code}` }, WORKING.includes(st.code) ? h("span", { class: "spin", "aria-hidden": "true" }) : null, st.label);
const FILE_STATUS = { ready: "Read", failed: "Failed", pending: "Waiting", queued: "Waiting", parsing: "Reading", running: "Reading" };

function page(...children) {
  fill($("#home"), h("div", { class: "home-inner" }, ...children));
}

function offNote(text) {
  return h("div", { class: "agent-list" }, h("div", { class: "empty" }, h("p", {}, text)));
}

/** The list of knowledge bases, as cards, with a drop zone that starts a new one from files. */
export async function renderKnowledge() {
  stop();
  openId = null;
  listOpen = true;
  const create = h("button", { type: "button", class: "primary", onclick: () => newKbDialog() }, icon("plus"), "New collection");
  const top = h("div", { class: "home-top" },
    h("div", { class: "grow" }, h("h1", {}, "Documents"),
      h("p", { class: "hint" }, "Price lists, FAQs and manuals your agents answer from, kept in collections. Drop files in and they are ready to search in a minute or two.")),
    create);
  const res = await kbApi.list();
  noteKnowledge(res);
  if (!listOpen) return;
  if (!res.ok) {
    create.disabled = true;
    const unreachable = res.status === 502;
    page(top, offNote(unreachable ? "Quarry could not be reached. Duet has its address but nothing answers there: start Quarry, or check DUET_QUARRY_URL, then reload."
      : problem(res)));
    return;
  }
  if (!res.body.enabled) {
    create.disabled = true;
    page(top, offNote("Knowledge bases need Quarry. Set DUET_QUARRY_URL and DUET_QUARRY_TOKEN, then restart Duet."));
    return;
  }
  const kbs = res.body.kbs;
  const drop = dropZone((files) => newKbDialog(files),
    h("span", { class: "drop-text" }, h("b", {}, kbs.length ? "Drop files to start a new collection" : "Drop files to start your first collection"),
      h("span", { class: "hint" }, "PDF, Word, Markdown, HTML or text. A help centre export works well.")), kbs.length ? "" : "big");
  page(top, drop, kbs.length ? h("div", { class: "kb-grid" }, kbs.map(kbCard)) : null);
  if (kbs.some((kb) => WORKING.includes(kb.state?.code))) timer = setTimeout(() => { if (listOpen) renderKnowledge(); }, POLL_MS);
}

function kbCard(kb) {
  const st = kb.state;
  return h("article", { class: "kb-card" },
    // A ready card shows its counts below, so its badge just says Ready.
    h("div", { class: "kb-card-top" }, icon("book", "icon kb-icon"), st ? badge(st.code === "ready" ? { ...st, label: "Ready" } : st) : null),
    h("a", { class: "kb-open", href: `#knowledge/${encodeURIComponent(kb.id)}` }, kb.name),
    kb.kinds?.length ? h("div", { class: "kb-kinds" }, kb.kinds.map((k) => h("span", { class: "kind" }, k))) : null,
    h("div", { class: "kb-counts" },
      kb.files != null ? h("span", {}, h("b", {}, kb.files), kb.files === 1 ? " file" : " files") : null,
      kb.passages != null ? h("span", {}, h("b", {}, kb.passages), kb.passages === 1 ? " passage" : " passages") : null),
    h("div", { class: "kb-used" }, kb.agents.length
      ? [h("span", { class: "hint" }, "Used by"), kb.agents.map((a) => h("span", { class: "chip" }, a.name))]
      : h("span", { class: "hint" }, "Not used by an agent yet")));
}

/** A drop zone for files: drag them in, or click (or Enter) to choose them. */
function dropZone(onFiles, content, extra = "") {
  const input = h("input", { type: "file", multiple: true, accept: ACCEPT, class: "visually-hidden" });
  const drop = h("label", { class: `drop ${extra}`, tabindex: "0" }, icon("upload"), content, input);
  input.addEventListener("change", () => { if (input.files.length) onFiles([...input.files]); input.value = ""; });
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); if (e.dataTransfer.files.length) onFiles([...e.dataTransfer.files]); });
  drop.choose = () => input.click();
  return drop;
}

// Files dropped on the list start a new knowledge base: named after the first file, uploaded once it exists.
const nameFrom = (file) => {
  const words = file.name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ").trim();
  return words.charAt(0).toUpperCase() + words.slice(1);
};

function newKbDialog(files = []) {
  const name = h("input", { placeholder: "Clinic handbook", required: true, maxlength: 200, value: files.length ? nameFrom(files[0]) : "" });
  const out = h("p", { class: "field-error", role: "alert" });
  const go = async (ev) => {
    ev.preventDefault();
    if (!name.value.trim()) { out.textContent = "Give it a name."; return; }
    const res = await kbApi.create(name.value.trim());
    if (!res.ok) { out.textContent = problem(res); return; }
    if (files.length) {
      out.textContent = `Uploading ${plural(files.length, "file")}...`;
      const up = await kbApi.upload(res.body.id, files);
      if (!up.ok) alert(problem(up));
    }
    dlg.close();
    location.hash = `#knowledge/${encodeURIComponent(res.body.id)}`;
  };
  const dlg = dialog("New collection", field("Name", name, "What it holds, as your team would say it."),
    files.length ? h("p", { class: "hint" }, `${plural(files.length, "file")} will be added: ${files.map((f) => f.name).join(", ")}`) : null, out,
    h("div", { class: "row end" }, h("button", { type: "button", class: "ghost", onclick: () => dlg.close() }, "Cancel"),
      h("button", { type: "submit", class: "primary", onclick: go }, files.length ? "Create and upload" : "Create")));
  name.focus();
  name.select();
}

/** One knowledge base: its files, its index, who uses it, and a search to try it. */
export async function renderKnowledgeBase(kbId) {
  stop();
  openId = kbId;
  listOpen = false;
  const res = await kbApi.get(kbId);
  if (openId !== kbId) return;
  const back = h("a", { class: "back-link", href: "#knowledge" }, icon("chevron", "icon back"), "Knowledge");
  if (!res.ok) { page(back, offNote(problem(res))); return; }
  const kb = res.body;
  const active = kb.indexes.find((i) => i.is_active);
  const latest = kb.indexes.at(-1);
  const failedBuild = latest && latest !== active && latest.status === "failed";

  const dropText = h("span", {}, h("b", {}, "Drop files here"), " or choose them");
  const upload = async (files) => {
    fill(dropText, `Uploading ${plural(files.length, "file")}...`);
    const r = await kbApi.upload(kbId, files);
    if (!r.ok) alert(problem(r));
    renderKnowledgeBase(kbId);
  };
  const drop = dropZone(upload, dropText, kb.documents.length ? "compact" : "");

  const rebuild = h("button", { type: "button", class: "ghost small", disabled: !kb.documents.length,
    onclick: async () => {
      rebuild.disabled = true;
      const r = await kbApi.rebuild(kbId);
      if (!r.ok) alert(problem(r));
      renderKnowledgeBase(kbId);
    } }, icon("refresh"), "Rebuild index");

  page(back,
    h("div", { class: "home-top" },
      h("div", { class: "grow" }, h("h1", {}, kb.name), h("div", { class: "kb-meta", "aria-live": "polite" }, badge(kb.state),
        h("span", { class: "mono dim" }, kb.id))),
      h("button", { type: "button", class: "primary", onclick: () => drop.choose() }, icon("upload"), "Add files")),
    h("section", { class: "kb-section" },
      h("h2", {}, "Files"),
      h("p", { class: "hint" }, "PDF, Word, Markdown, HTML or text. Once every file is read, Duet builds a fresh index and the agents use it."),
      kb.documents.length ? h("div", { class: "agent-list kb-files" }, kb.documents.map((d) => h("div", { class: "kb-file" },
        icon("file"), h("span", { class: "grow" }, d.filename, d.parse_error ? h("span", { class: "field-error" }, d.parse_error) : null),
        h("span", { class: "agent-stat" }, d.byte_size != null ? size(d.byte_size) : ""),
        h("span", { class: `file-status f-${d.parse_status}` }, FILE_STATUS[d.parse_status] || d.parse_status)))) : null,
      drop),
    h("section", { class: "kb-section" },
      h("div", { class: "row" }, h("h2", { class: "grow" }, "Index"), rebuild),
      active ? h("p", { class: "hint" }, `In use: ${plural(active.document_count, "file")}, ${plural(active.chunk_count, "passage")}.`)
        : h("p", { class: "hint" }, "No index in use yet."),
      failedBuild ? h("p", { class: "field-error" }, `The latest build failed${latest.error ? `: ${latest.error}` : ""}.`) : null),
    h("section", { class: "kb-section" },
      h("h2", {}, "Used by"),
      kb.agents.length ? h("div", { class: "kb-users" }, kb.agents.map((a) => h("a", { class: "chip", href: `#${encodeURIComponent(a.id)}` }, a.name)))
        : h("p", { class: "hint" }, "No agent uses this yet. Ask Pilot to use it in an agent, or in the editor open Global, then Knowledge base, and add it.")),
    active ? searchBox(kbId) : null);

  if (WORKING.includes(kb.state.code)) timer = setTimeout(() => { if (openId === kbId) renderKnowledgeBase(kbId); }, POLL_MS);
}

function searchBox(kbId) {
  const q = h("input", { type: "search", placeholder: "Ask what a caller might ask", "aria-label": "Try a search" });
  const out = h("div", { class: "kb-hits", "aria-live": "polite" });
  const go = async (ev) => {
    ev.preventDefault();
    if (!q.value.trim()) return;
    fill(out, h("p", { class: "hint" }, "Searching..."));
    const r = await kbApi.search(kbId, q.value.trim(), SEARCH_K);
    if (!r.ok) { fill(out, h("p", { class: "field-error" }, problem(r))); return; }
    fill(out, h("p", { class: "hint" }, `${plural(r.body.hits.length, "passage")} in ${r.body.ms} ms`),
      r.body.hits.map((hit) => h("div", { class: "kb-hit" }, h("b", {}, [hit.source, hit.heading].filter(Boolean).join(" · ")), h("p", {}, hit.text))));
  };
  return h("section", { class: "kb-section" }, h("h2", {}, "Try it"),
    h("p", { class: "hint" }, "The passages a conversation would get for this question."),
    h("form", { class: "row kb-search", onsubmit: go }, q, h("button", { type: "submit", class: "small" }, icon("search"), "Search")), out);
}

/** Leaving the page: stop refreshing. */
export function leaveKnowledge() { stop(); openId = null; listOpen = false; }
