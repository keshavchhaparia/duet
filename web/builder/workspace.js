// The Pilot workspace (#pilot/<agent id>, or #pilot while Pilot sets up a new agent): Pilot's chat on the
// left, full height, and the agent on the right in four tabs a non-engineer can read.
//   How it works  the flow as a column of plain step cards, branches side by side; the steps Pilot just
//                 changed are outlined, and the plan's steps not done yet are faded at the end
//   Try it        talk to the saved agent (talk_panel.js)
//   Tests         the test suite (tests_panel.js)
//   Documents     the document collections the agent answers from
// A prompt agent has no steps, so How it works shows its prompt, tools and endings instead.
// The top bar undoes Pilot's last save and opens the full editor, where the same conversation continues.
import { lastDraftSeq, lastUndo, liveDraft, pendingPlan, pilotState, renderAssistant } from "./assistant_panel.js";
import { $, fill, h, icon } from "./dom.js";
import { ago } from "./home.js";
import { reachWords, testWords } from "./pilot_home.js";
import { HELPER, NODE_INFO, emit, isPrompt, normalize, state, ways } from "./state.js";
import { renderTalk } from "./talk_panel.js";
import { renderTests } from "./tests_panel.js";

const TABS = [["chat", "Chat"], ["how", "How it works"], ["try", "Try it"], ["tests", "Tests"], ["docs", "Documents"]];
// Below this width the chat and the agent don't fit side by side: the chat becomes the first tab (builder.css
// switches the layout at the same width).
const NARROW_QUERY = "(max-width: 900px)";
let narrowMedia = null;   // the MediaQueryList, made on first use (the module also loads where there is no window)
function narrow() {
  if (!narrowMedia) {
    narrowMedia = window.matchMedia(NARROW_QUERY);
    // Crossing the width moves the chat between its own column and a tab.
    narrowMedia.addEventListener("change", () => { if (state.workspace) { drawTabs(); drawPane(); } });
  }
  return narrowMedia.matches;
}
// Each kind of step in plain words, with the node type's colour and icon.
const KIND_WORDS = { conversation: "Talks", function: "Does something", code: "Does something", extract: "Checks details",
  logic_split: "Decides", transfer: "Hands over", end: "Wraps up" };
const ABOUT_CHARS = 140;   // a step card's line is cut here

// ``draft``: Pilot's unsaved draft {doc, touched, seq}, drawn instead of the saved agent while Pilot works on it.
const ws = { tab: null, draft: null, draftSeq: -1 };   // tab: set on the first draw, "chat" on a narrow screen

/** The tab showing: the chat has its own column when the screen is wide, so there it shows How it works. */
const shownTab = () => (ws.tab === "chat" && !narrow() ? "how" : ws.tab);

// A step's text in one short line, its {{slots}} as words in brackets ("{{booked_time}}" reads "[booked time]").
const shorten = (text) => {
  const t = String(text || "").replace(/\{\{\s*([\w.]+)\s*\}\}/g, (_, v) => `[${v.replace(/[_.]/g, " ")}]`).replace(/\s+/g, " ").trim();
  return t.length > ABOUT_CHARS ? `${t.slice(0, ABOUT_CHARS - 1)}...` : t;
};

/** What a step does, in one line: its fixed line in quotes, or the start of its prompt. */
function stepLine(n) {
  const said = (text) => (text ? `"${shorten(text)}"` : "");
  if (n.type === "conversation") return n.instruction?.type === "static_text" ? said(n.instruction.text) : shorten(n.instruction?.text);
  if (n.type === "end" || n.type === "transfer") return said(n.say);
  if (n.type === "function") return n.speak_during ? said(n.speak_during) : `Uses ${n.tool || "a tool"}`;
  if (n.type === "logic_split") return "Picks where to go next from what it knows.";
  if (n.type === "extract") return "Checks the details the customer gave.";
  return "";
}

function stepCard(n, changed) {
  const saved = Boolean(state.flow?.nodes.some((x) => x.id === n.id));   // a step only in the draft has no editor yet
  return h("button", { type: "button", class: `ws-step t-${n.type} ${changed.has(n.id) ? "new" : ""}`, disabled: !saved,
    title: saved ? "Open this step in the editor" : `${HELPER} is still working on this step`, onclick: () => openEditor(n.id) },
  h("span", { class: "ws-step-t" }, icon(NODE_INFO[n.type]?.icon || "message"), h("b", {}, n.name || n.id),
    h("span", { class: "ws-kind" }, KIND_WORDS[n.type] || "")),
  stepLine(n) ? h("span", { class: "ws-step-p" }, stepLine(n)) : null);
}

/** When a branch is taken, in words: a condition written as a sentence is shown; one made of rules on details
 *  (like "email exists") is not, since it reads as code. */
function whenWords(w) {
  if (w.kind === "failure") return "if it fails";
  return w.kind === "edge" && w.e.condition?.type === "prompt" ? w.e.condition.text : "";
}

/** The flow in rows from its start: each row holds the steps first reached at that depth, with the condition
 *  that leads to each when it is a branch. Steps that can happen at any point come last, apart. */
function flowRows(flow) {
  const nodeById = (id) => flow.nodes.find((n) => n.id === id);
  const seen = new Set([flow.start_node_id]);
  const rows = [];
  let row = [{ n: nodeById(flow.start_node_id), when: "" }].filter((x) => x.n);
  while (row.length) {
    rows.push(row);
    const next = [];
    for (const { n } of row) {
      for (const w of ways(n)) {
        const to = nodeById(w.e?.to);
        if (!to || seen.has(to.id)) continue;
        seen.add(to.id);
        next.push({ n: to, when: whenWords(w) });
      }
    }
    row = next;
  }
  const anytime = flow.nodes.filter((n) => n.global && !seen.has(n.id));
  const unreached = flow.nodes.filter((n) => !n.global && !seen.has(n.id));
  return { rows, anytime, unreached };
}

/** A prompt agent has no steps to draw: what it says first, what it was told, what it can use and how it ends. */
function promptInWords(agent, unsaved) {
  const list = (title, items) => (items.length ? [h("h3", {}, title), h("ul", { class: "ws-doc-list" }, items.map(([name, about]) =>
    h("li", {}, h("span", { class: "grow" }, h("b", {}, name), h("span", { class: "hint ws-line" }, shorten(about))))))] : null);
  return h("div", { class: "ws-docs" },
    unsaved ? h("p", { class: "ws-draft-note" }, h("span", { class: "spin", "aria-hidden": "true" }), `${HELPER}'s draft, not saved yet.`) : null,
    h("h3", {}, "Says first"), h("p", {}, agent.first_message || "Nothing: it waits for the person to speak."),
    h("h3", {}, "Its prompt"), h("p", { class: "ws-prompt" }, agent.prompt),
    list("Can use", agent.tools.map((t) => [t.id.replace(/_/g, " "), t.description])),
    list("Can finish by", agent.endings.map((e) => [e.type === "transfer" ? "Passing them to a person" : "Ending the conversation", `When ${e.when}`])));
}

const MAX_COLS = 3;   // branch cards side by side; more wrap into rows of this many, evenly
/** The columns for ``n`` cards: all in one row up to MAX_COLS, else rows as even as they can be (4 is 2 + 2). */
const cols = (n) => `--cols: ${n <= MAX_COLS ? n : Math.ceil(n / Math.ceil(n / MAX_COLS))}`;

function howItWorks(pane) {
  pane.classList.add("dots");
  const planned = pendingPlan();
  const ghost = planned.map((t) => h("div", { class: "ws-step ghost" }, h("span", { class: "ws-step-t" }, icon("sparkle"), h("b", {}, t.text)),
    h("span", { class: "ws-step-p" }, t.status === "in_progress" ? `${HELPER} is on this now.` : "Next on the plan.")));
  const draft = ws.draft;
  // On a new agent every step is new, so only an agent already saved gets its changing steps outlined.
  const flow = draft?.doc || state.flow, changed = draft ? (state.flow ? draft.touched : new Set()) : state.hot;
  if (isPrompt(flow)) return fill(pane, promptInWords(flow, Boolean(draft)));
  if (!flow?.nodes.length) {
    return fill(pane, h("div", { class: "ws-flow" },
      h("p", { class: "ws-empty" }, pilotState().busy ? `${HELPER} is setting up your agent. Its steps appear here as they are saved.`
        : `Tell ${HELPER} what your agent should do. Its steps appear here.`), ghost.flatMap((g, i) => (i ? [h("span", { class: "ws-link" }), g] : [g]))));
  }
  const { rows, anytime, unreached } = flowRows(flow);
  const card = (n) => stepCard(n, changed);
  const out = [];
  rows.forEach((row, i) => {
    if (i) out.push(h("span", { class: "ws-link", "aria-hidden": "true" }));
    out.push(row.length === 1 && !row[0].when ? card(row[0].n)
      : h("div", { class: "ws-fork", style: cols(row.length) }, row.map(({ n, when }) => h("div", {}, h("p", { class: "ws-when" }, shorten(when)), card(n)))));
  });
  if (ghost.length) out.push(h("span", { class: "ws-link", "aria-hidden": "true" }), ...ghost);
  fill(pane, h("div", { class: "ws-flow" },
    draft ? h("p", { class: "ws-draft-note" }, h("span", { class: "spin", "aria-hidden": "true" }),
      state.flow ? `${HELPER}'s draft, not saved yet. Outlined steps are the ones it is changing.`
        : `${HELPER}'s first draft, not saved yet.`) : null, out,
    anytime.length ? [h("h3", {}, "At any point"), h("div", { class: "ws-fork", style: cols(anytime.length) }, anytime.map((n) =>
      h("div", {}, h("p", { class: "ws-when" }, shorten(n.global?.condition)), card(n))))] : null,
    unreached.length ? [h("h3", {}, "Not connected yet"), h("div", { class: "ws-fork", style: cols(unreached.length) }, unreached.map(card))] : null));
}

function documents(pane) {
  const kbs = state.flow.knowledge_bases;
  fill(pane, h("div", { class: "ws-docs" },
    h("h2", {}, "Documents"),
    h("p", { class: "hint" }, `What the agent can answer from: price lists, FAQs, manuals. Upload them on the Documents page, then ask ${HELPER} to use them.`),
    kbs.length ? h("ul", { class: "ws-doc-list" }, kbs.map((k) => h("li", {}, icon("book"), h("span", { class: "grow" }, k.title || k.id),
      k.quarry_kb_id ? h("a", { href: `#knowledge/${encodeURIComponent(k.quarry_kb_id)}` }, "Open its files") : h("span", { class: "hint" }, "Written in the agent"))))
      : h("p", { class: "ws-empty" }, "This agent answers from no documents yet."),
    h("a", { class: "button", href: "#knowledge" }, icon("upload"), "Add documents")));
}

function drawPane() {
  const pane = $("#wsPane");
  if (!pane) return;
  pane.className = "ws-pane";
  fill(pane);
  const tab = shownTab();
  document.body.classList.toggle("ws-on-chat", tab === "chat");
  if (tab === "chat") return;
  if (tab === "how") return howItWorks(pane);
  if (!state.flow) return fill(pane, h("p", { class: "ws-empty" }, `This appears after ${HELPER} first saves your agent.`));
  const body = h("div", { class: `ws-inner ws-${tab}` });
  pane.append(body);
  if (tab === "try") renderTalk(body, drawPane);
  else if (tab === "tests") renderTests(body, drawPane);
  else documents(pane);
}

/** The latest test run as a coloured pill in the top bar: green at a good pass rate, amber below it. */
function testPill(run) {
  const [words, cls] = testWords(run);
  return h("span", { class: `pill ${cls}` }, h("i", { class: "dot", "aria-hidden": "true" }), words);
}

function drawTop() {
  const p = pilotState(), summary = state.agents.find((a) => a.id === state.agentId);
  const name = state.flow?.name || p.newName || "New agent";
  const saved = state.saveNote || (summary?.updated_at ? `Saved ${ago(summary.updated_at)}` : p.busy ? `${HELPER} is setting it up` : "Not saved yet");
  const undo = lastUndo();
  fill($("#wsTop"),
    h("a", { class: "button ghost icon-only", href: "#", title: "Back to the start", "aria-label": "Back to the start" }, icon("back")),
    h("span", { class: "ws-name" }, name),
    state.flow ? h("span", { class: "chip" }, reachWords(state.flow.channels)) : null,
    state.flow && summary?.latest_run?.conversations ? testPill(summary.latest_run) : null,
    h("span", { class: "ws-saved", "aria-live": "polite" }, saved),
    h("span", { class: "grow" }),
    // On a narrow screen the labels hide (builder.css) and the buttons keep their icon and name
    undo ? h("button", { type: "button", class: "ghost", title: `Undo ${HELPER}'s last change`, onclick: undo },
      icon("refresh"), h("span", { class: "lbl" }, `Undo ${HELPER}'s last change`)) : null,
    state.flow ? h("button", { type: "button", title: "Open in editor", onclick: () => openEditor() },
      icon("grid"), h("span", { class: "lbl" }, "Open in editor")) : null,
    state.flow?.channels?.includes("chat") ? h("button", { type: "button", class: "primary", title: "Put it live on your website",
      onclick: () => openEditor(null, "website") }, icon("globe"), h("span", { class: "lbl" }, "Put it live")) : null);
}

function drawTabs() {
  const run = state.agents.find((a) => a.id === state.agentId)?.latest_run;
  // The latest test run, or how many tests the agent has before any run.
  const tests = !state.flow ? null : run?.conversations ? testWords(run)[0].replace(" tests pass", " pass")
    : state.flow.tests.length ? `${state.flow.tests.length} to run` : "none yet";
  const count = { tests,
    docs: state.flow?.knowledge_bases.length || null };
  const on = shownTab();
  fill($("#wsTabs"), TABS.map(([key, label]) => h("button", { type: "button", role: "tab", class: `${on === key ? "on" : ""} ws-tab-${key}`,
    "aria-selected": String(on === key), onclick: () => { ws.tab = key; drawTabs(); drawPane(); } },
  label, count[key] ? h("span", { class: "count" }, count[key]) : null)));
}

/** Leave for the full editor, on the same agent, with Pilot's conversation open there (or another drawer). */
export function openEditor(nodeId = null, mode = "assistant") {
  state.workspace = false;
  state.mode = nodeId ? "settings" : mode;
  if (nodeId) Object.assign(state, { selected: { kind: "node", id: nodeId }, settingsTab: "node" });
  history.replaceState(null, "", `#${encodeURIComponent(state.agentId)}`);
  emit("opened");
}

/** Show the workspace; main.js has opened the agent named in the link, or none while Pilot sets one up. */
export function renderWorkspace() {
  if (!ws.tab || (!state.flow && narrow())) ws.tab = narrow() ? "chat" : "how";   // nothing to preview yet: show the chat   // nothing to preview yet: on a phone, show the chat
  drawTop();
  drawTabs();
  drawPane();
  renderAssistant($("#wsChat"));   // moves Pilot's chat here, and follows the agent opened
}

/** Redraw what Pilot's progress changes: the top bar, the counts, and the flow preview. */
export function refreshWorkspace() {
  if (!state.workspace) return;
  drawTop();
  drawTabs();
  if (shownTab() === "how") drawPane();
  followDraft();
}

/** Fetch Pilot's draft when it has proposed something new, and drop it once it is saved. */
async function followDraft() {
  const seq = lastDraftSeq();
  if (seq === ws.draftSeq) return;
  ws.draftSeq = seq;
  const draft = await liveDraft();
  if (seq !== ws.draftSeq) return;   // a newer one is on its way
  ws.draft = draft && { ...draft, doc: normalize(draft.doc) };
  if (shownTab() === "how") drawPane();
}
