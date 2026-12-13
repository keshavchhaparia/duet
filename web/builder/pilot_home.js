// The Pilot home, where the builder opens: one big box to describe an agent in your own words, a few ideas,
// and the agents already made, in plain words. Sending the box starts a conversation with Pilot and opens the
// Pilot workspace (workspace.js), where the agent takes shape beside the chat. The full Agents page with every
// card and its flow drawn small is still at #agents (home.js).
import { startPilot } from "./assistant_panel.js";
import { $, fill, h, icon } from "./dom.js";
import { HELPER, state } from "./state.js";

// Where customers reach the agent: the segmented choice under the box, and what Pilot is told.
const REACH = [["Phone calls", ["voice"]], ["Chat", ["chat"]], ["Both", ["voice", "chat"]]];
const IDEAS = [
  "Receptionist for a dental clinic",
  "Order and refund help for an online shop",
  "Qualify leads from my website",
  "Walk new users through my app",
];
const GOOD_PASS_RATE = 0.8;   // a test result at or above this reads as good on a card, below it as a warning

let reach = 2;   // index into REACH, kept while the page is redrawn
let draft = "";  // what is typed in the box, kept while the page is redrawn

/** "Calls", "Chat" or "Calls and chat" for an agent's channels. */
export function reachWords(channels = []) {
  const call = channels.includes("voice"), chat = channels.includes("chat");
  return call && chat ? "Calls and chat" : call ? "Calls" : chat ? "Chat" : "";
}

/** The latest test run in plain words, with how it reads: ["11 of 12 tests pass", "ok"]. */
export function testWords(run) {
  if (!run || !run.conversations) return ["Not tested yet", "warn"];
  if (run.status === "running") return ["Tests running", ""];
  return [`${run.passed} of ${run.conversations} tests pass`, run.pass_rate >= GOOD_PASS_RATE ? "ok" : "warn"];
}

function agentCard(a) {
  const [tests, cls] = testWords(a.latest_run);
  return h("a", { class: "ph-card", href: `#pilot/${encodeURIComponent(a.id)}` },
    h("b", {}, a.name),
    a.about ? h("p", {}, a.about) : null,
    h("span", { class: "chips" },
      reachWords(a.channels) ? h("span", { class: "chip" }, reachWords(a.channels)) : null,
      a.websites ? h("span", { class: "chip" }, "On your website") : null,
      h("span", { class: `chip ${cls}` }, cls === "ok" ? icon("check") : null, tests)));
}

async function go(text, send) {
  if (!text.trim()) return;
  send.disabled = true;
  if (await startPilot(text.trim(), REACH[reach][1])) {
    draft = "";
    location.hash = "#pilot";
  } else send.disabled = false;
}

export function renderPilotHome() {
  const box = h("textarea", { id: "phAsk", rows: 3, value: draft,
    placeholder: "For example: answer the phone for my dental clinic, book and move appointments, and answer questions about prices" });
  const send = h("button", { type: "button", class: "primary ph-send", title: "Start building (Enter)", "aria-label": "Start building" }, icon("arrowUp"));
  box.addEventListener("input", () => { draft = box.value; });
  box.addEventListener("keydown", (ev) => { if (ev.key === "Enter" && !ev.shiftKey) { ev.preventDefault(); send.click(); } });
  send.addEventListener("click", () => go(box.value, send));
  const seg = h("span", { class: "seg ph-seg", role: "group", "aria-label": "Where customers reach it" },
    REACH.map(([label], i) => h("button", { type: "button", class: i === reach ? "on" : "", "aria-pressed": String(i === reach),
      onclick: () => { reach = i; renderPilotHome(); $("#phAsk")?.focus(); } }, label)));
  const typing = document.activeElement?.id === "phAsk";   // a redraw (fresh agent list) keeps the cursor
  const agents = [...state.agents].sort((x, y) => String(y.updated_at || "").localeCompare(String(x.updated_at || "")));
  fill($("#home"), h("div", { class: "ph" },
    h("div", { class: "ph-hero" },
      h("h1", {}, "What should your agent do?"),
      h("p", { class: "ph-sub" }, `Describe it in your own words. ${HELPER} builds it, tests it with pretend customers, and shows you the result.`),
      h("div", { class: "ph-ask" },
        h("label", { class: "visually-hidden", for: "phAsk" }, "Describe your agent"), box,
        h("div", { class: "ph-row" }, seg,
          h("a", { class: "button ghost", href: "#knowledge", title: "Upload price lists, FAQs or manuals for your agents to answer from" },
            icon("upload"), "Add your documents"),
          h("span", { class: "grow" }), send)),
      h("div", { class: "ph-ideas" }, IDEAS.map((idea) => h("button", { type: "button", class: "ph-idea", onclick: (ev) => go(idea, ev.currentTarget) }, idea)))),
    agents.length ? h("section", { class: "ph-yours", "aria-label": "Your agents" },
      h("div", { class: "ph-yours-head" }, h("h2", {}, "Your agents"), h("a", { href: "#agents" }, "See them all")),
      h("div", { class: "ph-cards" }, agents.map(agentCard))) : null));
  if (typing) { box.focus(); box.setSelectionRange(box.value.length, box.value.length); }
}
