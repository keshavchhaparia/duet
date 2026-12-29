// Talk: the drawer where a person talks to the agent's saved version, as in a real conversation and nothing
// else. Chat (and voice + screen) is played through the test suite (POST /suite/play, the same mock tools a
// run uses, one of them can be made to fail) in the same CopilotKit chat window as the chat page
// (/static/vendor/duet-chat.js, over AG-UI to /suite/play/{id}/run); a voice call is a real browser call
// (voice_call.js) shown as a transcript, with what the engine did between the lines (engine_view.js). The path walked
// lights on the canvas as it goes. When the conversation ends, it can be saved as
// a test case: a model drafts it, and the Tests drawer opens on that draft to review and keep it.
import { problem, suite } from "./api.js";
import { add, h, icon } from "./dom.js";
import { save } from "./edit.js";
import { engineNow, follow, nowhere } from "./engine_view.js";
import { emit, isPrompt, nodeById, state } from "./state.js";
import { MODE_LABELS, agentModes, lightPath, loadTests, tests } from "./tests_panel.js";
import { reviewPlayed } from "./tests_sets.js";
import { VoiceCall } from "./voice_call.js";

// The reply a broken tool gives, the same one generated tool-failure cases use.
const TOOL_FAILURE = { error: "HTTPStatusError: 503 Service Unavailable (simulated failure)" };
const CALL = "call";   // a real voice call; the other kinds are the suite's play modes
const KIND_LABELS = { chat: "Chat", screen: "Voice + screen", [CALL]: "Call" };

/** One conversation at a time. ``lines``: a call's transcript, [{role, text, key}], what the engine did
 * among them (role "engine"); ``at``: where a call is; ``conv``: a played one,
 * {id, path, ended, said}; ``over``: it ended (by the agent or the person). */
export const talk = {
  agentId: null, kind: null, broken: "", lines: [], at: nowhere(), conv: null, voice: null, status: "",
  busy: false, over: false, error: "", note: "", into: "", drafting: false, pending: null,
  shown: new Set(),   // lines already drawn: only a new one fades in (a call redraws on every word)
};

// The chat window of a played conversation. Its element is kept across redraws (the drawer is redrawn
// whole), so the window and a reply being written survive them. Moving it resets its scroll, so where it
// was scrolled to is remembered (``scrolled``) and put back after each redraw.
const window_ = { host: null, chat: null, scrolled: null };
const CHAT_LABELS = { chatInputPlaceholder: "Message the agent", chatDisclaimerText: "" };

let redraw = () => {};

/** During a call through a flow the canvas is there to watch: what is for editing it steps aside. */
const watching = (on) => document.body.classList.toggle("watching", on);

/** The kinds this agent can be talked to in: chat and voice + screen are played, voice is a real call. */
function kinds() {
  const modes = agentModes();
  return [...modes.filter((m) => m !== "voice"), ...(modes.includes("voice") ? [CALL] : [])];
}

function reset() {
  talk.voice?.stop();
  Object.assign(talk, { lines: [], at: nowhere(), conv: null, voice: null, status: "", busy: false, over: false, error: "", note: "", drafting: false,
    shown: new Set() });
}

function closeWindow() {
  window_.chat?.unmount();
  Object.assign(window_, { host: null, chat: null, scrolled: null });
}

/** Open the drawer from elsewhere (the top bar's Call) in ``kind``, starting a fresh conversation. */
export function talkTo(kind) { talk.pending = kind; }

async function start() {
  reset();
  if (state.dirty && !(await save("saved to talk to it"))) { talk.error = "Save the agent first: you talk to its saved version."; return redraw(); }
  talk.busy = true;
  redraw();
  if (talk.kind === CALL) { closeWindow(); return startCall(); }
  await openWindow();
  talk.busy = false;
  redraw();
}

/** A played conversation in the chat window: a new one each time, of the kind and broken tool chosen now. */
async function openWindow() {
  const connect = async () => {
    const res = await suite.playStart(state.agentId, { mode: talk.kind, tool_overrides: talk.broken ? { [talk.broken]: TOOL_FAILURE } : {} });
    if (!res.ok) throw new Error(problem(res));
    talk.conv = { id: res.body.id, path: res.body.path, ended: res.body.ended, said: 0 };
    lightPath(res.body.path);
    return { threadId: res.body.id, url: suite.playRunUrl(res.body.id) };
  };
  if (window_.chat) return window_.chat.restart();
  window_.host = h("div", { class: "talk-window" });
  const { mountChat } = await import("/static/vendor/duet-chat.js");
  window_.chat = await mountChat(window_.host, { connect, onState: took, labels: CHAT_LABELS,
    onError: (message) => { talk.error = message; redraw(); } });
  // Scroll events stay inside the shadow root, so they are heard there.
  window_.host.shadowRoot.addEventListener("scroll", (ev) => {
    if (ev.target instanceof Element && ev.target.isConnected) window_.scrolled = { el: ev.target, top: ev.target.scrollTop };
  }, { capture: true });
}

/** A played conversation's new state (every STATE_SNAPSHOT): its path on the canvas, whether it ended. Only
 * an ending redraws the drawer: the chat window draws the rest itself. */
function took({ path, ended, said }) {
  if (!talk.conv) return;
  Object.assign(talk.conv, { path, ended, said });
  if (talk.error) { talk.error = ""; redraw(); }
  lightPath(path);
  if (ended && !talk.over) { talk.over = true; redraw(); }
}

const stepName = (id) => nodeById(id)?.name || id;
const hasSteps = () => !isPrompt();

function engineDid(event) {
  for (const text of follow(talk.at, event, stepName)) talk.lines.push({ role: "engine", text, key: `e${talk.lines.length}` });
  if (hasSteps()) lightPath(talk.at.path, talk.at.ended ? null : talk.at.node);
  redraw();
}

async function startCall() {
  if (hasSteps()) lightPath([]);
  const call = new VoiceCall(state.agentId, {
    status: (text) => { talk.status = text; redraw(); },
    line: (role, text, key) => {
      const at = talk.lines.findIndex((l) => l.key === key);
      if (at >= 0) talk.lines[at].text = text; else talk.lines.push({ role, text, key });
      redraw();
    },
    engine: engineDid,
    ended: () => {
      talk.over = true; talk.voice = null;
      watching(false);
      if (hasSteps()) lightPath(talk.at.path);
      redraw();
    },
  });
  talk.voice = call;
  watching(hasSteps());
  try {
    await call.start();
  } catch (e) {
    talk.voice = null;
    watching(false);
    talk.error = `The call could not start: ${e?.message || e}. Check that the microphone is allowed.`;
  }
  talk.busy = false;
  redraw();
}

function end() {
  if (talk.voice) talk.voice.stop();   // its ended() marks it over
  else { window_.chat?.end(); talk.over = true; redraw(); }
}

async function saveAsTest() {
  Object.assign(talk, { drafting: true, error: "" });
  redraw();
  const body = { note: talk.note, set_id: talk.into || null };
  const res = talk.conv
    ? await suite.playCase(talk.conv.id, body)
    : await suite.callCase(state.agentId, { ...body, transcript: talk.lines.filter((l) => l.role !== "engine").map(({ role, text }) => ({ role, text })) });
  talk.drafting = false;
  if (!res.ok) { talk.error = problem(res); return redraw(); }
  reviewPlayed(res.body.case, talk.into, () => emit("panel"));
  state.mode = "sim";
  emit("rail");
  emit("panel");
}

// ---- the view ------------------------------------------------------------------------------------------

function head(rerender) {
  const options = kinds();
  const pick = (k) => { talk.kind = k; reset(); if (k === CALL) rerender(); else start(); };
  const tools = state.flow?.tools || [];
  const broken = tools.length && talk.kind !== CALL
    ? h("select", { class: "small", title: "Make one tool fail in the next conversation", "aria-label": "Make a tool fail",
      onchange: (ev) => { talk.broken = ev.target.value; start(); } },
    h("option", { value: "" }, "Tools answer"), tools.map((t) => h("option", { value: t.id, selected: talk.broken === t.id }, `${t.id} fails`)))
    : null;
  return h("div", { class: "talk-head", role: "toolbar", "aria-label": "Talk to it" },
    options.length > 1 ? h("div", { class: "seg small", role: "tablist", "aria-label": "Talk as" }, options.map((k) =>
      h("button", { type: "button", role: "tab", class: talk.kind === k ? "on" : "", "aria-selected": String(talk.kind === k),
        onclick: () => talk.kind !== k && pick(k) }, icon(k === CALL ? "phone" : "message"), KIND_LABELS[k] || MODE_LABELS[k]))) : null,
    h("span", { class: "grow" }),
    broken,
    talk.kind !== CALL && !talk.over ? h("button", { type: "button", class: "ghost small", disabled: !talk.conv, onclick: end,
      title: "End the conversation here" }, "End") : null,
    h("button", { type: "button", class: "ghost small icon-only", title: "Start over", "aria-label": "Start over", onclick: () => start() }, icon("refresh")));
}

/** A call's transcript, as it is heard. */
function transcript() {
  const log = h("div", { class: "talk-log", "aria-live": "polite" },
    talk.lines.length || talk.busy || talk.voice ? null : h("div", { class: "empty" },
      h("p", {}, "Start a call and talk to the agent. What you both say shows here, with what the engine does in between.")),
    talk.lines.map((l) => {
      const fresh = !talk.shown.has(`${l.role}${l.key}`);
      talk.shown.add(`${l.role}${l.key}`);
      return h("div", { class: `bubble ${l.role}${fresh ? " fresh" : ""}` }, l.text);
    }));
  requestAnimationFrame(() => { log.scrollTop = log.scrollHeight; });
  return log;
}

function callBar() {
  return h("div", { class: "talk-composer call" },
    talk.voice ? h("span", { class: "live-dot", "aria-hidden": "true" }) : null,
    h("span", { class: "grow call-status" }, talk.voice ? talk.status || "Connecting..." : "Uses your microphone. Tools answer from their mocks."),
    talk.voice
      ? h("button", { type: "button", class: "danger", onclick: end }, icon("phone"), "End call")
      : h("button", { type: "button", class: "primary", disabled: talk.busy, onclick: () => start() }, icon("phone"), talk.busy ? "Starting..." : "Start call"));
}

/** Once it is over: save it as a test, or not. */
function ending() {
  const said = talk.kind === CALL ? talk.lines.some((l) => l.role === "user") : talk.conv?.said > 0;
  const into = h("select", { "aria-label": "Save into", onchange: (ev) => { talk.into = ev.target.value; } },
    h("option", { value: "" }, "into a new set"),
    tests.sets.filter((s) => s.kind !== "imported").map((s) => h("option", { value: s.id, selected: talk.into === s.id }, `into ${s.name}`)));
  const ended = talk.conv?.ended;
  return h("section", { class: "talk-end", "aria-label": "Conversation over" },
    h("p", { class: "talk-end-title" }, ended ? `Ended at ${ended}.` : "Conversation over."),
    said ? [
      h("p", { class: "hint" }, "Save it as a test so every run replays it. If the agent got something wrong, say what should have happened."),
      h("textarea", { rows: 2, placeholder: "What should have happened? (optional)", "aria-label": "What should have happened",
        oninput: (ev) => { talk.note = ev.target.value; } }, talk.note),
      h("div", { class: "row" }, into, h("span", { class: "grow" }),
        h("button", { type: "button", class: "ghost", onclick: () => start() }, "Don't save"),
        h("button", { type: "button", class: "primary", disabled: talk.drafting, onclick: saveAsTest },
          icon("sparkles"), talk.drafting ? "Writing the test..." : "Save as test")),
    ] : h("div", { class: "row end" }, h("button", { type: "button", class: "primary", onclick: () => start() }, icon("refresh"), "Talk again")));
}

export function renderTalk(body, rerender) {
  redraw = rerender;
  body.classList.add("talk-body");
  if (!loadTests(rerender)) return add(body, h("p", { class: "hint", "aria-busy": "true" }, "Loading..."));
  if (tests.error) return add(body, h("p", { class: "note bad", role: "alert" }, tests.error));
  const options = kinds();
  if (talk.agentId !== state.agentId) { reset(); closeWindow(); Object.assign(talk, { agentId: state.agentId, kind: null, broken: "", into: "" }); }
  if (talk.pending) {   // the top bar's Call: a fresh conversation of that kind, started at once
    const k = talk.pending;
    talk.pending = null;
    if (options.includes(k)) { talk.kind = k; reset(); if (k === CALL) queueMicrotask(start); }
  }
  if (!options.includes(talk.kind)) talk.kind = options[0] || null;
  if (!talk.kind) return add(body, h("p", { class: "note bad" }, "This agent has no channel to talk to it in."));
  // A chat starts on its own when the drawer opens; a call waits for its button (it needs the microphone).
  if (!talk.conv && !talk.busy && !talk.over && !talk.error && talk.kind !== CALL && !talk.lines.length) queueMicrotask(start);
  const call = talk.kind === CALL;
  add(body, head(rerender), call && talk.at.node ? engineNow(talk.at, hasSteps() ? stepName(talk.at.node) : "") : null,
    call ? transcript() : window_.host,
    talk.error ? h("p", { class: "note bad talk-error", role: "alert" }, talk.error) : null,
    talk.over ? ending() : call ? callBar() : null);
  const was = window_.scrolled;
  if (!call && was) requestAnimationFrame(() => { was.el.scrollTop = was.top; });
}
