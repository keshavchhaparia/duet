// Duet on any website, with one script tag:
//
//   <script type="module" src="https://<duet>/static/embed/duet-embed.js" data-site-key="<key>"></script>
//
// A floating button opens a panel to chat with the site's flow agent, or talk to it (the mic button).
// Each turn carries what the person sees (page-context.js: the accessibility tree, personal data stripped,
// trimmed to the server's token budget). The agent can point at one thing on the page: a ring around it,
// scrolled into view. It cannot click or type for the person.
//
// The website reports what happens in it, which moves the agent's flow on:
//
//   window.duet.event("project_created", { project_created: "yes", project_name: "Apollo" })
//
// Calls made before this script has loaded are kept if the page first sets
//   window.duet = window.duet || { queue: [] , event(n, v) { this.queue.push([n, v]); } };
//
// Chat runs over AG-UI (/api/flows/run, duet/flows/chat_api.py); voice is a browser call (/api/offer?flow=)
// whose page socket (/companion/ws) carries the page, the events and the pointing.
//
// Optional attributes on the script tag: data-ring-seconds (how long a ring stays, default 8).

import { capture, redact } from "./page-context.js";

const SCRIPT = [...document.querySelectorAll("script[data-site-key]")].find((s) => s.src === import.meta.url)
  || document.querySelector("script[data-site-key]");
const BASE = new URL(import.meta.url).origin;
const SITE_KEY = SCRIPT?.dataset.siteKey || "";
const RING_MS = (Number(SCRIPT?.dataset.ringSeconds) || 8) * 1000;
const STORE = `duet-embed:${SITE_KEY}`;  // sessionStorage: the chat survives reloads and page changes
const PIPECAT = "https://cdn.jsdelivr.net/npm/@pipecat-ai/client-js@1.13.1/+esm";
const PIPECAT_WEBRTC = "https://cdn.jsdelivr.net/npm/@pipecat-ai/small-webrtc-transport@1.10.8/+esm";
const PAGE_SETTLE_MS = 400;  // after a route change or DOM change, wait for the page to settle before reading it

function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c != null) el.append(c);
  return el;
}

const STYLES = `
:host { all: initial; }
.launcher { position: fixed; right: 20px; bottom: 20px; z-index: 2147483000; border: 0; border-radius: 28px;
  padding: 12px 18px; background: #1f4e79; color: #fff; font: 600 14px system-ui, sans-serif; cursor: pointer;
  box-shadow: 0 6px 20px rgba(0,0,0,.2); }
.panel { position: fixed; right: 20px; bottom: 20px; z-index: 2147483001; width: 360px; max-height: min(560px, 80vh);
  display: flex; flex-direction: column; background: #fff; border-radius: 14px; overflow: hidden;
  box-shadow: 0 12px 40px rgba(0,0,0,.25); font: 14px/1.45 system-ui, sans-serif; color: #1d2530; }
.panel[hidden], .launcher[hidden] { display: none; }
header { display: flex; align-items: center; gap: 8px; padding: 12px 14px; background: #1f4e79; color: #fff; }
header .title { flex: 1; font-weight: 600; }
header .status { font-size: 12px; opacity: .85; }
header button { border: 0; background: rgba(255,255,255,.15); color: #fff; border-radius: 8px; padding: 5px 9px;
  cursor: pointer; font: inherit; font-size: 13px; }
header button.live { background: #d64545; }
.log { flex: 1; overflow-y: auto; padding: 12px; display: flex; flex-direction: column; gap: 8px; min-height: 200px; }
.msg { max-width: 85%; padding: 8px 11px; border-radius: 12px; white-space: pre-wrap; word-wrap: break-word; }
.msg.agent { background: #eef2f7; align-self: flex-start; }
.msg.you { background: #1f4e79; color: #fff; align-self: flex-end; }
.msg.note { align-self: center; background: none; color: #6b7684; font-size: 12px; padding: 0; }
.msg.error { align-self: center; color: #b42318; font-size: 12px; }
form { display: flex; gap: 6px; padding: 10px; border-top: 1px solid #e5e9ef; }
input { flex: 1; border: 1px solid #cdd5df; border-radius: 8px; padding: 8px 10px; font: inherit; }
form button { border: 0; background: #1f4e79; color: #fff; border-radius: 8px; padding: 8px 12px; font: inherit; cursor: pointer; }
.ring { position: fixed; z-index: 2147482999; pointer-events: none; border: 3px solid #f5a524; border-radius: 10px;
  box-shadow: 0 0 0 4px rgba(245,165,36,.3); transition: all .15s ease-out; }
.ring[hidden] { display: none; }
`;

// ---- the panel --------------------------------------------------------------------------------------

class Panel {
  constructor(name, voice, handlers) {
    const host = this.host = h("div", { "data-duet-embed": "" });
    const root = host.attachShadow({ mode: "open" });
    this.log = h("div", { class: "log", role: "log", "aria-live": "polite" });
    this.input = h("input", { placeholder: "Ask how to do something", "aria-label": "Message" });
    this.status = h("span", { class: "status" });
    this.mic = voice ? h("button", { type: "button", title: "Talk instead of typing", onclick: handlers.mic }, "Talk") : null;
    this.panel = h("section", { class: "panel", hidden: true, "aria-label": name },
      h("header", {}, h("span", { class: "title" }, name), this.status, this.mic,
        h("button", { type: "button", "aria-label": "Close", onclick: () => this.show(false) }, "Close")),
      this.log,
      h("form", { onsubmit: (e) => { e.preventDefault(); const t = this.input.value.trim(); if (t) { this.input.value = ""; handlers.send(t); } } },
        this.input, h("button", { type: "submit" }, "Send")));
    this.launcher = h("button", { class: "launcher", type: "button", onclick: () => { this.show(true); handlers.open(); } }, "Need a hand?");
    this.ring = h("div", { class: "ring", hidden: true });
    root.append(h("style", {}, STYLES), this.ring, this.launcher, this.panel);
    document.body.append(host);
    new MutationObserver(() => this.stayUsable()).observe(document.body,
      { subtree: true, childList: true, attributes: true, attributeFilter: ["open"] });
  }

  // A native modal dialog (showModal) makes everything outside it inert, this panel included, and nothing
  // can be drawn above it from outside. So while one is open the panel lives inside it, and goes back to
  // the body when it closes. The shadow root moves with it, so the conversation is kept.
  stayUsable() {
    const modals = [...document.querySelectorAll("dialog[open]")].filter((d) => d.matches(":modal"));
    const home = modals[modals.length - 1] || document.body;
    if (this.host.parentElement !== home) {
      const typing = this.host.shadowRoot.activeElement === this.input;
      home.append(this.host);
      if (typing) this.input.focus();
    }
  }

  show(open) {
    this.panel.hidden = !open;
    this.launcher.hidden = open;
    sessionStorage.setItem(`${STORE}:open`, open ? "1" : "");
    if (open) this.input.focus();
  }

  add(kind, text = "") {
    const el = h("div", { class: `msg ${kind}` }, text);
    this.log.append(el);
    this.log.scrollTop = this.log.scrollHeight;
    return el;
  }

  append(el, text) {
    el.textContent += text;
    this.log.scrollTop = this.log.scrollHeight;
  }
}

// ---- pointing: a ring around one element, scrolled into view -----------------------------------------

class Pointer {
  constructor(ring) {
    this.ring = ring;
    this.target = null;
    addEventListener("click", (e) => { if (this.target?.contains(e.target)) this.clear(); }, true);
  }

  // Every frame while a ring shows: the page scrolls, animates, or removes the element (a dialog closes).
  follow() {
    if (!this.target) return;
    this.place();
    requestAnimationFrame(() => this.follow());
  }

  // Only an element of the page the person still has open: the action names the path it was made for.
  point(action) {
    const el = document.querySelector(`[data-duet-ref="${CSS.escape(action.ref)}"]`);
    if (!el || action.path !== (redact(location.pathname) || "/")) return false;
    const following = Boolean(this.target);
    this.target = el;
    el.scrollIntoView({ behavior: "smooth", block: "center", inline: "nearest" });
    this.ring.hidden = false;
    if (!following) this.follow();
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.clear(), RING_MS);
    return true;
  }

  place() {
    if (!this.target) return;
    const r = this.target.getBoundingClientRect(), pad = 4;
    if (!this.target.isConnected || !r.width) return this.clear();
    Object.assign(this.ring.style, { left: `${r.left - pad}px`, top: `${r.top - pad}px`,
      width: `${r.width + 2 * pad}px`, height: `${r.height + 2 * pad}px` });
  }

  clear() {
    this.target = null;
    this.ring.hidden = true;
  }
}

// ---- chat over AG-UI ------------------------------------------------------------------------------------

async function* agUiEvents(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value;
    let end;
    while ((end = buffer.indexOf("\n\n")) >= 0) {
      const data = buffer.slice(0, end).split("\n").filter((l) => l.startsWith("data:")).map((l) => l.slice(5).trimStart()).join("\n");
      buffer = buffer.slice(end + 2);
      if (data) yield JSON.parse(data);
    }
  }
}

class Chat {
  constructor(config, ui, pointer, budget) {
    Object.assign(this, { config, ui, pointer, budget });
    this.session = sessionStorage.getItem(`${STORE}:session`);
    this.started = sessionStorage.getItem(`${STORE}:started`) === "1";
    this.queue = Promise.resolve();  // one run at a time: the server refuses a second one
    this.pointed = false;             // the last reply pointed at something: a page change is the next step
  }

  async ensureSession() {
    if (this.session) return;
    const r = await fetch(`${BASE}/api/flows/sessions`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ agent_id: this.config.agent_id }) });
    if (!r.ok) throw new Error(`could not start a chat (${r.status})`);
    this.session = (await r.json()).session_id;
    sessionStorage.setItem(`${STORE}:session`, this.session);
  }

  // The conversation so far, after a reload or on another page of a multi-page site.
  async restore() {
    if (!this.session) return;
    const r = await fetch(`${BASE}/api/flows/sessions/${this.session}`);
    if (!r.ok) { this.session = null; this.started = false; sessionStorage.removeItem(`${STORE}:session`); return; }
    for (const m of (await r.json()).messages) {
      if (m.content.startsWith("App event:")) continue;
      this.ui.add(m.role === "user" ? "you" : "agent", m.content);
    }
  }

  enqueue(job) {
    this.queue = this.queue.then(job).catch((e) => this.ui.add("error", String(e.message || e)));
    return this.queue;
  }

  open() {
    return this.enqueue(async () => {
      if (this.started) return;
      await this.ensureSession();
      await this.run({});
      this.started = true;
      sessionStorage.setItem(`${STORE}:started`, "1");
    });
  }

  send(text) {
    this.ui.add("you", text);
    return this.enqueue(async () => {
      await this.ensureSession();
      await this.run({ messages: [{ id: crypto.randomUUID(), role: "user", content: text }] });
    });
  }

  // Before the conversation starts, an event is settled quietly; after, the agent answers it.
  event(name, values) {
    return this.enqueue(async () => {
      await this.ensureSession();
      await this.run({ forwardedProps: { duetEvent: { name, values } } });
    });
  }

  navigated() {
    if (this.started && this.pointed) this.event("navigated", {});
  }

  async run({ messages = [], forwardedProps = {} }) {
    const input = { threadId: this.session, runId: crypto.randomUUID(), state: {}, tools: [], context: [], messages,
      forwardedProps: { ...forwardedProps, duetPage: capture(document, this.budget) } };
    const r = await fetch(`${BASE}/api/flows/run`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input) });
    if (!r.ok) throw new Error(`the agent could not answer (${r.status})`);
    let bubble = null;
    this.pointed = false;
    for await (const ev of agUiEvents(r)) {
      if (ev.type === "TEXT_MESSAGE_START") bubble = this.ui.add("agent");
      else if (ev.type === "TEXT_MESSAGE_CONTENT" && bubble) this.ui.append(bubble, ev.delta);
      else if (ev.type === "CUSTOM" && ev.name === "duet.page_action") this.pointed = this.pointer.point(ev.value) || this.pointed;
      else if (ev.type === "RUN_ERROR") throw new Error(ev.message);
    }
  }
}

// ---- voice: a browser call to the same agent ---------------------------------------------------------------

class Voice {
  constructor(config, ui, pointer, budget) {
    Object.assign(this, { config, ui, pointer, budget });
    this.client = null;
    this.socket = null;
    this.botBubble = null;
    this.lastPage = "";
  }

  get live() { return Boolean(this.client); }

  async start() {
    this.ui.status.textContent = "connecting";
    const [{ PipecatClient }, { SmallWebRTCTransport }] = await Promise.all([import(PIPECAT), import(PIPECAT_WEBRTC)]);
    this.audio = this.audio || document.body.appendChild(h("audio", { autoplay: true, hidden: true, "data-duet-embed": "" }));
    // ?duet-mic=0 on the host page: a call without a microphone, typed turns only (for testing).
    const mic = new URLSearchParams(location.search).get("duet-mic") !== "0";
    this.client = new PipecatClient({
      transport: new SmallWebRTCTransport(), enableMic: mic, enableCam: false,
      callbacks: {
        onBotReady: () => { this.ui.status.textContent = mic ? "listening" : "live (typed)"; },
        onTrackStarted: (track, who) => { if (track.kind === "audio" && !who?.local) this.audio.srcObject = new MediaStream([track]); },
        onUserTranscript: ({ text, final }) => { if (final) { this.ui.add("you", text); this.botBubble = null; } },
        // The same sentence arrives more than once as it is spoken: keep one text per segment (as voice.html).
        onBotOutput: (d) => {
          if (d.spoken === false || d.will_be_spoken === false || d.aggregated_by === "word") return;
          if (!this.botBubble) { this.botBubble = this.ui.add("agent"); this.segments = new Map(); }
          this.segments.set(d.segment_id ?? this.segments.size, d.text);
          this.botBubble.textContent = [...this.segments.values()].join(" ").replace(/\s+/g, " ").trim();
        },
        onBotStoppedSpeaking: () => { this.botBubble = null; },
        onServerMessage: (data) => { if (data?.type === "pairing_code") this.join(data.code); },
        onDisconnected: () => this.stopped(),
        onError: (e) => this.ui.add("error", String(e?.data?.message || e?.message || e)),
      },
    });
    await this.client.connect({ webrtcRequestParams: { endpoint: `${BASE}/api/offer?flow=${encodeURIComponent(this.config.agent_id)}` } });
  }

  // The call offers its page with a one-time code: this panel is that page, so it joins at once.
  async join(code) {
    const r = await fetch(`${BASE}/api/join`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ code }) });
    if (!r.ok) return this.ui.add("error", "could not link the call to this page");
    const { token } = await r.json();
    this.socket = new WebSocket(`${BASE.replace(/^http/, "ws")}/companion/ws?token=${encodeURIComponent(token)}`);
    this.socket.onopen = () => this.sendPage(true);
    this.socket.onmessage = (m) => {
      const msg = JSON.parse(m.data);
      if (msg.type === "page_action") this.pointed = this.pointer.point(msg) || this.pointed;  // a replayed history is not pointed again
    };
  }

  send(text) {
    this.ui.add("you", text);
    this.botBubble = null;
    this.pointed = false;
    this.sendPage();
    this.client.sendText(text, { run_immediately: true, audio_response: true });
  }

  sendPage(force = false) {
    if (this.socket?.readyState !== WebSocket.OPEN) return;
    const page = JSON.stringify(capture(document, this.budget));
    if (!force && page === this.lastPage) return;
    this.lastPage = page;
    this.socket.send(JSON.stringify({ type: "page", page: JSON.parse(page) }));
  }

  event(name, values) {
    this.sendPage();
    this.pointed = false;
    if (this.socket?.readyState === WebSocket.OPEN) this.socket.send(JSON.stringify({ type: "event", name, values }));
  }

  // As in a chat: after the agent pointed the way, the new page is the next step, and it answers that.
  navigated() {
    if (this.pointed) this.event("navigated", {});
    else this.sendPage();
  }

  stop() { this.client?.disconnect(); }

  stopped() {
    this.socket?.close();
    this.client = this.socket = null;
    this.ui.status.textContent = "";
    this.ui.mic?.classList.remove("live");
    if (this.ui.mic) this.ui.mic.textContent = "Talk";
  }
}

// ---- wiring ------------------------------------------------------------------------------------------------

function onPageChange(callback) {
  let timer;
  const later = () => { clearTimeout(timer); timer = setTimeout(callback, PAGE_SETTLE_MS); };
  for (const method of ["pushState", "replaceState"]) {
    const original = history[method];
    history[method] = function (...args) { const out = original.apply(this, args); later(); return out; };
  }
  addEventListener("popstate", later);
  addEventListener("hashchange", later);
  return later;
}

// String values from the website go through the same redaction as the page, before they leave.
function safeValues(values) {
  return Object.fromEntries(Object.entries(values || {}).map(([k, v]) => [k, typeof v === "string" ? redact(v) : v]));
}

async function main() {
  if (!SITE_KEY) return console.warn("duet-embed: data-site-key is missing");
  const r = await fetch(`${BASE}/api/embed/config?key=${encodeURIComponent(SITE_KEY)}`);
  if (!r.ok) return console.warn(`duet-embed: site key refused (${r.status})`);
  const config = await r.json();
  let voice;
  const ui = new Panel(config.title, config.voice, {
    open: () => chat.open(),
    send: (text) => (voice?.live ? voice.send(text) : chat.send(text)),
    mic: async () => {
      if (voice.live) return voice.stop();
      ui.mic.classList.add("live");
      ui.mic.textContent = "End";
      try { await voice.start(); } catch (e) { ui.add("error", `voice failed: ${e.message || e}`); voice.stopped(); }
    },
  });
  const pointer = new Pointer(ui.ring);
  const chat = new Chat(config, ui, pointer, config.page_tokens);
  voice = new Voice(config, ui, pointer, config.page_tokens);

  onPageChange(() => {
    pointer.clear();
    if (voice.live) voice.navigated();
    else chat.navigated();
  });
  // In a call, the agent may answer at any moment: keep what it sees current as the page changes in place
  // (a dialog opens, an error shows). A chat reads the page afresh with every turn instead.
  let settle;
  new MutationObserver((records) => {
    if (!voice.live || records.every((rec) => rec.target.closest?.("[data-duet-embed]"))) return;
    clearTimeout(settle);
    settle = setTimeout(() => voice.sendPage(), PAGE_SETTLE_MS);
  }).observe(document.body, { subtree: true, childList: true, attributes: true, attributeFilter: ["open", "hidden", "aria-invalid", "aria-selected", "aria-current"] });

  const queued = window.duet?.queue || [];
  window.duet = {
    event(name, values) {
      const safe = safeValues(values);
      return voice.live ? voice.event(name, safe) : chat.event(name, safe);
    },
  };
  for (const [name, values] of queued) window.duet.event(name, values);

  await chat.restore();
  if (sessionStorage.getItem(`${STORE}:open`)) ui.show(true);
}

main();
