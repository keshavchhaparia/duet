// The demo page: one simulated call, an AI caller phoning a flow agent, shown three
// ways at once: the call (who is speaking, the transcript), the caller's phone (the real
// companion page, joined with the call's code) and what happens underneath each
// reply (the knowledge lookup and where the time went). Design: design/demo-v2.html.
// H toggles recording mode: a fixed 1920x1080 frame scaled to the window, no controls.
//
// The server runs the whole call (duet/simulation/call.py) and streams it over /sim/ws:
//   binary  one byte for the speaker (0 agent, 1 caller), then 16-bit mono PCM
//   JSON    call, turn, retrieval, latency, pairing_code, page, ended
// Everything shown comes from those events; nothing on this page is scripted.

const $ = (id) => document.getElementById(id);
const AGENT = 0, CALLER = 1;

// Presentation settings: none of these change the call, only how it is shown.
const UI = {
  titleCardMs: 6500,      // the scenario card before the call starts: long enough to read its beats
  replyTargetMs: 1500,    // the dashed "budget" line on the timing bar and the reply strip
  axisMinMs: 2000,        // the timing bar's axis; it widens for a slower reply
  codeKeyMs: 380,         // the caller types the code into the real join page, one digit at a time
  codeAfterReadMs: 1500,  // the caller starts typing this long after the agent has read the code out
  codeFallbackMs: 25000,  // type anyway if the agent never reads the digits out
  jitterS: 0.12,          // audio playback buffer: audio arrives in real time, give it slack
  quietMs: 350,           // a speaker's wave goes flat after this long without speech
  speakingRms: 0.012,     // a chunk louder than this counts as speech
  quoteWords: 4,          // words in a row shared with a guide passage before they count as "from the guide"
  stripMax: 24,           // turns shown in "Every turn in this call"
};

// Each stage of one reply, in order: its label, its colour and where its time comes from.
const STAGES = [
  { key: "gate", label: "Gate", color: "--s-gate" },
  { key: "rewrite", label: "Rewrite", color: "--s-rewrite" },
  { key: "search", label: "Search", color: "--s-search" },
  { key: "llm", label: "Model", color: "--s-llm" },
  { key: "tts", label: "Voice", color: "--s-voice" },
  { key: "other", label: "Other", color: null, title: "Turn detection, transcription and the pipeline itself" },
];

// What the caption bar says for each kind of moment, in one place.
const CAPTIONS = {
  start: (s) => ["", esc(s.caption || "An AI caller rings the agent. Both sides are live.")],
  used: (ev) => [`Knowledge in ${ev.total_ms} ms`, "The guide is searched <b>before</b> the model starts, so the reply is grounded from its first word."],
  skipped: () => ["No lookup", "Nothing new to look up, so the model starts straight away."],
  over_budget: (ev) => [`Lookup ${ev.total_ms} ms, over budget`, "The search ran long, so the reply went ahead without it."],
  failed: () => ["Lookup failed", "The reply went ahead without the guide."],
  agentSearch: () => ["Agent searched", "The agent asked the guide itself, as a tool call."],
  pairing: () => ["Phone", "The call offers a page with a code. The caller's Duet page opens it and types the code in."],
  show: () => ["On the phone", "What the agent describes appears on the caller's screen as it speaks."],
  photo: () => ["Photo", "The caller sends a photo through its page, as a customer would (the picture is prepared). The agent looks at it itself."],
  tool: (name) => ["Tool", `The agent calls <b>${esc(name)}</b>.`],
};
const WARN_BEATS = new Set(["over_budget", "failed"]);

// Built-in tools get a plain-English title on their transcript card; any other tool is titled
// from its own name ("create_support_case" -> "Create support case").
const TOOL_TITLES = { end_call: "Ended the call", open_companion: "Opened the page on the phone", search_knowledge: "Searched the guide" };

const state = {
  ws: null, audio: null, agents: [], scenarios: [], agent: null, scenario: null,
  started: 0, timer: null, ended: null, play: {}, levels: { [AGENT]: 0, [CALLER]: 0 }, lastVoice: {},
  turn: null, replies: [], lookups: 0, tools: 0, hits: [], pendingShow: false, host: "",
  records: [],      // one per finished turn, so any turn can be shown again from the strip
  heldTool: null,   // end_call's card, held until the agent's goodbye is on screen
};

// ---------- setup ----------

async function load() {
  // Flow agents that take calls (the builder's list), and the scenarios a caller can play
  const [flows, scenarios] = await Promise.all([fetch("/api/flows/builder/agents").then((r) => r.json()),
                                                fetch("/api/sim/scenarios").then((r) => r.json())]);
  state.agents = flows.agents.filter((a) => a.channels.includes("voice"));
  state.scenarios = scenarios;
  const params = new URLSearchParams(location.search);
  $("agentPick").innerHTML = state.agents.map((a) => `<option value="${esc(a.id)}">${esc(a.name)}</option>`).join("");
  if (params.get("agent")) $("agentPick").value = params.get("agent");
  else {
    const withScenarios = state.agents.find((a) => scenarios.some((s) => s.agent === a.name));
    if (withScenarios) $("agentPick").value = withScenarios.id;
  }
  fillScenarios(params.get("scenario"));
  $("agentPick").onchange = () => fillScenarios();
  $("scenarioPick").onchange = () => showChoice();
  if (params.has("recording") || location.hash === "#recording") toggleRecording();
  resetHood();
  phoneIdle();
}

function fillScenarios(wanted) {
  const agent = state.agents.find((a) => a.id === $("agentPick").value);
  const own = state.scenarios.filter((s) => !s.agent || s.agent === agent?.name);
  // An agent with no scenarios of its own can still take any caller; say who each was written for.
  const list = own.length ? own : state.scenarios;
  const label = (s) => own.length || !s.agent ? s.title : `${s.title} (written for ${s.agent})`;
  $("scenarioPick").innerHTML = list.map((s) => `<option value="${esc(s.id)}">${esc(label(s))}</option>`).join("")
    || `<option value="">No scenarios</option>`;
  if (wanted) $("scenarioPick").value = wanted;
  $("start").disabled = !list.length;
  showChoice();
}

function showChoice() {
  state.agent = state.agents.find((a) => a.id === $("agentPick").value);
  state.scenario = state.scenarios.find((s) => s.id === $("scenarioPick").value);
  $("title").textContent = state.scenario?.title ?? "Simulated call";
  $("agentName").textContent = state.agent?.name ?? "Agent";
  $("agentAvatar").textContent = initial(state.agent?.name);
  const caller = state.scenario?.caller || "Caller";
  $("callerName").textContent = caller;
  $("callerAvatar").textContent = initial(caller);
  $("callerRole").textContent = state.scenario?.caller_role ? `Duet as the caller, ${state.scenario.caller_role}` : "Duet as the caller";
  $("phoneHead").textContent = state.scenario?.caller ? `${caller}'s phone` : "The caller's phone";
}

// Recording mode: the page is laid out at 1920x1080 and scaled to fit, so every take matches.
const fit = () => document.body.style.setProperty("--fit", Math.min(innerWidth / 1920, innerHeight / 1080));
function toggleRecording() { document.body.classList.toggle("recording"); fit(); }
addEventListener("resize", fit);
$("recToggle").onclick = toggleRecording;
document.addEventListener("keydown", (e) => {
  if (e.key.toLowerCase() === "h" && !e.metaKey && !e.ctrlKey && !e.target.closest("input, select, textarea")) toggleRecording();
});

// ---------- the call ----------

$("controls").onsubmit = async (e) => {
  e.preventDefault();
  if (!state.scenario || !state.agent) return;
  state.audio ??= new AudioContext();
  await state.audio.resume();  // a click: the browser now lets the page play audio
  reset();
  $("start").disabled = true;
  $("stop").disabled = false;
  await titleCard("Live call, not recorded", state.scenario.title, {
    text: state.scenario.caption ? `The caller's brief: ${state.scenario.caption}` : "",
    watch: state.scenario.watch, duo: true });
  connect();
};

$("stop").onclick = () => state.ws?.close();

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const q = new URLSearchParams({ agent: state.agent.id, scenario: state.scenario.id });
  const ws = new WebSocket(`${proto}://${location.host}/sim/ws?${q}`);
  ws.binaryType = "arraybuffer";
  state.ws = ws;
  ws.onmessage = (m) => (typeof m.data === "string" ? onEvent(JSON.parse(m.data)) : onAudio(m.data));
  ws.onclose = () => finish();
}

function reset() {
  Object.assign(state, { ended: null, turn: null, replies: [], lookups: 0, tools: 0, hits: [], pendingShow: false, play: {}, lastVoice: {},
                         records: [], heldTool: null });
  $("transcript").innerHTML = "";
  $("callId").textContent = "";
  $("clock").textContent = "0:00";
  phoneIdle();
  resetHood();
  caption(...CAPTIONS.start(state.scenario));
}

function onEvent(ev) {
  const handlers = { call: onCall, turn: onTurn, retrieval: onRetrieval, latency: onLatency,
                     partial: onPartial, pairing_code: onPairing, page: onPage, ended: (e) => { state.ended = e.reason; } };
  handlers[ev.type]?.(ev);
}

function onCall(ev) {
  if (state.pendingCode) clearTimeout(state.pendingCode.timer);
  state.pendingCode = null;
  state.partialLine = null;
  state.sampleRate = ev.sample_rate;
  state.host = ev.public_host || location.host;
  state.gateBar = ev.gate_threshold;
  state.started = performance.now();
  const day = new Date().toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
  $("callId").textContent = `call ${ev.call_id}, ${day}`;
  $("clockPill").classList.add("live");
  state.timer = setInterval(tick, 250);
}

function tick() {
  $("clock").textContent = elapsed();
  const pill = document.querySelector(".call-pill span");
  if (pill) pill.textContent = elapsed();
  for (const who of [AGENT, CALLER]) wave(who);
}

function onTurn(ev) {
  if (ev.role === "tool") return onTool(ev);
  if (ev.kind === "show") { state.pendingShow = true; caption(...CAPTIONS.show()); return; }
  if (ev.role === "agent") { codeReadOut(ev.text); return agentLine(ev); }
  if (ev.kind === "photo") return photoLine();
  callerLine(ev);
}

// What the caller is saying right now, before the end of their turn: a growing line that the
// finished turn then replaces. It continues the caller's line when they are still on it.
function onPartial(ev) {
  const last = $("transcript").lastElementChild;
  const turn = state.turn;
  if (turn?.line && last === turn.line) {
    turn.line.querySelector("p").textContent = `${turn.heard} ${ev.text}`;
  } else if (state.partialLine && last === state.partialLine) {
    state.partialLine.querySelector("p").textContent = ev.text;
  } else {
    dropPartial();
    addLine("c", callerName(), esc(ev.text), []);
    state.partialLine = $("transcript").lastElementChild;
    state.partialLine.classList.add("live");
  }
}

function dropPartial() {
  state.partialLine?.remove();
  state.partialLine = null;
}

function callerLine(ev) {
  dropPartial();
  const turn = openTurn();
  turn.heard = turn.heard ? `${turn.heard} ${ev.text}` : ev.text;
  $("turnText").textContent = `${callerName()}: "${turn.heard}"`;
  const last = $("transcript").lastElementChild;
  if (turn.line && last === turn.line) turn.line.querySelector("p").textContent = turn.heard;
  else { addLine("c", callerName(), esc(ev.text), [], ev.data?.interrupted); turn.line = $("transcript").lastElementChild; }
}

function photoLine() {
  const li = document.createElement("li");
  li.className = "say sys photo";
  li.innerHTML = `<span class="k">photo</span><span>${esc(callerName())} sent a photo from the page</span>`;
  append(li);
  caption(...CAPTIONS.photo());
}

function agentLine(ev) {
  const { html, quoted } = markQuotes(ev.text, state.hits.map((h) => h.text));
  const tags = [];
  if (quoted.size) tags.push(["kb", "from the guide"]);
  if (state.pendingShow) tags.push(["tool", "on the phone"]);
  // the hits this reply drew on, said so under the hood
  const used = state.records.at(-1)?.used;
  for (const i of quoted) {
    const note = state.pendingShow ? "in the reply and on the phone" : "in the reply";
    used?.set(i, note);
    markUsed(i, note);
  }
  addLine("a", "Agent", html, tags, ev.data?.interrupted);
  state.pendingShow = false;
  releaseHeldTool();
}

function markUsed(i, text) {
  const note = document.querySelector(`#hits li[data-i="${i}"] .note`);
  if (!note) return;
  note.textContent = text;
  note.closest("li").classList.add("used");
  document.querySelector("#hits li.none")?.remove();
}

function addLine(side, who, html, tags, interrupted) {
  const ol = $("transcript");
  ol.querySelectorAll(".say").forEach((li) => li.classList.remove("now"));
  const li = document.createElement("li");
  li.className = `say ${side} now${interrupted ? " cut" : ""}`;
  li.innerHTML = `<span class="who"><b>${esc(who)}</b>${tags.map(([k, t]) => `<span class="tag ${k}">${t}</span>`).join("")}</span><p>${html}</p>`;
  append(li);
}

function append(li) {
  const ol = $("transcript");
  ol.append(li);
  const lines = [...ol.querySelectorAll(".say:not(.sys)")];
  lines.forEach((el, i) => el.classList.toggle("old", i < lines.length - 2));
  // the list is bottom-aligned and fades at the top; drop what has long scrolled out of view
  while (ol.children.length > 14) ol.firstElementChild.remove();
}

function onTool(ev) {
  state.tools++;
  const { arguments: args, result } = ev.data ?? {};
  const name = ev.kind;
  const li = toolCard(name, args, result);
  // end_call fires before the goodbye it ends on is shown, so its card waits for that line
  if (name === "end_call") { releaseHeldTool(); state.heldTool = li; } else append(li);
  if (name === "search_knowledge") {
    const turn = openTurn();
    const hits = (result?.results ?? []).map((r) => ({ heading: r.section, source: r.source, text: r.text }));
    showKnowledge({ gate: "agent's own search", hits });
    showSearched({ rewrite: args?.query ?? "", by: "The agent searched for" });
    turn.agentSearch = true;
    caption(...CAPTIONS.agentSearch());
  } else if (!["end_call", "open_companion"].includes(name)) {
    caption(...CAPTIONS.tool(name));
  }
}

// A transcript card for one tool call: a plain title, its arguments as short labelled values,
// and the result's status if it has one.
function toolCard(name, args, result) {
  const li = document.createElement("li");
  li.className = "say tool-card";
  const title = TOOL_TITLES[name] ?? name.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
  const values = Object.entries(args && typeof args === "object" ? args : {}).filter(([k]) => !/(^|_)id$/.test(k))
    .map(([k, v]) => `<span><small>${esc(k.replace(/_/g, " "))}</small> ${esc(shorten(argText(v), 48))}</span>`).join("");
  li.innerHTML = `<div class="tc-head"><span class="k">tool</span><b>${esc(title)}</b>${result?.status ? `<span class="status">${esc(result.status)}</span>` : ""}</div>`
    + (values ? `<div class="tc-args">${values}</div>` : "");
  return li;
}

const argText = (v) => (typeof v === "boolean" ? (v ? "yes" : "no") : typeof v === "string" ? v : JSON.stringify(v));

// What the rewriter searched for, on its own. On a call the caller's words also go into the
// search (rewrite+turn); that is said in a short note rather than repeated, since it reads as noise.
// What one lookup searched: the caller's words, what the rewriter made of them, and whether both
// went into the search together. Showing only the rewrite made a hit look like the rewrite's alone.
function showSearched({ heard = "", rewrite = "", full = "", by = "Rewritten for search" } = {}) {
  $("searchedBox").hidden = !rewrite;
  $("heardRow").hidden = !heard;
  $("heardWords").textContent = heard ? `"${heard}"` : "";
  $("searchedLabel").textContent = heard && rewrite === heard ? "Searched as said" : by;
  $("searched").textContent = rewrite === heard ? "" : rewrite;
  $("searchedRow").hidden = !rewrite || rewrite === heard;
  $("searchedNote").textContent = heard && rewrite !== heard && full.includes(heard) && full !== rewrite
    ? "Both are searched together." : "";
}

function releaseHeldTool() {
  if (!state.heldTool) return;
  append(state.heldTool);
  state.heldTool = null;
}

function onRetrieval(ev) {
  const turn = openTurn();
  if (ev.outcome === "used") state.lookups++;
  // The caller can go on talking in the same turn, which runs the gate again. A later skip keeps
  // the earlier lookup in the agent's context, so the turn still shows what was looked up.
  const keepEarlier = ev.outcome === "skipped" && turn.retrieval?.outcome === "used";
  if (keepEarlier) return;
  turn.retrieval = ev;
  showRetrieval(ev);
  const [beat, text] = CAPTIONS[ev.outcome]?.(ev) ?? ["", ""];
  if (text) caption(beat, text, WARN_BEATS.has(ev.outcome));
}

// The knowledge block for one turn's lookup. A skipped turn is one line: the gate's verdict
// and that the last lookup stays in context.
function showRetrieval(ev, used = new Map()) {
  // The gate's own score against its bar, so a 0.12 reads differently from a 0.99.
  const score = ev.gate == null ? "" : `: ${ev.gate.toFixed(2)}${state.gateBar == null ? "" : ` (bar ${state.gateBar})`}`;
  $("gate").className = "gate";
  showSearched({ heard: ev.heard || "", rewrite: ev.rewrite || ev.queries?.at(-1) || "", full: ev.queries?.at(-1) || "" });
  if (ev.outcome === "skipped") {
    $("gate").classList.add("no");
    $("gate").textContent = `no lookup needed${score}`;
    $("hits").innerHTML = '<li class="hit none">No search this turn. The last lookup stays in context.</li>';
  } else if (ev.outcome === "used") {
    showKnowledge({ gate: `needs the guide${score}`, hits: ev.hits });
    used.forEach((text, i) => markUsed(i, text));
  } else {
    $("gate").classList.add("warn");
    $("gate").textContent = ev.outcome === "over_budget" ? `over budget, ${ev.total_ms} ms` : "lookup failed";
    $("hits").innerHTML = '<li class="hit none">The reply went ahead without it.</li>';
  }
}

// The search query itself is not shown: it is the rewrite plus the caller's own words, which
// reads as noise on screen. Heard, then what came back, tells the story.
function showKnowledge({ gate, hits }) {
  state.hits = hits;
  $("gate").textContent = gate;
  const top = hits.slice(0, 3);
  $("hits").innerHTML = top.map((h, i) => `<li class="hit" data-i="${i}" style="animation-delay:${i * 90}ms">
      <span class="n">${i + 1}</span><div><b>${esc(decode(h.heading || "Untitled section"))}</b>
      <small>${esc(h.source)}</small></div>
      <span class="note"></span><p class="quote">"${esc(shorten(passage(h), 130))}"</p></li>`).join("")
    || '<li class="hit none">Nothing came back.</li>';
}

function onLatency(ev) {
  const turn = state.turn ?? {};
  state.turn = null;  // the reply has started: the next caller words begin a new turn
  const r = turn.retrieval;
  const t = r?.timings_ms ?? {};
  const known = { gate: t.gate, rewrite: t.rewrite, search: t.search, llm: ev.llm_ttfb_ms, tts: ev.tts_ttfb_ms };
  // The lookup's stages can overlap (the raw search runs beside the rewrite): on the bar they
  // share the lookup's wall-clock time in proportion; the tiles keep each stage's own time.
  const lookupStages = ["gate", "rewrite", "search"].filter((k) => known[k] != null);
  const lookupSum = lookupStages.reduce((s, k) => s + known[k], 0);
  const lookupWall = r ? Math.min(r.total_ms, ev.total_ms) : 0;
  const widths = {};
  for (const k of lookupStages) widths[k] = lookupSum ? lookupWall * known[k] / lookupSum : 0;
  widths.llm = known.llm ?? 0;
  widths.tts = known.tts ?? 0;
  const counted = lookupWall + widths.llm + widths.tts;
  widths.other = Math.max(0, ev.total_ms - counted);
  known.other = Math.round(widths.other);
  const record = { ...turn, at: turn.at ?? elapsed(), total: ev.total_ms, known, widths, used: new Map() };
  state.records.push(record);
  $("turnLabel").textContent = `This turn, ${record.at}`;
  if (!record.heard) $("turnText").textContent = "The agent's greeting";
  drawTimings(record, true);
  addReply(ev.total_ms);
}

// The timing bar and stage tiles for one turn. Live, the bar replays the measured timings left
// to right at their real speed; shown again from the strip, it is drawn at once. Stages that did
// not run (no rewrite or search on a skipped turn) get no tile.
function drawTimings({ total, known, widths }, animate) {
  const axis = Math.max(UI.axisMinMs, Math.ceil(total / 500) * 500);
  drawAxis(axis);
  $("track").innerHTML = "";
  $("stages").innerHTML = STAGES.filter((s) => known[s.key] != null).map((s) => `<div class="stage" ${s.title ? `title="${s.title}"` : ""}>
      <div class="label"><i style="background:${s.color ? `var(${s.color})` : "#3a414c"}"></i>${s.label}</div>
      <b>${Math.round(known[s.key])} ms</b></div>`).join("");
  let delay = 0;
  for (const s of STAGES) {
    const ms = widths[s.key];
    if (!ms) continue;
    const seg = document.createElement("div");
    seg.className = `seg${s.color ? "" : " other"}`;
    if (s.color) seg.style.background = `var(${s.color})`;
    if (animate) { seg.style.transitionDuration = `${ms}ms`; seg.style.transitionDelay = `${delay}ms`; }
    else seg.style.transition = "none";
    if (s.key === "llm" && ms / axis > 0.15) seg.textContent = `model ${Math.round(ms)} ms`;
    $("track").append(seg);
    seg.getBoundingClientRect();
    seg.style.width = `${(ms / axis) * 100}%`;
    delay += ms;
  }
  if (animate) countUp($("big"), total);
  else $("big").innerHTML = `${(total / 1000).toFixed(2)}<small>s</small>`;
}

function drawAxis(axis) {
  $("budget").style.left = `${(UI.replyTargetMs / axis) * 100}%`;
  const ticks = [];
  for (let ms = 0; ms <= axis; ms += 500) {
    const s = ms / 1000;
    ticks.push(ms === UI.replyTargetMs ? `<span class="b">${s} s budget</span>` : `<span>${ms ? `${s} s` : "0"}</span>`);
  }
  $("ticks").innerHTML = ticks.join("");
}

function countUp(el, ms) {
  const start = performance.now();
  const step = (now) => {
    const t = Math.min(1, (now - start) / ms);
    el.innerHTML = `${((ms * t) / 1000).toFixed(2)}<small>s</small>`;
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

// "Every turn in this call": one column per turn, its reply time as a bar and, under it, whether
// the turn looked anything up. Hovering or focusing a column shows that turn again above and
// marks its line in the transcript.
function addReply(ms) {
  state.replies.push(ms);
  drawStrip();
  $("p50").textContent = seconds(percentile(state.replies, 0.5));
  $("p95").textContent = seconds(percentile(state.replies, 0.95));
}

function drawStrip() {
  const first = Math.max(0, state.records.length - UI.stripMax);
  const shown = state.records.slice(first);
  const axis = Math.max(UI.axisMinMs, ...shown.map((r) => r.total));
  $("strip").innerHTML = shown.map((r, k) => {
    const i = first + k;
    const look = lookupKind(r);
    const tip = `${r.heard ? `"${shorten(r.heard, 60)}"` : "The agent's greeting"}: ${(r.total / 1000).toFixed(2)} s, ${LOOKUP_WORDS[look]}`;
    return `<button type="button" class="col${r.total > UI.replyTargetMs ? " over" : ""}${k === shown.length - 1 ? " now" : ""}" data-i="${i}"
      title="${esc(tip)}" aria-label="${esc(`Turn ${i + 1}, ${tip}`)}"><span class="bars"><i class="bar" style="height:${Math.max(4, (r.total / axis) * 100)}%"></i></span><i class="dot ${look}"></i></button>`;
  }).join("") + `<div class="line" style="--p:${UI.replyTargetMs / axis}"></div>`;
}

const LOOKUP_WORDS = { used: "looked up", skipped: "no lookup", agent: "the agent searched", warn: "lookup too slow or failed", none: "no caller turn" };
function lookupKind(r) {
  if (r.agentSearch) return "agent";
  if (!r.retrieval) return "none";
  if (r.retrieval.outcome === "used" || r.retrieval.outcome === "skipped") return r.retrieval.outcome;
  return "warn";
}

function inspect(i) {
  const r = state.records[i];
  if (!r) return;
  document.querySelectorAll("#strip .col").forEach((c) => c.classList.toggle("picked", +c.dataset.i === i));
  document.querySelectorAll("#transcript .picked").forEach((li) => li.classList.remove("picked"));
  if (r.line?.isConnected) r.line.classList.add("picked");
  $("turnLabel").textContent = `Turn ${i + 1}, ${r.at}`;
  $("turnText").textContent = r.heard ? `${callerName()}: "${r.heard}"` : "The agent's greeting";
  drawTimings(r, false);
  if (r.retrieval) showRetrieval(r.retrieval, r.used);
  else { showSearched(); $("gate").textContent = ""; $("gate").className = "gate"; $("hits").innerHTML = '<li class="hit none">No caller turn before this reply.</li>'; }
}

// Back to the live view: the open turn if the caller is talking, otherwise the last reply.
function uninspect() {
  const turn = state.turn;
  if (!turn) {
    const last = state.records.length - 1;
    if (last >= 0) inspect(last);
    if (last >= 0) $("turnLabel").textContent = `This turn, ${state.records[last].at}`;
    uninspectMarks();
    return;
  }
  uninspectMarks();
  $("turnLabel").textContent = `This turn, ${turn.at}`;
  $("turnText").textContent = turn.heard ? `${callerName()}: "${turn.heard}"` : "";
  $("track").innerHTML = "";
  $("big").innerHTML = "…";
  waitingStages();
  if (turn.retrieval) showRetrieval(turn.retrieval);
}

function uninspectMarks() {
  document.querySelectorAll("#strip .picked, #transcript .picked").forEach((el) => el.classList.remove("picked"));
}

$("strip").addEventListener("mouseover", (e) => { const c = e.target.closest(".col"); if (c) inspect(+c.dataset.i); });
$("strip").addEventListener("focusin", (e) => { const c = e.target.closest(".col"); if (c) inspect(+c.dataset.i); });
$("strip").addEventListener("mouseleave", uninspect);
$("strip").addEventListener("focusout", (e) => { if (!$("strip").contains(e.relatedTarget)) uninspect(); });

function openTurn() {
  if (!state.turn) {
    state.turn = { heard: "", at: elapsed() };
    uninspectMarks();
    $("turnLabel").textContent = `This turn, ${state.turn.at}`;
    $("turnText").textContent = "";
    $("track").innerHTML = "";
    $("big").innerHTML = "…";
    waitingStages();
  }
  return state.turn;
}

function waitingStages() {
  $("stages").innerHTML = STAGES.map((s) => `<div class="stage"><div class="label"><i style="background:${s.color ? `var(${s.color})` : "#3a414c"}"></i>${s.label}</div><b class="wait">–</b></div>`).join("");
}

function resetHood() {
  state.turn = null;
  $("turnLabel").textContent = "Waiting for the first turn";
  $("turnText").textContent = "";
  $("big").textContent = "–";
  $("track").innerHTML = "";
  drawAxis(UI.axisMinMs);
  waitingStages();
  $("gate").textContent = "";
  showSearched();
  $("hits").innerHTML = "";
  $("strip").innerHTML = "";
  $("p50").textContent = $("p95").textContent = "–";
}

// ---------- the phone ----------

function phoneIdle() {
  const now = new Date();
  $("lockTime").textContent = now.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
  $("lockDate").textContent = now.toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "long" });
  $("sbarLeft").textContent = $("lockTime").textContent;
  $("lock").hidden = false;
  $("urlbar").hidden = true;
  $("phoneFrame").hidden = true;
  $("phoneFrame").removeAttribute("src");
  $("joined").textContent = "Nothing on screen yet.";
}

function onPairing(ev) {
  caption(...CAPTIONS.pairing());
  $("sbarLeft").innerHTML = `<span class="call-pill"><svg width="12" height="11" viewBox="0 0 17 11" fill="currentColor" aria-hidden="true"><rect x="0" y="7" width="3" height="4" rx="1"/><rect x="4.5" y="5" width="3" height="6" rx="1"/><rect x="9" y="2.5" width="3" height="8.5" rx="1"/><rect x="13.5" y="0" width="3" height="11" rx="1"/></svg><span>${elapsed()}</span></span>`;
  // A flow agent offers its page as a link on screen, not read out: the caller opens it a moment
  // later. An agent that reads the code out is followed as a person would: the page opens once the
  // address is said (its next line), and the code is typed once it has been read out.
  const wait = ev.link ? UI.codeAfterReadMs : UI.codeFallbackMs;
  state.pendingCode = { frame: $("phoneFrame"), code: ev.code, opened: false,
                        timer: setTimeout(() => { openJoinPage(); startTyping(); }, wait) };
  $("joined").textContent = ev.link ? "Opening the link on the phone…" : "Waiting for the agent to say where to go…";
}

function openJoinPage() {
  const p = state.pendingCode;
  if (!p || p.opened) return;
  p.opened = true;
  $("host").textContent = state.host;
  $("urlbar").hidden = false;
  $("lock").hidden = true;
  p.frame.hidden = false;
  p.frame.src = "/join";
  $("joined").textContent = "Waiting for the agent to read out the code…";
}

// The agent may say the code in digits ("1 4 5") or words ("one four five", "oh"), so both count.
const DIGIT_WORDS = { zero: 0, oh: 0, o: 0, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9 };
function spokenDigits(text) {
  return (text || "").toLowerCase().split(/[^a-z0-9]+/)
    .map((w) => (w in DIGIT_WORDS ? String(DIGIT_WORDS[w]) : w.replace(/\D/g, ""))).join("");
}

function codeReadOut(text) {
  const p = state.pendingCode;
  if (!p) return;
  openJoinPage();
  if (spokenDigits(text).includes(p.code)) setTimeout(startTyping, UI.codeAfterReadMs);
}

function startTyping() {
  const p = state.pendingCode;
  if (!p) return;
  state.pendingCode = null;
  clearTimeout(p.timer);
  $("joined").textContent = "Typing the code…";
  typeCode(p.frame, p.code);
}

async function typeCode(frame, code) {
  const doc = frame.contentDocument;
  const input = doc?.getElementById("codeInput");
  if (!input) { frame.src = `/join#code=${encodeURIComponent(code)}`; return; }
  for (const digit of code) {
    await sleep(UI.codeKeyMs);
    input.value += digit;
    input.dispatchEvent(new Event("input", { bubbles: true }));
  }
  await sleep(UI.codeKeyMs);
  doc.getElementById("joinForm").requestSubmit();
  $("joined").innerHTML = `Opened with the code the agent read out, <b class="num">${esc(code)}</b>`;
}

function onPage(ev) {
  if (!ev.connected) $("joined").textContent = "The page closed.";
}

// ---------- the end ----------

async function finish() {
  $("start").disabled = false;
  $("stop").disabled = true;
  if (!state.started) { caption("", "The call could not start. Is the server running?", true); return; }
  clearInterval(state.timer);
  releaseHeldTool();
  $("clockPill").classList.remove("live");
  for (const who of [AGENT, CALLER]) { state.levels[who] = 0; wave(who); }
  const duration = elapsed();
  const n = state.replies.length;
  const p50 = seconds(percentile(state.replies, 0.5));
  const within = state.replies.filter((v) => v <= UI.replyTargetMs).length;
  caption("Call ended", `${n} replies, p50 <b>${p50}</b>, ${within} of ${n} within ${UI.replyTargetMs / 1000} s. ${state.lookups} lookups before the model, ${state.tools} tool calls.`);
  state.ws = null; state.started = 0;
  await sleep(1500);
  const how = state.ended ? state.ended[0].toUpperCase() + state.ended.slice(1) : "Hung up";
  titleCard("Call complete", state.scenario.title, { stay: true, text: `${how}.`, facts: [
    ["Duration", duration], ["Median reply", p50], ["Lookups before the model", state.lookups], ["Tool calls", state.tools]] });
}

// ---------- audio ----------

function onAudio(buf) {
  const who = new Uint8Array(buf)[0];
  const pcm = new Int16Array(buf.slice(1));
  const ctx = state.audio;
  const samples = new Float32Array(pcm.length);
  let sum = 0;
  for (let i = 0; i < pcm.length; i++) { samples[i] = pcm[i] / 32768; sum += samples[i] * samples[i]; }
  const player = state.play[who] ??= { next: 0 };
  const buffer = ctx.createBuffer(1, samples.length, state.sampleRate);
  buffer.copyToChannel(samples, 0);
  const src = ctx.createBufferSource();
  src.buffer = buffer;
  src.connect(ctx.destination);
  const at = Math.max(ctx.currentTime + UI.jitterS, player.next);
  src.start(at);
  player.next = at + buffer.duration;
  const rms = Math.sqrt(sum / samples.length);
  // move the wave when this audio actually plays, not when it arrives
  setTimeout(() => {
    state.levels[who] = rms;
    if (rms > UI.speakingRms) state.lastVoice[who] = performance.now();
  }, Math.max(0, (at - ctx.currentTime) * 1000));
}

function wave(who) {
  const el = $(who === AGENT ? "waveAgent" : "waveCaller");
  const speaking = performance.now() - (state.lastVoice[who] ?? 0) < UI.quietMs;
  el.classList.toggle("idle", !speaking);
  if (!speaking) return;
  const level = Math.min(1, state.levels[who] * 8);
  el.querySelectorAll("i").forEach((bar) => { bar.style.height = `${6 + Math.random() * 22 * (0.4 + level)}px`; });
}

// ---------- shared pieces ----------

function caption(beat, html, warn = false) {
  const c = $("caption");
  c.classList.add("swap");
  setTimeout(() => {
    $("beat").textContent = beat;
    $("beat").classList.toggle("warn", warn);
    $("captionText").innerHTML = html;
    c.classList.remove("swap");
  }, 300);
}

// The card before and after a call. Before: what the caller was told, the two Duets on the line
// (the caller is Duet too: an AI caller needs a phone page to open links and send photos) and
// the beats to watch for. After: the call's numbers.
function titleCard(eyebrow, title, { text = "", facts = [], watch = [], duo = false, stay = false } = {}) {
  $("cardEyebrow").textContent = eyebrow;
  $("cardTitle").textContent = title;
  $("cardText").textContent = text;
  $("cardText").hidden = !text;
  $("cardDuo").hidden = !duo;
  $("duoAgent").textContent = state.agent?.name ?? "Agent";
  $("duoCaller").textContent = state.scenario?.caller_role ? `${callerName()}, ${state.scenario.caller_role}` : callerName();
  $("cardWatch").innerHTML = (watch ?? []).map((w) => `<li>${esc(w)}</li>`).join("");
  $("cardWatch").hidden = !watch?.length;
  $("cardFacts").innerHTML = facts.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(String(v))}</dd></div>`).join("");
  const card = $("titleCard");
  card.hidden = false;
  card.classList.remove("out");
  card.onclick = () => { card.hidden = true; };
  if (stay) return Promise.resolve();
  return new Promise((resolve) => setTimeout(() => {
    card.classList.add("out");
    setTimeout(() => { card.hidden = true; resolve(); }, 400);
  }, UI.titleCardMs));
}

// Mark the runs of words a reply shares with a guide passage (at least UI.quoteWords in a row),
// and say which passages it drew on. Computed from the text, so "from the guide" is never a guess.
function markQuotes(reply, passages) {
  const norm = (w) => w.toLowerCase().replace(/[^a-z0-9]/g, "");
  const n = UI.quoteWords;
  const grams = passages.map((p) => {
    const w = decode(p).split(/\s+/).map(norm).filter(Boolean);
    const set = new Set();
    for (let i = 0; i + n <= w.length; i++) set.add(w.slice(i, i + n).join(" "));
    return set;
  });
  const tokens = reply.split(/(\s+)/);
  const words = tokens.map((t, i) => ({ i, w: norm(t) })).filter((t) => t.w);
  const marked = new Set();
  const quoted = new Set();
  for (let j = 0; j + n <= words.length; j++) {
    const gram = words.slice(j, j + n).map((t) => t.w).join(" ");
    grams.forEach((set, p) => {
      if (!set.has(gram)) return;
      quoted.add(p);
      for (let k = j; k < j + n; k++) marked.add(words[k].i);
    });
  }
  let html = "", open = false;
  tokens.forEach((t, i) => {
    const isWord = !!norm(t);
    if (isWord && marked.has(i) && !open) { html += '<mark class="kb">'; open = true; }
    if (isWord && !marked.has(i) && open) { html += "</mark>"; open = false; }
    html += esc(t);
  });
  if (open) html += "</mark>";
  return { html: html.replace(/(\s+)<\/mark>/g, "</mark>$1"), quoted };
}

// A passage repeats its heading (and sometimes a markdown "## heading" line): the body only.
function passage(hit) {
  return decode(hit.text).replace(decode(hit.heading ?? ""), "").replace(/\[Figure[^\]]*\]/g, "").split("\n")
    .filter((l) => !/^\s*(#|\[Figure)/.test(l)).join(" ").replace(/\s+/g, " ").trim();
}

function percentile(values, p) {
  if (!values.length) return null;
  const s = [...values].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.ceil(p * s.length) - 1)];
}

function elapsed() {
  if (!state.started) return "0:00";
  const s = Math.floor((performance.now() - state.started) / 1000);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

const callerName = () => state.scenario?.caller || "Caller";
const initial = (name) => (name || "?").trim()[0].toUpperCase();
const seconds = (ms) => (ms == null ? "–" : `${(ms / 1000).toFixed(2)} s`);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const shorten = (s, n) => (s.length > n ? s.slice(0, n - 1).trimEnd() + "…" : s);
function esc(s) { return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]); }
function decode(s) { const t = document.createElement("textarea"); t.innerHTML = s ?? ""; return t.value; }

load();
