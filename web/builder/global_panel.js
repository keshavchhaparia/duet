// The right panel's "Global" tab: everything that applies to the whole agent, in collapsible sections.
import { api, kbApi, problem } from "./api.js";
import { h, icon } from "./dom.js";
import { changed } from "./edit.js";
import { area, check, checklist, choice, field, iconButton, optionList, section, text, toggle } from "./fields.js";
import { CHANNEL_LABELS, HELPER, channels, endings, getPath, isPrompt, setPath, setting, state, varIds } from "./state.js";

// The conversation rules, in the order the engine applies them, with the situation each covers.
const RULES = [
  ["before_system_step", "Before a step where the system runs something (a lookup, a booking)", 4],
  ["system_step_hint", "Reminder shown on such a step", 2],
  ["before_handoff", "Before a transfer, an ending or a set line", 3],
  ["read_back", "When a detail needs a read-back (a spoken yes is required)", 2],
  ["say_back", "When a detail needs a read-back (letting it pass counts as yes)", 3],
  ["in_step", "Otherwise", 2],
  ["manner", "Every reply", 4],
  ["grounding", "Every reply: what it may state as fact or promise", 5],
  ["after_system_step", "After a system step ran in the middle of a reply", 4],
  ["tool_failed", "After a function or code step failed", 4],
  ["tool_unknown", "After a request that changes something got no answer", 4],
  ["lost_turn", "Said as written when no model answered", 2],
  ["check_in", "Said as written on a call when the person says nothing for a while", 2],
  ["quiet_goodbye", "Said as written before a call nobody answers is ended", 2],
  ["handoff_held", "Said as written when a false transfer announcement was dropped and the step has no question to ask", 2],
  ["ask_first", "Asked as written before a function that asks first and has no question of its own ({request}: what is about to be sent)", 2],
  ["point_at_screen", "On a website: how to point at things on the person's screen", 4],
  ["app_events", "On a website: how to read what the website reports", 3],
  ["components_chat", "In a chat: how to ask around the buttons, pickers and forms shown", 4],
  ["components_screen", "On a call's screen: how to ask around what it shows", 4],
];
const NETS = [
  ["add_missing_read_back", "Add the read-back question when the model skipped it"],
  ["add_missing_question", "Add the step's question when a reply asked nothing"],
  ["hold_words_before_fixed_line", "Hold the model's words while a quick step runs before a set line (said only if it is slow)"],
  ["drop_false_handoff", "Drop a sentence that announces a transfer when the call is not being transferred, and ask the step's question"],
  ["drop_unchecked_detail", "Drop a sentence that repeats a detail the next step is about to check (the check may reject it)"],
];
const METHODS = ["POST", "GET", "PUT", "PATCH", "DELETE"];

const d = () => state.defaults.flow;
const oneAtATime = () => setting("component_inputs")?.one_at_a_time !== false;

// Settings both kinds of agent have; a prompt agent's form (prompt_form.js) shows these too.
export const channelField = (rerender) => field("Channels", checklist(state.defaults.channels, channels(), (next) => {
  state.flow.channels = next;
  if (!next.includes("voice")) state.flow.screen = false;
  changed(true);
  rerender();
}), "Where the agent runs. Each conversation uses one channel.");
export const modelFields = () => [
  text(state.flow, "llm.model", { label: "Model", fallback: d().llm.model, redraw: true }),
  choice(state.flow, "llm.reasoning_effort", state.defaults.reasoning_efforts.filter(Boolean),
    { label: "Reasoning effort (reasoning models only)", blank: "(the model's default)", fallback: "" }),
];
export const voiceStyleField = () => area(state.flow, "style", { label: "Voice style (how spoken replies sound)", rows: 4, fallback: d().style });
export const chatStyleField = () => area(state.flow, "chat_style", { label: "Chat style (how written replies sound)", rows: 4, fallback: d().chat_style });
export const voiceField = () => text(state.flow, "voice.voice_id", { label: "Voice id", fallback: d().voice.voice_id, mono: true,
  hint: "A voice picker with previews is coming soon." });

function agentSection(rerender) {
  const flow = state.flow, list = channels();
  const parts = [
    channelField(rerender),
    toggle(Boolean(setting("screen")), "Screen beside a call", list.includes("voice")
      ? "A voice call may open a page next to it and show components there" : "Needs the voice channel",
    () => { flow.screen = !setting("screen"); changed(true); rerender(); }, { disabled: !list.includes("voice") }),
    toggle(oneAtATime(), "Inputs one at a time", "A step's buttons, pickers and forms show one by one, each once the last is answered",
      () => { flow.component_inputs = { ...setting("component_inputs"), one_at_a_time: !oneAtATime() }; changed(true); rerender(); }),
    choice(flow, "start_speaker", [["agent", "The agent"], ["user", "The caller"]], { label: "Who speaks first", fallback: "agent" }),
    ...modelFields(),
    choice(flow, "start_node_id", flow.nodes.map((n) => [n.id, `${n.name || n.id} (${n.id})`]), { label: "Start node", redraw: true }),
    area(flow, "global_prompt", { label: "Global prompt", rows: 9, hint: "Who the agent is, and the rules for every step." }),
  ];
  if (list.includes("voice")) parts.push(voiceStyleField());
  if (list.includes("chat")) parts.push(chatStyleField());
  parts.push(
    text(flow, "timezone", { label: "Time zone for {{current_time}}", fallback: d().timezone, placeholder: "Europe/London" }),
    voiceField(),
  );
  return parts;
}

// ---- advanced: the engine's defaults ------------------------------------------------------------------
// How the engine words each kind of reply, what code adds to the model's words, and its timings. The defaults
// come from the engine (flow_config.DEFAULTS) and suit most agents, so they sit out of the way: an agent stores
// only what it changes, each change is marked, and Reset puts the default back.

const isDefault = (path, fallback) => {
  const v = getPath(state.flow, path);
  return v === undefined || v === null || JSON.stringify(v) === JSON.stringify(fallback);
};

function overridden() {
  const paths = [...RULES.map(([k]) => [`rules.${k}`, d().rules[k]]), ...NETS.map(([k]) => [`safety_nets.${k}`, d().safety_nets[k]]),
    ["implicit_confirm", d().implicit_confirm], ["read_back_tag", d().read_back_tag], ["filler_after_ms", d().filler_after_ms],
    ["silence.check_in_after_s", d().silence.check_in_after_s], ["messages_kept", d().messages_kept]];
  return paths.filter(([path, fallback]) => !isDefault(path, fallback)).length;
}

// A setting with a "Changed" mark and a Reset button when the agent differs from the default.
function withReset(path, fallback, control, rerender) {
  if (isDefault(path, fallback)) return control;
  return h("div", { class: "changed-setting" },
    h("div", { class: "changed-bar" }, h("span", { class: "changed-mark" }, "Changed from the default"),
      h("button", { type: "button", class: "ghost small", onclick: () => { setPath(state.flow, path, undefined); changed(true); rerender(); } },
        "Reset")),
    control);
}

function advancedSection(rerender) {
  const rule = ([k, label, rows]) => withReset(`rules.${k}`, d().rules[k],
    area(state.flow, `rules.${k}`, { label, rows, fallback: d().rules[k] }), rerender);
  const net = ([k, label]) => withReset(`safety_nets.${k}`, d().safety_nets[k],
    check(state.flow, `safety_nets.${k}`, label, { fallback: d().safety_nets[k] }), rerender);
  return [
    h("p", { class: "hint" }, "The engine's defaults for how the agent behaves. Most agents never change these. To tune them, "
      + `you can also ask ${HELPER}, for example "make it less chatty".`),
    h("h3", {}, "Conversation rules"),
    h("p", { class: "hint" }, "How the agent speaks in each situation, in the order the engine applies them."),
    ...RULES.map(rule),
    h("h3", {}, "Read-backs"),
    withReset("implicit_confirm", d().implicit_confirm, check(state.flow, "implicit_confirm", "A read-back the caller lets pass counts as a yes",
      { fallback: d().implicit_confirm, hint: "On: \"Thanks, Sarah Kim. What's your email?\" and the caller carries on, so the name is confirmed. Off: only a spoken yes confirms it." }), rerender),
    withReset("read_back_tag", d().read_back_tag, text(state.flow, "read_back_tag", { label: "Read-back tag", fallback: d().read_back_tag,
      hint: "Asked when a reply said a value back but did not ask about it." }), rerender),
    h("h3", {}, "Safety nets"),
    h("p", { class: "hint" }, "What code may add to, or hold back from, the model's words."),
    ...NETS.map(net),
    h("h3", {}, "Timing"),
    withReset("filler_after_ms", d().filler_after_ms, text(state.flow, "filler_after_ms",
      { label: "Say a function's \"while it runs\" line only after (ms)", as: "num", fallback: d().filler_after_ms }), rerender),
    withReset("silence.check_in_after_s", d().silence.check_in_after_s, text(state.flow, "silence.check_in_after_s",
      { label: "On a call, ask if they are still there after (seconds of silence)", as: "num", fallback: d().silence.check_in_after_s,
        hint: `Asked up to ${setting("silence")?.check_ins ?? d().silence.check_ins} times, each after a longer wait; then it says goodbye and hangs up. 0: never.` }), rerender),
    h("h3", {}, "Long conversations"),
    withReset("messages_kept", d().messages_kept, text(state.flow, "messages_kept", { label: "Latest messages the model reads each turn", as: "num",
      fallback: d().messages_kept, hint: "Older ones are left out. Collected details are always kept." }), rerender),
  ];
}

// ---- lists: variables, knowledge bases, functions, tests ----------------------------------------------

function toolTester(t) {
  const out = h("pre", { class: "tool-out", "aria-live": "polite" });
  const inputs = Object.keys(t.parameters || {}).map((p) => h("input", { placeholder: p, "aria-label": `Value for ${p}`, dataset: { p } }));
  const run = async (useMock) => {
    const args = Object.fromEntries(inputs.map((i) => [i.dataset.p, i.value]));
    out.textContent = "Calling...";
    const res = await api.testTool(t, args, useMock);
    out.textContent = res.ok ? JSON.stringify(res.body.result, null, 2) : problem(res);
  };
  return h("div", { class: "subgroup" }, h("span", { class: "label" }, "Try it"), inputs,
    h("div", { class: "row" }, h("button", { type: "button", class: "small", onclick: () => run(false) }, "Call the URL"),
      h("button", { type: "button", class: "small", onclick: () => run(true) }, "Use its mock")), out);
}

/** The question asked before ``tool`` is sent when it has none of its own, with its values as {{name}}. */
export function questionFor(tool) {
  const words = (name) => name.replace(/_/g, " ");
  const values = Object.keys(tool.parameters || {}).map((p) => `${words(p)} {{${p}}}`).join(", ");
  const request = words(tool.id || "send it");
  return (getPath(state.flow, "rules.ask_first") || d().rules.ask_first).replace("{request}", request[0].toUpperCase() + request.slice(1) + (values ? `: ${values}` : ""));
}

const unfolded = new Set();     // the "More settings" that are open, across redraws
const ids = new WeakMap();      // a tool or variable -> a name that stays when its id is edited or another is removed
export const keyOf = (item) => {
  if (!ids.has(item)) ids.set(item, `item-${++made}`);
  return ids.get(item);
};
let made = 0;

/** What most items never need, folded away. */
export const moreSettings = (item, ...controls) => section(`${keyOf(item)}-more`, "More settings", null, unfolded, controls);

// The parts of a tool that read the same for both kinds of agent (a prompt agent's list: prompt_tools.js).
export const TOOL_FIELDS = {
  description: (t) => area(t, "description", { label: "Description", rows: 2, hint: "The model reads it." }),
  url: (t) => text(t, "url", { label: "URL", placeholder: "https://" }),
  method: (t) => choice(t, "method", METHODS, { label: "Method", fallback: "POST" }),
  timeout: (t) => text(t, "timeout_ms", { label: "Timeout (ms)", as: "num", fallback: 5000 }),
  // The one switch: with it on, the question is worked out (duet/flows/asking.py) unless the author words it.
  asksFirst: (t, rerender) => [
    check(t, "ask_first", "Ask the customer first", { after: rerender,
      hint: "For anything that books, pays or cancels. Nothing is sent until they say yes to exactly what is about to be sent." }),
    t.ask_first ? area(t, "question", { label: "How to ask (optional)", rows: 2, placeholder: questionFor(t),
      hint: "Empty: it asks with everything it is about to send. {{name}} puts one of those values in your own words." }) : null,
  ],
  changes: (t) => (t.ask_first ? null : check(t, "changes", "It changes something, without asking (sends a message, writes a note)",
    { hint: "Then the same request is sent only once, even if the caller cuts in." })),
  mock: (t) => area(t, "mock", { label: "Mock reply for simulations (JSON, optional)", as: "jsonOrNull", rows: 3,
    hint: 'The reply itself, or {"cases": [{"when": {arg: text}, "reply": ...}], "default": ...}. Never used on a real call.' }),
  tester: toolTester,
};

const LISTS = {
  variables: {
    key: "variables", title: "Variables", make: () => ({ id: "", description: "", type: "text", question: "" }),
    hint: "Details the conversation collects. Any step can set or correct them; equations see settled values only.",
    fields: (v, rerender) => [
      area(v, "description", { label: "Description", rows: 2, hint: "The model reads it: say the form you want." }),
      choice(v, "type", state.defaults.variable_types, { label: "Type", fallback: "text", after: rerender }),
      v.type === "enum" ? optionList(v, "options", { label: "Options", hint: "Press Enter after each one. Buttons and forms offer exactly these." }) : null,
      text(v, "question", { label: "Question", hint: "Added by code when a reply forgets to ask." }),
      text(v, "start_value", { label: "Value at the start (optional)", hint: "Known before the conversation; never asked for." }),
      check(v, "confirm", "Read it back before using it", { after: rerender }),
      v.confirm ? text(v, "confirm_question", { label: "Read-back question ({value} is the value)", fallback: "Just to confirm, is it {value}?" }) : null,
      moreSettings(v, field("Given for (optional)", checklist(varIds().filter((id) => id && id !== v.id), v.depends_on || [],
        (next) => { v.depends_on = next; changed(false); rerender(); }, "No other variables yet."),
      "When one of these changes, this value is dropped and asked for again. A time picked for Friday is not a time for Monday. Not needed for a value a function looked up.")),
    ],
  },
  knowledge: {
    key: "knowledge_bases", title: "Knowledge base", make: () => ({ id: "", title: "", text: "" }),
    hint: "Or paste text the agent may answer from (put into the prompt with the Whole lookup).",
    promptHint: "Or paste text it may answer from, such as opening hours and prices.",
    // A base linked from the Knowledge page is searched in Quarry; pasted text is optional on it.
    fields: (k) => (k.quarry_kb_id ? [
      text(k, "title", { label: "Title" }),
      h("p", { class: "hint" }, "Searched in Quarry. ",
        h("a", { href: `#knowledge/${encodeURIComponent(k.quarry_kb_id)}` }, "Open its files")),
    ] : [
      text(k, "title", { label: "Title" }),
      area(k, "text", { label: "Text", rows: 5 }),
    ]),
  },
  tools: {
    key: "tools", title: "Functions", make: () => ({ id: "", description: "", url: "", method: "POST", parameters: {}, response_variables: {}, timeout_ms: 5000 }),
    hint: "Webhooks. A Function node runs one on entry; a Conversation node's model calls those under its Functions.",
    fields: (t, rerender) => [
      TOOL_FIELDS.description(t), TOOL_FIELDS.url(t),
      area(t, "parameters", { label: "Parameters (JSON: name to description)", as: "json", rows: 3 }),
      area(t, "response_variables", { label: "Response variables (JSON: variable to path in the reply)", as: "json", rows: 2,
        hint: 'For example "account.found" or "0.name" for a list.' }),
      TOOL_FIELDS.asksFirst(t, rerender),
      moreSettings(t, TOOL_FIELDS.method(t), TOOL_FIELDS.timeout(t), TOOL_FIELDS.changes(t), TOOL_FIELDS.mock(t), TOOL_FIELDS.tester(t)),
    ],
  },
  events: {
    key: "events", title: "App events", make: () => ({ id: "", description: "", sets: {} }),
    hint: "What your website reports when the person does something, with duet.event(\"id\") (see Website on the left). Each sets values, and the flow moves on from them like a tap on a button.",
    fields: (e) => [
      area(e, "description", { label: "What it means", rows: 2, hint: "The model reads it, for example \"they created their first project\"." }),
      area(e, "sets", { label: "Values it sets (JSON: variable to value)", as: "json", rows: 2,
        hint: 'For example {"project_created": "yes"}. The website may send more values with the event.' }),
    ],
  },
  tests: {
    key: "tests", title: "Tests", make: () => ({ id: "", caller: "", facts: {}, expect: { outcome: "", values: {} } }),
    hint: "Simulated callers. Run them from Tests on the left.",
    fields: (t) => [
      area(t, "caller", { label: "The simulated caller's script", rows: 3 }),
      area(t, "facts", { label: "What the caller knows (JSON: variable to value)", as: "json", rows: 3 }),
      choice(t, "expect.outcome", endings().map((n) => [n.id, `${n.name || n.id} (${n.id})`]),
        { label: "Should end at", blank: "(pick an end or transfer)" }),
      area(t, "expect.values", { label: "Values it should store (JSON)", as: "json", rows: 3 }),
    ],
  },
};

const box = (item, head, body) => h("div", { class: "box" }, head, body);

/** ``which``: one of LISTS by name, or a list of the same shape. A list may draw its items its own way: ``row(item, head, body)``. */
export function listEditor(which, rerender) {
  const spec = LISTS[which] || which, list = state.flow[spec.key];
  const boxes = list.map((item, i) => (spec.row || box)(item, h("div", { class: "box-head" },
    h("input", { class: "mono grow", value: item.id || "", placeholder: "id (lower_snake_case)", "aria-label": `${spec.title} id`,
      oninput: (ev) => { item.id = ev.target.value; changed(true); } }),
    iconButton("trash", `Remove ${item.id || "this one"}`, () => { list.splice(i, 1); changed(true); rerender(); }, "ghost icon-only danger")),
  spec.fields(item, rerender)));
  return [h("p", { class: "hint" }, (isPrompt() && spec.promptHint) || spec.hint), boxes,
    h("button", { type: "button", class: "small", onclick: () => { list.push(spec.make()); changed(true); rerender(); } }, icon("plus"), "Add")];
}

// ---- linking a knowledge base from the Knowledge page ----------------------------------------------------

let library = null;   // the Knowledge page's bases: null until loaded, {enabled, kbs} or {error}

const kbSlug = (name, taken) => {
  const base = String(name).toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "").replace(/^(?=[0-9])/, "kb_") || "knowledge";
  let id = base;
  for (let n = 2; taken.includes(id); n++) id = `${base}_${n}`;
  return id;
};

export function libraryPicker(rerender) {
  const flow = state.flow;
  if (library === null) {
    kbApi.list().then((res) => { library = res.ok ? res.body : { error: problem(res) }; rerender(); });
    return h("p", { class: "hint" }, "Loading knowledge bases...");
  }
  if (library.error) return h("p", { class: "hint" }, library.error);
  if (!library.enabled) return h("p", { class: "hint" }, "Knowledge bases need Quarry (DUET_QUARRY_URL). You can still paste text below.");
  const linked = new Set(flow.knowledge_bases.map((k) => k.quarry_kb_id).filter(Boolean));
  const free = library.kbs.filter((kb) => !linked.has(kb.id));
  const link = (kb) => {
    const id = kbSlug(kb.name, flow.knowledge_bases.map((k) => k.id));
    flow.knowledge_bases.push({ id, title: kb.name, text: "", quarry_kb_id: kb.id });
    if (!isPrompt()) flow.knowledge_base_ids.push(id);    // every step can answer from it; narrow it per node if needed
    library = null;
    changed(true);
    rerender();
  };
  const pick = h("select", { "aria-label": "Knowledge base to add" },
    h("option", { value: "" }, free.length ? "Choose a knowledge base" : "All knowledge bases are linked"),
    free.map((kb) => h("option", { value: kb.id }, kb.name)));
  return h("div", { class: "subgroup" },
    h("span", { class: "label" }, "Add from Knowledge"),
    h("div", { class: "row nowrap" }, pick,
      h("button", { type: "button", class: "small", disabled: !free.length,
        onclick: () => { const kb = free.find((k) => k.id === pick.value); if (kb) link(kb); } }, icon("plus"), "Add")),
    h("p", { class: "hint" }, "Files live on the ", h("a", { href: "#knowledge" }, "Knowledge page"), "; the agent searches them as it talks."));
}

export function renderGlobal(body, rerender) {
  const flow = state.flow, open = state.openSections;
  const kbIds = flow.knowledge_bases.map((k) => k.id);
  body.append(
    section("agent", "Agent", null, open, agentSection(rerender)),
    section("variables", "Variables", flow.variables.length, open, listEditor("variables", rerender)),
    section("knowledge", "Knowledge base", flow.knowledge_bases.length, open,
      field("Used by every step", checklist(kbIds, flow.knowledge_base_ids, (next) => { flow.knowledge_base_ids = next; changed(false); rerender(); })),
      choice(flow, "knowledge_lookup", [["whole", "Put its text in the prompt"], ["search", "Search it in Quarry each turn"]],
        { label: "A base with both pasted text and files", fallback: "whole",
          hint: "Bases from the Knowledge page are searched; pasted text goes into the prompt whole." }),
      libraryPicker(rerender),
      listEditor("knowledge", rerender)),
    section("tools", "Functions", flow.tools.length, open, listEditor("tools", rerender)),
    section("tests", "Tests", flow.tests.length, open, listEditor("tests", rerender)),
    section("events", "App events", flow.events.length, open, listEditor("events", rerender)),
    section("advanced", "Advanced: engine defaults", overridden() || null, open, advancedSection(rerender)),
  );
}

export const channelSummary = () => channels().map((c) => CHANNEL_LABELS[c]).join(" and ") + (setting("screen") ? ", with a screen" : "");
