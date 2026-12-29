// The builder's one state object, a tiny event bus, and read-only helpers over the open flow.
// Modules change the state through edit.js and redraw when told to:
//   "canvas"   node cards and edges        "panel"   the right-hand panel
//   "status"   save state and problems     "agents"  the agent picker

export const state = {
  defaults: null,    // GET /defaults: every default and the editor's choices
  agents: [],        // [{id, name, channels}]
  agentId: null,
  flow: null,        // the open agent's document, edited in place
  dirty: false,
  errors: [],        // validate()'s sentences for the current draft
  saveNote: "",      // what the header says about saving
  selected: null,    // {kind: "node", id} | {kind: "edge", node, key}
  view: { x: 60, y: 40, k: 1 },
  homePilot: false,  // Pilot's drawer is open beside the Agents or Knowledge page
  workspace: false,  // the Pilot workspace (#pilot/<agent id>): Pilot's chat beside a preview, not the editor
  mode: "settings",  // the rail: settings | assistant | talk | sim (the Tests area) | versions | website | calls
  settingsTab: "global",
  openSections: new Set(["agent"]),
  hot: new Set(),        // nodes a test conversation went through
  hotEdges: new Set(),   // "from>to"
  counts: null,          // how saved conversations moved ({conversations, steps: {id: {reached, left}}}), while Calls shows it
  now: null,             // the step a call is on, while it goes on
};

const listeners = {};
export function on(event, fn) { (listeners[event] ||= []).push(fn); }
export function emit(event, ...args) { for (const fn of listeners[event] || []) fn(...args); }

// What the engine runs in each node type (labels and one line on what it does).
// The build assistant's name, wherever the builder shows it (the server's is DUET_ASSISTANT_NAME's default).
export const HELPER = "Pilot";

export const NODE_INFO = {
  conversation: { label: "Conversation", icon: "message", about: "Speaks from a prompt or a fixed line, collects details, can call its functions." },
  function: { label: "Function", icon: "webhook", about: "Runs one webhook on entry, no model call, then follows its equations." },
  code: { label: "Code", icon: "code", about: "Runs your Python on entry, no model call, then follows its equations." },
  extract: { label: "Extract variables", icon: "braces", about: "Checks details the conversation already took, then follows its equations." },
  logic_split: { label: "Logic split", icon: "split", about: "Picks the next node by equations. Says nothing." },
  transfer: { label: "Transfer", icon: "phone", about: "Says its line, then hands the conversation to a destination." },
  end: { label: "End", icon: "power", about: "Says its line, then ends the conversation." },
};
export const NO_SPEECH = ["function", "code", "extract", "logic_split"];
export const CHANNEL_LABELS = { voice: "Voice", chat: "Chat" };

/** The link that opens an agent where the person is working on it: the Pilot workspace or the editor. */
export const agentLink = (id) => (state.workspace ? `#pilot/${encodeURIComponent(id)}` : `#${encodeURIComponent(id)}`);

/** The two kinds of agent: a flow has steps (``nodes``), a prompt agent has none (duet/flows/prompt_config.py). */
export const isPrompt = (agent = state.flow) => agent?.kind === "prompt";
export const nodeById = (id) => state.flow?.nodes?.find((n) => n.id === id);
export const varIds = () => state.flow.variables.map((v) => v.id);
export const terminal = (n) => n.type === "transfer" || n.type === "end";
/** How a conversation with the open agent can finish: [{id, name?}]. */
export const endings = () => (isPrompt() ? state.flow.endings : state.flow.nodes.filter(terminal));
export const RUNS_ON_ENTRY = ["function", "code"];   // the system runs something there; it can fail
// The ways out that are not numbered transitions, by key, and the node field each lives in.
const NAMED = { always: "always_edge", else: "else_edge", failure: "failure_edge" };
export const parseKey = (k) => (k in NAMED ? k : Number(k));
export const nodeErrors = (id) => state.errors.filter((e) => e.startsWith(`node ${id}:`));
export const isSelected = (kind, a, b) => state.selected?.kind === kind &&
  (kind === "node" ? state.selected.id === a : state.selected.node === a && String(state.selected.key) === String(b));

/** Every way out of a node with a stable key, in the order the engine checks them. */
export function ways(n) {
  const out = [];
  if (n.always_edge) out.push({ key: "always", kind: "always", e: n.always_edge });
  (n.edges || []).forEach((e, i) => out.push({ key: i, kind: "edge", e }));
  if (n.else_edge || NO_SPEECH.includes(n.type)) out.push({ key: "else", kind: "else", e: n.else_edge });
  // Shown on every function and code node, connected or not: where a failed call goes is a choice to make.
  if (RUNS_ON_ENTRY.includes(n.type)) out.push({ key: "failure", kind: "failure", e: n.failure_edge });
  return out;
}

export function edgeAt(n, key) {
  if (key === "always") return n.always_edge;
  if (key === "else") return (n.else_edge ||= { to: "" });
  if (key === "failure") return (n.failure_edge ||= { to: "" });
  return n.edges[key];
}

/** An edge's condition in one line, for the card. */
export function condText(e) {
  const c = e.condition || {};
  if (c.type === "prompt") return c.text || "";
  const unary = state.defaults.unary_operators;
  const join = c.match === "any" ? " or " : " and ";
  return (c.rules || []).map((r) => unary.includes(r[1])
    ? `${r[0]} ${r[1].replace("_", " ")}`
    : `${r[0]} ${r[1]} "${r[2] ?? ""}"`).join(join);
}

/** An agent loaded from the server with every list the editor walks present. */
export function normalize(f) {
  if (isPrompt(f)) {
    for (const k of ["tools", "details", "knowledge_bases", "tests", "events"]) f[k] ||= [];
    if (!f.endings?.length) f.endings = structuredClone(state.defaults.prompt_agent.endings);
    return f;
  }
  for (const k of ["variables", "knowledge_bases", "knowledge_base_ids", "tools", "tests", "events", "nodes"]) f[k] ||= [];
  for (const n of f.nodes) {
    n.position ||= { x: 0, y: 0 };
    if (!terminal(n)) n.edges ||= [];
    if (n.type === "conversation") {
      n.collects ||= []; n.tools ||= []; n.knowledge_base_ids ||= []; n.components ||= [];
      n.instruction ||= { type: "prompt", text: "" };
    }
    if (n.type === "extract") n.variables ||= [];
  }
  return f;
}

/** The flow's setting, or the default the engine would use. */
export const setting = (key) => state.flow[key] ?? state.defaults.flow[key];
export const channels = () => setting("channels");

export function getPath(obj, path) {
  return path.split(".").reduce((o, k) => (o == null ? undefined : o[k]), obj);
}
export function setPath(obj, path, value) {
  const keys = path.split("."), last = keys.pop();
  keys.reduce((o, k) => (o[k] ??= {}), obj)[last] = value;
}
