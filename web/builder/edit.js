// Every change to the open flow goes through here: it marks the draft unsaved, asks the server to
// validate it (debounced), and tells the views what to redraw.
import { api, problem } from "./api.js";
import { NO_SPEECH, NODE_INFO, emit, nodeById, normalize, state, terminal, varIds, ways } from "./state.js";

const VALIDATE_AFTER_MS = 300;   // typing pauses this long before the draft is checked
const ID_RE = /^[a-z][a-z0-9_]*$/;
let validateTimer = null;

/** The draft changed. ``redraw``: the canvas shows the change (a field typed on a card does not need it). */
export function changed(redraw = false) {
  state.dirty = true;
  state.saveNote = "Unsaved changes";
  emit("status");
  if (redraw) emit("canvas");
  clearTimeout(validateTimer);
  validateTimer = setTimeout(checkDraft, VALIDATE_AFTER_MS);
}

export async function checkDraft() {
  if (!state.flow) return;
  const res = await api.validate(state.flow);
  state.errors = res.ok ? res.body.errors : [problem(res)];
  emit("status");
  emit("errors");
}

export function select(sel) {
  state.selected = sel;
  if (sel) { state.mode = "settings"; state.settingsTab = "node"; }
  emit("canvas");
  emit("panel");
}

/** Select without rebuilding the cards: used while typing in a card, so the cursor stays put. */
export function selectQuiet(sel) {
  state.selected = sel;
  state.mode = "settings";
  state.settingsTab = "node";
  emit("selection");
  emit("panel");
}

export function openGlobal(section) {
  state.mode = "settings";
  state.settingsTab = "global";
  state.openSections.add(section);
  emit("panel");
}

function newNodeId(prefix) {
  let i = 1;
  while (nodeById(`${prefix}_${i}`)) i++;
  return `${prefix}_${i}`;
}

/** A node of ``type`` with every field its editor shows. */
export function addNode(type, position) {
  const id = newNodeId({ logic_split: "split", conversation: "step" }[type] || type);
  const n = { id, type, name: NODE_INFO[type].label, position };
  if (type === "conversation") Object.assign(n, { instruction: { type: "prompt", text: "" }, collects: [], knowledge_base_ids: [], tools: [], edges: [], components: [] });
  if (type === "function") Object.assign(n, { tool: state.flow.tools[0]?.id || "", args: {}, speak_during: "", edges: [], else_edge: null, failure_edge: null });
  if (type === "code") Object.assign(n, { code: "# values: the call's details (a dict of strings)\n# set result to a dict; map its keys to variables below\nresult = {}\n", response_variables: {}, speak_during: "", edges: [], else_edge: null });
  if (type === "extract") Object.assign(n, { variables: [], edges: [], else_edge: null });
  if (type === "logic_split") Object.assign(n, { edges: [], else_edge: null });
  if (type === "transfer") Object.assign(n, { say: "", say_type: "line", destination: "" });
  if (type === "end") Object.assign(n, { say: "", say_type: "line" });
  state.flow.nodes.push(n);
  select({ kind: "node", id });
  changed(true);
}

export function addEdge(n, type) {
  const condition = type === "prompt" ? { type: "prompt", text: "" }
    : { type: "equation", match: "all", rules: [[varIds()[0] || "", "exists"]] };
  n.edges.push({ id: `${n.id}_e${n.edges.length + 1}`, to: "", condition });
  select({ kind: "edge", node: n.id, key: n.edges.length - 1 });
  changed(true);
}

export function deleteSelected() {
  const sel = state.selected;
  if (!sel) return;
  if (sel.kind === "node") {
    state.flow.nodes = state.flow.nodes.filter((n) => n.id !== sel.id);
    for (const n of state.flow.nodes) for (const w of terminal(n) ? [] : ways(n)) if (w.e?.to === sel.id) w.e.to = "";
  } else {
    const n = nodeById(sel.node);
    if (sel.key === "else") n.else_edge = NO_SPEECH.includes(n.type) ? { to: "" } : null;
    else if (sel.key === "failure") n.failure_edge = null;
    else if (sel.key === "always") n.always_edge = null;
    else n.edges.splice(sel.key, 1);
  }
  state.selected = null;
  changed(true);
  emit("panel");
}

/** Give a node a new id, and follow it everywhere the flow refers to it. Returns an error sentence or "". */
export function renameNode(n, id) {
  if (!ID_RE.test(id)) return "Ids are lower_snake_case: a letter, then letters, digits or _.";
  if (id !== n.id && nodeById(id)) return `Another node is already called ${id}.`;
  const old = n.id;
  for (const m of state.flow.nodes) for (const w of terminal(m) ? [] : ways(m)) if (w.e?.to === old) w.e.to = id;
  if (state.flow.start_node_id === old) state.flow.start_node_id = id;
  for (const t of state.flow.tests) if (t.expect?.outcome === old) t.expect.outcome = id;
  n.id = id;
  state.selected = { kind: "node", id };
  changed(true);
  return "";
}

// ---- agents: open, save, create ----------------------------------------------------------------

export async function loadAgents() {
  const res = await api.agents();
  state.agents = res.ok ? res.body.agents : [];
  emit("agents");
}

export async function openAgent(id) {
  const res = await api.agent(id);
  if (!res.ok) { alert(problem(res)); return false; }
  state.agentId = id;
  state.flow = normalize(res.body);
  state.selected = null;
  state.dirty = false;
  state.saveNote = "";
  state.errors = [];
  state.hot = new Set();
  state.hotEdges = new Set();
  state.settingsTab = "global";
  if (!["sim", "versions", "assistant", "talk"].includes(state.mode)) state.mode = "settings";
  history.replaceState(null, "", `#${encodeURIComponent(id)}`);
  emit("agents");
  emit("opened");
  checkDraft();
  return true;
}

/** Save the draft as a new version. Returns whether it saved. */
export async function save(note) {
  if (!state.flow) return false;
  const res = await api.save(state.agentId, state.flow, note);
  if (!res.ok) {
    state.errors = res.body.errors || [problem(res)];
    state.saveNote = "Not saved: fix the problems first";
    emit("status");
    emit("errors");
    emit("showErrors");
    return false;
  }
  state.dirty = false;
  state.saveNote = `Saved as version ${res.body.version}`;
  emit("status");
  await loadAgents();
  if (state.mode === "versions") emit("panel");
  return true;
}

/** A new agent with one step, saved at once so it has a first version. */
/** A new agent copied from a template on the server (duet/flows/templates.py; "blank" starts from scratch). */
export async function createAgent(id, name, template = "blank") {
  const res = await api.fromTemplate(id, template, name);
  if (!res.ok) return problem(res);
  await loadAgents();
  await openAgent(id);
  return "";
}

export const isAgentId = (id) => ID_RE.test(id);
