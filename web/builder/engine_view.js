// What the engine did during a conversation, from its events (duet/flows/watched.py): live, as a call made in the builder
// sends them, or from a saved conversation (``replay``):
// where the call is, what it knows, what it waits for, and a line in plain words for each thing that happened.
import { h } from "./dom.js";

const seconds = (ms) => `${(ms / 1000).toFixed(1)} s`;
const show = (v) => (typeof v === "string" ? v : JSON.stringify(v));

export const nowhere = () => ({ path: [], node: null, values: {}, waiting: "", ended: false });

/** Take one event into ``at`` and return what to write about it, in order. ``nameOf``: a step's id -> its name. */
export function follow(at, e, nameOf = (id) => id) {
  const lines = [], noted = [];
  for (const id of e.path || []) {
    if (id === at.path.at(-1)) continue;
    if (at.path.length) lines.push(`Step: ${nameOf(id)}`);
    at.path.push(id);
  }
  at.node = at.path.at(-1) || e.node;
  for (const [id, value] of Object.entries(e.values || {})) {
    if (show(at.values[id]) !== show(value)) noted.push(`Noted ${id}: ${show(value)}`);
  }
  for (const id of Object.keys(at.values)) if (!(id in (e.values || {}))) noted.push(`Dropped ${id}`);
  at.values = e.values || {};
  at.waiting = e.waiting || "";
  const what = {
    tool: () => `Sent ${e.tool}: ${show(e.args)}\nIt answered: ${show(e.result)}`,
    not_sent: () => `Held back ${e.tool}: ${e.why}`,
    kb_lookup: () => `Looked up "${e.query}": ${e.outcome}`,
    interrupted: () => "You cut in",
    quiet: () => `Nothing heard for ${e.seconds} s`,
    model_slow: () => "The model is slow, so a second one was asked too",
    model_failed: () => "The model failed, so another was tried",
    agent: () => (e.first_text_ms == null ? "" : `First words written after ${seconds(e.first_text_ms)}`),
    ended: () => `Ended: ${nameOf(e.id)}`,
  }[e.event]?.();
  // What a tool answered comes before what was noted from it; anything else is said after what it noted.
  lines.push(...(e.event === "tool" ? [what, ...noted] : [...noted, what]).filter(Boolean));
  if (e.event === "ended") at.ended = true;
  return lines;
}

/** A saved conversation's messages as the lines to show, in order: {role, text, at}, ``at`` being where it stood then. */
export function replay(messages, nameOf) {
  const at = nowhere(), lines = [];
  for (const m of messages) {
    const texts = m.role === "engine" ? follow(at, { ...m.data, event: m.kind }, nameOf)
      : m.role === "tool" ? follow(at, { event: "tool", tool: m.kind, args: m.data.arguments, result: m.data.result, values: at.values }, nameOf)
        : [m.text || `(${m.kind})`];
    const role = m.role === "tool" ? "engine" : m.role;
    for (const text of texts) lines.push({ role, text, at: structuredClone(at) });
  }
  return lines;
}

/** Where the call is now, above the transcript. ``step``: the current step's name, "" for an agent without steps. */
export function engineNow(at, step) {
  const known = Object.entries(at.values);
  return h("dl", { class: "engine-now", "aria-label": "What the engine is doing" },
    step ? [h("dt", {}, at.ended ? "Ended at" : "Step now"), h("dd", { class: "engine-step" }, step)] : null,
    known.length ? [h("dt", {}, "It knows"), h("dd", {}, known.map(([id, v]) => `${id}: ${show(v)}`).join(", "))] : null,
    at.waiting ? [h("dt", {}, "Needs a yes to"), h("dd", {}, at.waiting)] : null);
}
