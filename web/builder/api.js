// The builder's server API (duet/flows/builder_api.py; knowledge bases: duet/flows/knowledge_api.py). Every call resolves to {ok, status, body}, so a
// refused save (400 with {errors}) is data for the page to show, not an exception.

const BASE = "/api/flows/builder";
const KNOWLEDGE = "/api/flows/knowledge";

async function call(method, path, body, base = BASE) {
  const opts = { method, headers: {} };
  if (body instanceof FormData) {
    opts.body = body;   // the browser sets the multipart boundary
  } else if (body !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  let r;
  try {
    r = await fetch(base + path, opts);
  } catch (e) {
    return { ok: false, status: 0, body: { detail: `The server did not answer: ${e.message || e}` } };
  }
  const data = await r.json().catch(() => ({}));
  return { ok: r.ok, status: r.status, body: data };
}

/** One readable sentence from a failed call's body. */
export function problem(res) {
  const b = res.body || {};
  if (Array.isArray(b.errors) && b.errors.length) return b.errors.join("; ");
  if (typeof b.detail === "string") return b.detail;
  if (Array.isArray(b.detail)) return b.detail.map((d) => d.msg).join("; ");
  return `Request failed (${res.status})`;
}

const id = encodeURIComponent;

/** Knowledge bases in Quarry: the Knowledge page and the agent's knowledge settings. */
export const kbApi = {
  list: () => call("GET", "", undefined, KNOWLEDGE),
  create: (name) => call("POST", "", { name }, KNOWLEDGE),
  get: (kbId) => call("GET", `/${id(kbId)}`, undefined, KNOWLEDGE),
  upload: (kbId, files) => {
    const form = new FormData();
    [...files].forEach((f) => form.append("files", f));
    return call("POST", `/${id(kbId)}/files`, form, KNOWLEDGE);
  },
  rebuild: (kbId) => call("POST", `/${id(kbId)}/index`, undefined, KNOWLEDGE),
  search: (kbId, q, k) => call("GET", `/${id(kbId)}/search?q=${id(q)}&k=${k}`, undefined, KNOWLEDGE),
};

export const api = {
  defaults: () => call("GET", "/defaults"),
  agents: () => call("GET", "/agents"),
  agent: (agentId) => call("GET", `/agents/${id(agentId)}`),
  templates: () => call("GET", "/templates"),
  sites: (agentId) => call("GET", `/agents/${id(agentId)}/sites`),
  addSite: (agentId, site) => call("POST", `/agents/${id(agentId)}/sites`, site),
  editSite: (key, site) => call("PUT", `/sites/${id(key)}`, site),
  removeSite: (key) => call("DELETE", `/sites/${id(key)}`),
  fromTemplate: (agentId, template, name) => call("POST", `/agents/${id(agentId)}/from-template`, { template, name }),
  save: (agentId, doc, note) => call("PUT", `/agents/${id(agentId)}${note ? `?note=${id(note)}` : ""}`, doc),
  validate: (doc) => call("POST", "/validate", doc),
  preview: (nodeId, doc) => call("POST", `/preview/${encodeURIComponent(nodeId)}`, doc),
  versions: (agentId) => call("GET", `/agents/${id(agentId)}/versions`),
  version: (agentId, v) => call("GET", `/agents/${id(agentId)}/versions/${id(v)}`),
  revert: (agentId, v) => call("POST", `/agents/${id(agentId)}/revert/${id(v)}`),
  testTool: (tool, args, useMock) => call("POST", "/tools/test", { tool, args, use_mock: useMock }),
  simulate: (agentId, opts) => call("POST", `/agents/${id(agentId)}/simulate`, opts),
  simulation: (job) => call("GET", `/simulate/${id(job)}`),
};

/** Saved conversations (duet/history_api.py). ``customers``: without the ones made to test the agent. */
const HISTORY = "/api/conversations";
const whose = (agentId, customers) => `?agent=${id(agentId)}${customers ? "&customers=1" : ""}`;
export const history = {
  list: (agentId, customers) => call("GET", whose(agentId, customers), undefined, HISTORY),
  steps: (agentId, customers) => call("GET", `/steps${whose(agentId, customers)}`, undefined, HISTORY),
  get: (conversationId) => call("GET", `/${id(conversationId)}`, undefined, HISTORY),
};

// The build assistant (duet/flows/assistant/api.py), under the builder's API.
const AS = "/assistant";

export const assistantApi = {
  status: () => call("GET", `${AS}/status`),
  sessions: (agentId) => call("GET", `${AS}/sessions?agent=${id(agentId)}`),
  start: (body) => call("POST", `${AS}/sessions`, body),
  review: (sid) => call("GET", `${AS}/sessions/${id(sid)}`),   // the draft, its changes and the nodes they touch
  turn: (sid, text, screen) => call("POST", `${AS}/sessions/${id(sid)}/turns`, { text, screen }),
  stop: (sid) => call("POST", `${AS}/sessions/${id(sid)}/stop`),
  eventsUrl: (sid, after) => `${BASE}${AS}/sessions/${id(sid)}/events?after=${after}`,
};

// The test suite (duet/flows/suite_api.py): sets of cases, personas, eval runs, compare.
export const suite = {
  options: () => call("GET", "/suite/options"),
  personas: () => call("GET", "/suite/personas"),
  savePersona: (pid, persona, create) => call("PUT", `/suite/personas/${id(pid)}${create ? "?create=true" : ""}`, persona),
  deletePersona: (pid) => call("DELETE", `/suite/personas/${id(pid)}`),
  sets: (agentId) => call("GET", `/agents/${id(agentId)}/suite/sets`),
  createSet: (agentId, body) => call("POST", `/agents/${id(agentId)}/suite/sets`, body),
  set: (setId) => call("GET", `/suite/sets/${id(setId)}`),
  saveSet: (setId, body) => call("PUT", `/suite/sets/${id(setId)}`, body),
  deleteSet: (setId) => call("DELETE", `/suite/sets/${id(setId)}`),
  setVersions: (setId) => call("GET", `/suite/sets/${id(setId)}/versions`),
  revertSet: (setId, v) => call("POST", `/suite/sets/${id(setId)}/revert/${id(v)}`),
  check: (agentId, cases) => call("POST", `/agents/${id(agentId)}/suite/check`, { cases }),
  generate: (agentId, body) => call("POST", `/agents/${id(agentId)}/suite/generate`, body),
  coverage: (setId) => call("GET", `/suite/sets/${id(setId)}/coverage`),
  runCoverage: (runId) => call("GET", `/suite/runs/${id(runId)}/coverage`),
  failureModes: (agentId) => call("GET", `/agents/${id(agentId)}/suite/failure-modes`),
  saveFailureModes: (agentId, list) => call("PUT", `/agents/${id(agentId)}/suite/failure-modes`, { failure_modes: list }),
  startRun: (agentId, body) => call("POST", `/agents/${id(agentId)}/suite/runs`, body),
  runs: (agentId) => call("GET", `/agents/${id(agentId)}/suite/runs`),
  run: (runId) => call("GET", `/suite/runs/${id(runId)}`),
  conversation: (runId, seq) => call("GET", `/suite/runs/${id(runId)}/conversations/${id(seq)}`),
  stopRun: (runId) => call("POST", `/suite/runs/${id(runId)}/stop`),
  compare: (a, b) => call("GET", `/suite/compare?a=${id(a)}&b=${id(b)}`),
  // A person plays the caller: a live conversation, then a draft case from it.
  playStart: (agentId, body) => call("POST", `/agents/${id(agentId)}/suite/play`, body),
  playSay: (playId, body) => call("POST", `/suite/play/${id(playId)}`, body),
  playCase: (playId, body) => call("POST", `/suite/play/${id(playId)}/case`, body),
  /** A turn whose reply streams: ``onPiece(text)`` as the agent writes; resolves like the other calls. */
  // Where Talk's chat window sends its AG-UI runs (suite_api.py, /suite/play/{id}/run).
  playRunUrl: (playId) => `${BASE}/suite/play/${id(playId)}/run`,
  callCase: (agentId, body) => call("POST", `/agents/${id(agentId)}/suite/call-case`, body),
};
