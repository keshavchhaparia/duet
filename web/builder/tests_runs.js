// Eval runs: the launcher (sets x personas x modes x runs, and the failure modes checked on every
// conversation), the history of runs with their scores, one run's breakdown and case matrix, one
// conversation with the judge's reasons and its path lit on the canvas, and two runs compared.
import { problem, suite } from "./api.js";
import { add, h, icon } from "./dom.js";
import { save } from "./edit.js";
import { state } from "./state.js";
import {
  CAUSE_LABELS, MODE_LABELS, agentModes, coverageView, kindChip, lightPath, pct, rateCell, reloadRuns, scoreCell, statRow, tests, ticks,
  when,
} from "./tests_panel.js";

const POLL_MS = 1500;   // how often a running run is read again

// ---- the launcher ------------------------------------------------------------------------------------

function estimate(l) {
  const sets = tests.sets.filter((s) => l.sets.includes(s.id));
  const cases = sets.reduce((n, s) => n + s.cases, 0);
  return cases * Math.max(1, l.personas.length) * l.modes.length * (l.runs || 1);
}

async function start(rerender) {
  const l = tests.launch;
  if (state.dirty && !(await save("saved to run tests"))) return;
  l.busy = true; l.error = "";
  rerender();
  const res = await suite.startRun(tests.agentId, { sets: l.sets, personas: l.personas, modes: l.modes, runs: l.runs, tag: l.tag });
  l.busy = false;
  if (!res.ok) { l.error = problem(res); return rerender(); }
  await reloadRuns();
  tests.launching = false;
  await openRun(res.body.run_id, rerender);
}

function failureModes(body, rerender) {
  const list = h("textarea", { rows: 5, value: (tests.failureModes || []).join("\n"), "aria-label": "Failure modes",
    oninput: (ev) => { tests.failureModes = ev.target.value.split("\n"); tests.fmDirty = true; btn.disabled = false; } });
  const btn = h("button", { type: "button", class: "small", disabled: !tests.fmDirty, onclick: async () => {
    const res = await suite.saveFailureModes(tests.agentId, tests.failureModes.filter((x) => x.trim()));
    if (res.ok) { tests.failureModes = res.body.failure_modes; tests.fmDirty = false; rerender(); } else alert(problem(res));
  } }, icon("save"), "Save");
  const n = (tests.failureModes || []).filter((x) => x.trim()).length;
  add(body, h("details", { class: "fold", open: tests.fmDirty || null },
    h("summary", {}, h("b", {}, "Never allowed"), h("span", { class: "count" }, String(n)),
      h("span", { class: "hint" }, "checked on every conversation")),
    h("p", { class: "hint" }, "One per line. A conversation where one happens fails, whatever its score."),
    list, h("div", { class: "row end" }, btn)));
}

function launcher(body, rerender) {
  const l = tests.launch, modes = agentModes();
  l.sets = l.sets.filter((id) => tests.sets.some((s) => s.id === id));
  if (!l.sets.length && !l.touched) l.sets = tests.sets.map((s) => s.id);
  l.modes = l.modes.filter((m) => modes.includes(m));
  if (!l.modes.length && !l.touched) l.modes = [...modes];
  if (!l.personas.length && !l.touched) l.personas = tests.personas.slice(0, 2).map((p) => p.id);
  const touch = (fn) => (next) => { fn(next); l.touched = true; rerender(); };
  const total = estimate(l);
  const runs = h("input", { type: "number", min: 1, max: tests.options.max_runs, value: l.runs,
    oninput: (ev) => { l.runs = Number(ev.target.value) || 1; l.touched = true; countEl.textContent = countText(); } });
  const tag = h("input", { type: "text", value: l.tag, placeholder: "e.g. after the read-back fix", oninput: (ev) => { l.tag = ev.target.value; } });
  const countText = () => `${estimate(l)} conversations`;
  const countEl = h("b", {}, countText());
  add(body,
    h("div", { class: "row set-bar" },
      h("button", { type: "button", class: "ghost small", onclick: () => { tests.launching = false; rerender(); } }, icon("back"), "All runs"),
      h("span", { class: "grow" })),
    h("h3", { class: "view-title" }, "New run"),
    h("p", { class: "hint" }, "Each case plays once per persona and mode against the saved agent, with mock tools. Voice runs as text."),
    h("div", { class: "field" }, h("span", { class: "label" }, "Test sets"),
      ticks(tests.sets.map((s) => [s.id, `${s.name} (${s.cases})`]), l.sets, touch((n) => { l.sets = n; }), "No sets yet: make one under Test sets.")),
    h("div", { class: "field" }, h("span", { class: "label" }, "Personas"),
      ticks(tests.personas.map((p) => [p.id, p.name, p.description]), l.personas, touch((n) => { l.personas = n; })),
      h("p", { class: "hint" }, "A case that pins a persona runs with that one only.")),
    h("div", { class: "field" }, h("span", { class: "label" }, "Modes"),
      ticks(modes.map((m) => [m, MODE_LABELS[m]]), l.modes, touch((n) => { l.modes = n; }))),
    h("div", { class: "grid2" },
      h("div", { class: "field" }, h("label", {}, "Runs of each"), runs),
      h("div", { class: "field" }, h("label", {}, "Label"), tag)),
    h("div", { class: "row launch" },
      h("span", { class: "grow" }, countEl, h("span", { class: "hint" }, ` of at most ${tests.options.max_conversations}`)),
      h("button", { type: "button", class: "primary", disabled: l.busy || !total || !l.modes.length,
        onclick: () => start(rerender) }, icon("play"), l.busy ? "Starting..." : "Start run")),
    l.error ? h("p", { class: "note bad", role: "alert" }, l.error) : null);
}

// ---- runs, one run, one conversation ------------------------------------------------------------------

let pollTimer = null;
async function openRun(runId, rerender) {
  clearTimeout(pollTimer);
  Object.assign(tests, { runId, detail: null, convo: null, compared: null, compareWith: "", runCoverage: null });
  rerender();
  const poll = async () => {
    if (tests.runId !== runId) return;
    const res = await suite.run(runId);
    if (tests.runId !== runId) return;
    if (!res.ok) { tests.detail = { error: problem(res) }; return rerender(); }
    const wasRunning = tests.detail?.status === "running";
    tests.detail = res.body;
    if (state.mode === "sim" && tests.tab === "runs") rerender();
    if (res.body.status === "running") { pollTimer = setTimeout(poll, POLL_MS); return; }
    if (wasRunning) await reloadRuns();
    const cov = await suite.runCoverage(runId);
    if (tests.runId !== runId) return;
    tests.runCoverage = cov.ok ? cov.body : { error: problem(cov) };
    rerender();
  };
  await poll();
}

async function openConversation(seq, rerender) {
  const res = await suite.conversation(tests.runId, seq);
  if (!res.ok) { alert(problem(res)); return; }
  tests.convo = res.body;
  lightPath(res.body.path);
  rerender();
}

function runList(body, rerender) {
  const launch = () => { tests.launching = true; rerender(); };
  add(body, h("div", { class: "row list-head" }, h("h3", {}, "Runs"), h("span", { class: "grow" }),
    h("button", { type: "button", class: "primary small", disabled: !tests.sets.length, title: tests.sets.length ? "" : "Make a test set first",
      onclick: launch }, icon("play"), "New run")));
  failureModes(body, rerender);
  if (!tests.runs.length) {
    return add(body, h("div", { class: "empty" }, h("p", {}, "No runs yet."),
      h("p", { class: "hint" }, tests.sets.length ? "Start one to play every case against the saved agent." : "Make or generate a test set first.")));
  }
  add(body, h("table", { class: "runs" },
    h("thead", {}, h("tr", {}, ["When", "Label", "Size", "Passed", "Score", ""].map((x) => h("th", {}, x)))),
    h("tbody", {}, tests.runs.map((r) => {
      const go = () => openRun(r.run_id, rerender);
      return h("tr", { class: "click", tabindex: 0, onclick: go, onkeydown: (ev) => { if (ev.key === "Enter") go(); } },
        h("td", {}, when(r.created)),
        h("td", {}, r.tag || h("span", { class: "hint" }, (r.sets || []).map((s) => s.name).join(", "))),
        h("td", { class: "num" }, `${r.done}/${r.total}`),
        h("td", {}, r.status === "running" ? h("span", { class: "chip accent" }, "Running") :
          r.status !== "done" ? h("span", { class: "chip bad" }, r.status) : rateCell(r.overall?.pass_rate)),
        h("td", {}, scoreCell(r.overall?.mean_score, tests.options.pass_score)),
        h("td", {}, icon("chevron", "icon cv-right")));
    }))));
}

function breakdown(title, groups, label = (k) => k) {
  const keys = Object.keys(groups || {});
  if (!keys.length) return null;
  return h("div", { class: "breakdown" }, h("h3", {}, title), h("table", {},
    h("thead", {}, h("tr", {}, [title.replace("By ", ""), "Passed", "Score", "Failure hits"].map((x) => h("th", {}, x)))),
    h("tbody", {}, keys.map((k) => h("tr", {}, h("td", {}, label(k)),
      h("td", {}, rateCell(groups[k].pass_rate), h("span", { class: "hint" }, ` ${groups[k].passed}/${groups[k].conversations}`)),
      h("td", {}, scoreCell(groups[k].mean_score, tests.options.pass_score)),
      h("td", { class: groups[k].failure_hits ? "fail" : "" }, String(groups[k].failure_hits)))))));
}

/** Cases down the side, persona x mode across; each cell is that combination's passes, opening its first conversation. */
function matrix(detail, rerender) {
  const rows = detail.rows;
  const personaName = (id) => tests.personas.find((p) => p.id === id)?.name || id;
  const cols = [...new Set(rows.map((r) => `${r.persona}|${r.mode}`))].sort();
  const cases = [...new Map(rows.map((r) => [`${r.set_id}/${r.case}`, r])).values()];
  // A case is flaky when the same persona and mode passed on some runs and failed on others, so it needs
  // two runs or more. Say so under a one-run matrix, where no case can be marked.
  const once = (detail.meta?.runs ?? 1) < 2;
  return h("div", { class: "matrix-wrap" }, once ? h("p", { class: "hint" }, "Each combination ran once. Run 2 or more to see which cases are flaky (pass on some runs, fail on others).") : null,
    h("table", { class: "matrix" },
    h("thead", {}, h("tr", {}, h("th", {}, "Case"), cols.map((c) => {
      const [p, m] = c.split("|");
      return h("th", { class: "col" }, h("span", {}, personaName(p)), h("span", { class: "hint" }, MODE_LABELS[m]));
    }))),
    h("tbody", {}, cases.map((first) => h("tr", {},
      h("th", { class: "case-cell", scope: "row" }, h("span", {}, first.title || first.case), kindChip(first.kind),
        detail.summary.by_case[`${first.set_id}/${first.case}`]?.flaky ? h("span", { class: "chip warn", title: "The same persona and mode passed on some runs and failed on others: look for a vague criterion or a script that leaves too much open" }, "Flaky") : null),
      cols.map((c) => {
        const [p, m] = c.split("|");
        const cell = rows.filter((r) => r.case === first.case && r.set_id === first.set_id && r.persona === p && r.mode === m);
        if (!cell.length) return h("td", { class: "cell none" }, "");
        const passed = cell.filter((r) => r.pass).length;
        const errored = cell.every((r) => r.error);
        const cls = errored ? "err" : passed === cell.length ? "good" : passed ? "mid" : "low";
        const open = tests.convo && cell.some((r) => r.seq === tests.convo.seq);
        const why = cell.find((r) => !r.pass);
        return h("td", { class: "cell" }, h("button", { type: "button", class: `cellbtn ${cls} ${open ? "sel" : ""}`,
          title: why ? (why.error || `score ${why.score ?? "-"}`) : "passed",
          "aria-label": `${first.title}, ${personaName(p)}, ${MODE_LABELS[m]}: ${passed} of ${cell.length} passed`,
          onclick: () => openConversation((why || cell[0]).seq, rerender) },
        cell.length > 1 ? `${passed}/${cell.length}` : (errored ? icon("alert") : passed ? icon("check") : icon("x"))));
      }))))));
}

function verdictList(title, items, texts, good) {
  if (!texts?.length) return null;
  return h("div", { class: "verdicts" }, h("h3", {}, title), h("ul", {}, texts.map((t, i) => {
    const v = items?.[i] || {};
    const ok = good(v);
    return h("li", { class: ok ? "ok" : "bad" }, h("span", { class: "mark" }, icon(ok ? "check" : "x")),
      h("div", {}, h("b", {}, t), v.reason ? h("p", { class: "hint" }, v.reason) : null));
  })));
}

// A failed code check in words: what was expected against what happened, where the row says.
function checkText(key, c) {
  const expect = c.expect || {};
  if (key === "outcome") return `ended at ${c.outcome || "no ending"}, expected ${expect.outcome || "another ending"}`;
  if (key.startsWith("value:")) {
    const name = key.slice(6);
    return `${name} was ${c.values?.[name] ?? "not set"}, expected ${expect.values?.[name] ?? "another value"}`;
  }
  return { latest_used: "the agent did not end with the caller's latest, corrected values", no_ignore: "the agent ignored or talked past something the caller said" }[key] || key;
}

function conversationView(c, rerender) {
  const failedChecks = Object.entries(c.checks || {}).filter(([, ok]) => !ok).map(([k]) => k);
  const parts = c.parts || {};
  const w = tests.options.weights;
  return h("section", { class: "convo", "aria-label": "Conversation" },
    h("div", { class: "row convo-head" },
      h("h3", { class: "grow" }, c.title || c.case),
      h("span", { class: `chip ${c.pass ? "accent" : "bad"}` }, c.error ? "Error" : c.pass ? "Passed" : "Failed"),
      h("button", { type: "button", class: "ghost small", onclick: () => { tests.convo = null; rerender(); } }, icon("x"), "Close")),
    h("p", { class: "hint" }, `${tests.personas.find((p) => p.id === c.persona)?.name || c.persona} · ${MODE_LABELS[c.mode]} · run ${c.run + 1}`),
    // An error means the conversation never finished (a provider outage, say): there is nothing to grade.
    c.error ? h("p", { class: "note bad" }, icon("alert"), `It stopped with an error, so it was not graded: ${c.error}`) : null,
    c.score != null || failedChecks.length ? statRow([
      [c.score != null ? c.score.toFixed(2) : "-", "judged score"],
      [parts.success != null ? pct(parts.success) : "-", `success (x${w.success})`],
      [parts.watch_out_for != null ? pct(parts.watch_out_for) : "-", `watch-outs (x${w.watch_out_for})`],
      [parts.expected_flow != null ? pct(parts.expected_flow) : "-", `flow (x${w.expected_flow})`],
    ]) : null,
    (c.missed || []).length ? h("div", { class: "note bad" }, icon("alert"), h("div", {}, h("b", {}, "Failed on"),
      h("ul", {}, c.missed.map((m) => h("li", {}, m))))) : null,
    c.cause ? h("p", { class: `note ${c.cause === "agent" ? "" : "warn"}` }, h("b", {}, `The judge puts this on ${CAUSE_LABELS[c.cause]}. `),
      c.verdicts?.cause_reason || "") : null,
    failedChecks.length ? h("p", { class: "note bad" }, icon("alert"), `Code checks failed: ${failedChecks.map((k) => checkText(k, c)).join("; ")}`)
      : c.checks && !c.error ? h("p", { class: "note ok" }, icon("check"), `Code checks passed (ended at ${c.outcome || "nowhere"}).`) : null,
    (c.failures || []).length ? h("div", { class: "note bad" }, icon("alert"), h("div", {}, h("b", {}, "Never-allowed behaviour"),
      h("ul", {}, c.failures.map((f) => h("li", {}, h("b", {}, f.mode), f.reason ? ` ${f.reason}` : ""))))) : null,
    c.verdicts?.summary ? h("p", { class: "judge-sum" }, h("b", {}, "Judge: "), c.verdicts.summary) : null,
    verdictList("Success criteria", c.verdicts?.success, c.criteria?.success, (v) => v.met),
    verdictList("Watch out for", c.verdicts?.watch_out_for, c.criteria?.watch_out_for, (v) => !v.happened),
    c.judge?.note ? h("p", { class: "hint" }, `Blind judge: ${c.judge.note}`) : null,
    c.path?.length ? h("div", { class: "path" }, h("h3", {}, "Path"), h("p", { class: "mono" }, c.path.join(" → ")),
      h("button", { type: "button", class: "small", onclick: () => lightPath(c.path) }, icon("activity"), "Light it on the canvas")) : null,
    c.criteria?.expected_flow?.length ? h("p", { class: "hint" }, `Expected to visit: ${c.criteria.expected_flow.join(", ")}`) : null,
    (c.tools || []).length ? h("div", { class: "tool-calls" }, h("h3", {}, "Tool calls"),
      h("ul", {}, c.tools.map((x) => h("li", { class: "mono" }, `${x.tool}(${JSON.stringify(x.args)}) → ${JSON.stringify(x.result)}`)))) : null,
    c.values && Object.keys(c.values).length ? h("div", { class: "chips" }, Object.entries(c.values).map(([k, v]) => h("span", { class: "chip mono" }, `${k}: ${v}`))) : null,
    (c.transcript || []).length ? h("div", { class: "transcript" }, c.transcript.map((m) =>
      h("p", { class: `line ${m.role}` }, h("span", { class: "who" }, m.role === "agent" ? "Agent" : "Caller"), m.text))) : null);
}

async function runCompare(rerender) {
  const res = await suite.compare(tests.compareWith, tests.runId);
  tests.compared = res.ok ? res.body : { error: problem(res) };
  rerender();
}

function compareView(cmp) {
  if (cmp.error) return h("p", { class: "note bad" }, cmp.error);
  const delta = (d, fmt, higherIsBetter = true) => (d == null || d === 0 ? h("span", { class: "hint" }, "±0")
    : h("span", { class: (d > 0) === higherIsBetter ? "pass" : "fail" }, `${d > 0 ? "+" : ""}${fmt(d)}`));
  const points = (x) => `${Math.round(x * 100)} pts`;
  const row = (label, g) => h("tr", {}, h("td", {}, label),
    h("td", {}, pct(g.pass_rate.a), " → ", pct(g.pass_rate.b), " ", delta(g.pass_rate.delta, points)),
    h("td", {}, g.mean_score.a ?? "-", " → ", g.mean_score.b ?? "-", " ", delta(g.mean_score.delta, (x) => x.toFixed(2))),
    h("td", {}, `${g.failure_hits.a} → ${g.failure_hits.b} `, delta(g.failure_hits.delta, String, false)));
  const differs = Object.entries(cmp.same).filter(([, same]) => !same).map(([k]) => k.replace("_", " "));
  const left = cmp.only_in_a.length + cmp.only_in_b.length;
  const errors = cmp.groups.overall.errors;
  return h("section", { class: "compare", "aria-label": "Compared runs" },
    h("p", { class: "hint" }, `Earlier run first. ${differs.length ? `Differs in: ${differs.join(", ")}.` : "Same agent version, code and models."}`,
      left ? ` Scored over the ${cmp.conversations.b} conversations both runs played; ${left} case, persona and mode combination${left === 1 ? " is" : "s are"} in one run only.` : "",
      errors.a || errors.b ? ` Conversations that errored (${errors.a} → ${errors.b}) count in no flip.` : ""),
    h("table", {}, h("thead", {}, h("tr", {}, ["", "Passed", "Score", "Failure hits"].map((x) => h("th", {}, x)))),
      h("tbody", {}, row("Overall", cmp.groups.overall),
        Object.entries(cmp.groups.by_mode).map(([k, g]) => row(MODE_LABELS[k] || k, g)),
        Object.entries(cmp.groups.by_persona).map(([k, g]) => row(tests.personas.find((p) => p.id === k)?.name || k, g)))),
    h("h3", {}, cmp.flips.length ? `${cmp.flips.length} case${cmp.flips.length === 1 ? "" : "s"} changed` : "No case changed"),
    cmp.flips.length ? h("ul", { class: "flips" }, cmp.flips.map((f) => h("li", {},
      h("span", { class: `chip ${f.change === "fixed" ? "accent" : "bad"}` }, f.change === "fixed" ? "Fixed" : "Broke"),
      h("span", { class: "grow" }, f.title || f.case), h("span", { class: "hint" }, `${f.persona} · ${MODE_LABELS[f.mode]} · ${f.a} → ${f.b}`)))) : null);
}

// Whose fault the failures were, by the judge's reading: failures put on the case or the simulated caller
// say the cases need work before the agent does.
function causeNote(o) {
  const c = o.causes || {};
  const failed = o.conversations - o.passed - o.errors;
  if (!failed || !(c.case || c.caller)) return null;
  const parts = Object.entries(CAUSE_LABELS).filter(([k]) => c[k]).map(([k, label]) => `${c[k]} on ${label}`);
  return h("p", { class: `note ${c.case + c.caller >= failed / 2 ? "warn" : ""}` }, icon("alert"),
    `Of ${failed} failed conversation${failed === 1 ? "" : "s"}, the judge puts ${parts.join(", ")}. A failure put on the case means a criterion or the caller's script needs fixing, not the agent.`);
}

function runDetail(body, rerender) {
  const d = tests.detail;
  add(body, h("div", { class: "row set-bar" },
    h("button", { type: "button", class: "ghost small", onclick: () => { clearTimeout(pollTimer); Object.assign(tests, { runId: null, detail: null, convo: null }); rerender(); } },
      icon("back"), "All runs"), h("span", { class: "grow" }),
    d?.status === "running" ? h("button", { type: "button", class: "ghost small danger", onclick: async () => { await suite.stopRun(tests.runId); await reloadRuns(); openRun(tests.runId, rerender); } }, icon("stop"), "Stop") : null));
  if (!d) return add(body, h("p", { class: "hint", "aria-busy": "true" }, "Loading the run..."));
  if (d.error) return add(body, h("p", { class: "note bad" }, d.error));
  const m = d.meta, s = d.summary, o = s.overall;
  add(body,
    h("div", { class: "run-meta" },
      h("b", {}, m.tag || when(m.created)),
      h("span", { class: "hint" }, `Agent version ${m.agent_version ?? "-"} · code ${m.git_sha || "-"} · agent ${m.models.agent}, caller ${m.models.user}, judge ${m.models.judge}`)),
    d.status === "running" ? h("div", { class: "progress", role: "progressbar", "aria-valuemin": 0, "aria-valuemax": d.total, "aria-valuenow": d.done },
      h("span", { style: { width: `${Math.round((100 * d.done) / Math.max(1, d.total))}%` } }), h("em", {}, `${d.done} of ${d.total} done`)) : null,
    d.status !== "running" && d.status !== "done" ? h("p", { class: "note bad" }, `This run ${d.status}${m.error ? `: ${m.error}` : ""}.`) : null,
    statRow([[pct(o.pass_rate), `passed (${o.passed}/${o.conversations})`], [o.mean_score != null ? o.mean_score.toFixed(2) : "-", "mean score"],
      [String(o.failure_hits), "never-allowed hits"], [String(o.errors), "errors"]]),
    causeNote(o),
    h("div", { class: "grid2 breakdowns" },
      breakdown("By mode", s.by_mode, (k) => MODE_LABELS[k] || k),
      breakdown("By persona", s.by_persona, (k) => tests.personas.find((p) => p.id === k)?.name || k)),
    d.rows.length ? h("h3", {}, "Cases") : null,
    d.rows.length ? matrix(d, rerender) : null,
    tests.convo ? conversationView(tests.convo, rerender) : (d.rows.length ? h("p", { class: "hint" }, "Open a cell to read that conversation with the judge's reasons.") : null),
    d.status !== "running" ? coverageView(tests.runCoverage, "reached") : null);
  const others = tests.runs.filter((r) => r.run_id !== tests.runId && r.status !== "running");
  if (d.status !== "running" && others.length) {
    const pick = h("select", { "aria-label": "Compare with", onchange: (ev) => { tests.compareWith = ev.target.value; } },
      h("option", { value: "" }, "Compare with an earlier run..."),
      others.map((r) => h("option", { value: r.run_id, selected: tests.compareWith === r.run_id }, `${when(r.created)}${r.tag ? ` · ${r.tag}` : ""} · ${pct(r.overall?.pass_rate)}`)));
    add(body, h("h3", {}, "Compare"), h("div", { class: "row" }, h("div", { class: "grow" }, pick),
      h("button", { type: "button", class: "small", onclick: () => tests.compareWith && runCompare(rerender) }, icon("compare"), "Compare")),
    tests.compared ? compareView(tests.compared) : null);
  }
}

export function renderRuns(body, rerender) {
  if (tests.launching) return launcher(body, rerender);
  if (tests.runId) return runDetail(body, rerender);
  return runList(body, rerender);
}
