// The right panel's "Node" tab: settings for the selected node or transition.
import { add, h, icon } from "./dom.js";
import { changed, deleteSelected, renameNode, select } from "./edit.js";
import { area, checklist, choice, field, text, toggle } from "./fields.js";
import { componentsEditor } from "./components_editor.js";
import { CHANNEL_LABELS, NODE_INFO, channels, edgeAt, nodeById, nodeErrors, setting, state, terminal, varIds } from "./state.js";

const INSTRUCTION_TYPES = [["prompt", "Prompt: the model writes the words"], ["static_text", "Fixed line: said word for word"]];

function heading(iconName, title, onDelete) {
  return h("div", { class: "panel-head" }, h("span", { class: "type-icon" }, icon(iconName)), h("h2", {}, title),
    h("button", { type: "button", class: "small danger", onclick: onDelete }, icon("trash"), "Delete"));
}

function errorList(errs, prefix) {
  if (!errs.length) return null;
  return h("div", { class: "note bad", role: "alert" }, icon("alert"),
    h("ul", {}, errs.map((e) => h("li", {}, e.replace(prefix, "")))));
}

function idField(n, rerender) {
  const input = h("input", { class: "mono", value: n.id, "aria-describedby": "node-id-err" });
  const err = h("p", { class: "field-error", id: "node-id-err", role: "alert" });
  input.addEventListener("change", () => {
    const problem = renameNode(n, input.value.trim());
    if (problem) { err.textContent = problem; input.setAttribute("aria-invalid", "true"); } else rerender();
  });
  return h("div", {}, field("Id", input, "Transitions and tests refer to it. lower_snake_case."), err);
}

/** Per-channel versions of a node's instruction (conversation) or closing line (transfer, end). */
function channelVersions(n, rerender) {
  const list = channels();
  if (list.length < 2) {
    return h("p", { class: "hint" }, "This agent runs in one channel. Turn on another under Agent settings to give this step a version for it.");
  }
  const conversation = n.type === "conversation";
  return list.map((ch) => {
    const own = Boolean(n[ch]?.[conversation ? "instruction" : "say"]);
    const flip = () => {
      if (own) delete n[ch];
      else n[ch] = conversation ? { instruction: { ...n.instruction } } : { say: n.say || "" };
      changed(true);
      rerender();
    };
    const label = CHANNEL_LABELS[ch];
    const parts = [toggle(own, `Own ${label.toLowerCase()} version`,
      `Replaces the shared ${conversation ? "instruction" : "line"} in ${label.toLowerCase()} conversations`, flip)];
    if (own && conversation) {
      parts.push(choice(n[ch].instruction, "type", INSTRUCTION_TYPES, { label: `${label} instruction type`, redraw: true }));
      parts.push(area(n[ch].instruction, "text", { label: `${label} instruction`, rows: 4, redraw: true }));
    }
    if (own && !conversation) parts.push(area(n[ch], "say", { label: `${label} line`, rows: 2, redraw: true }));
    return h("div", { class: "subgroup" }, parts);
  });
}

function typeFields(n, rerender) {
  const out = [];
  if (n.type === "conversation") {
    out.push(choice(n.instruction, "type", INSTRUCTION_TYPES, { label: "Instruction", redraw: true, after: rerender }));
    out.push(area(n.instruction, "text", { label: n.instruction.type === "static_text" ? "Line" : "Prompt", rows: 6, redraw: true,
      hint: "{{variable}} is filled in. You can also edit it on the card." }));
  } else if (n.type === "function") {
    out.push(choice(n, "tool", state.flow.tools.map((t) => t.id), { label: "Function", blank: "(pick a function)", redraw: true }));
    out.push(area(n, "args", { label: "Arguments (JSON)", as: "json", rows: 4, hint: '"{{variable}}" is filled in from the conversation.' }));
    out.push(text(n, "speak_during", { label: "Say if it runs long (optional)", redraw: true,
      hint: `Said only if it is still running after ${setting("filler_after_ms")} ms (Agent settings).` }));
  } else if (n.type === "code") {
    out.push(area(n, "code", { label: "Code (Python): reads values, sets result", rows: 10, mono: true }));
    out.push(area(n, "response_variables", { label: "Response variables (JSON: variable to key in result)", as: "json", rows: 3, redraw: true }));
    out.push(text(n, "timeout_ms", { label: "Timeout (ms)", as: "num", fallback: 3000 }));
    out.push(text(n, "speak_during", { label: "Say while it runs (optional)", redraw: true }));
    out.push(h("p", { class: "hint" }, "Runs in its own process with a time limit. Not a security sandbox."));
  } else if (n.type === "extract") {
    out.push(h("p", { class: "hint" }, "Checks the variables on its card, which the conversation already took (no extra model call), then follows its equations."));
  } else if (terminal(n)) {
    if (n.type === "transfer") out.push(text(n, "destination", { label: "Destination (number, queue or team)", redraw: true }));
    out.push(choice(n, "say_type", [["line", "Fixed line (the model may reword it)"], ["prompt", "Prompt: an instruction"]],
      { label: "Closing line", fallback: "line", redraw: true }));
    out.push(area(n, "say", { label: n.say_type === "prompt" ? "Instruction" : "Line", rows: 3, redraw: true }));
  }
  return out;
}

export function renderNodeSettings(body, rerender) {
  const n = nodeById(state.selected.id);
  if (!n) { state.selected = null; return rerender(); }
  const info = NODE_INFO[n.type] || { label: n.type, icon: "message" };
  const parts = [
    heading(info.icon, info.label, deleteSelected),
    errorList(nodeErrors(n.id), `node ${n.id}: `),
    text(n, "name", { label: "Name", redraw: true }),
    idField(n, rerender),
    ...typeFields(n, rerender),
    toggle(state.flow.start_node_id === n.id, "Start node", "The conversation begins here",
      () => { state.flow.start_node_id = n.id; changed(true); rerender(); }),
    toggle(Boolean(n.global), "Global node", "Other steps can jump here without a transition",
      () => { n.global = n.global ? null : { condition: "" }; changed(true); rerender(); }),
  ];
  if (n.global) {
    parts.push(area(n.global, "condition", { label: "Jump here when", rows: 2, hint: "The model checks this every turn." }));
    if (n.type === "conversation") {
      parts.push(area(n.global, "go_back_when", { label: "Go back to where the conversation was when (optional)", rows: 2, as: "null" }));
    }
  }
  if (n.type === "conversation" || terminal(n)) {
    parts.push(h("h3", {}, "Channels"), channelVersions(n, rerender));
  }
  if (n.type === "conversation") {
    parts.push(h("h3", {}, "Components"), componentsEditor(n, rerender));
    parts.push(h("h3", {}, "Overrides"),
      toggle(Boolean(n.model), "Own model", "Use a different model in this step", () => {
        n.model = n.model ? null : setting("llm").model; changed(true); rerender();
      }));
    if (n.model) parts.push(text(n, "model", { label: "Model", as: "null", redraw: true }));
    parts.push(field("Knowledge bases (on top of the agent's)",
      checklist(state.flow.knowledge_bases.map((k) => k.id), n.knowledge_base_ids,
        (next) => { n.knowledge_base_ids = next; changed(false); rerender(); })));
  }
  add(body, parts);
}

export function renderEdgeSettings(body, rerender) {
  const sel = state.selected, n = nodeById(sel.node), e = n && edgeAt(n, sel.key);
  if (!e) { state.selected = null; return rerender(); }
  const targets = state.flow.nodes.filter((x) => x.id !== n.id).map((x) => [x.id, `${x.name || x.id} (${x.id})`]);
  const parts = [
    heading("split", `Transition from ${n.name || n.id}`, deleteSelected),
    choice(e, "to", targets, { label: "Goes to", blank: "(not connected: drag its dot, or pick)", redraw: true }),
    h("button", { type: "button", class: "small", onclick: () => select({ kind: "node", id: n.id }) }, "Back to the node"),
  ];
  if (sel.key === "else") parts.push(h("p", { class: "hint" }, "Taken when no other transition applies."));
  else if (sel.key === "failure") parts.push(h("p", { class: "hint" }, "Taken when the call fails (an error, a timeout, a server that is down), before any other transition. Not connected: a failure takes the transitions above, as if nothing came back."));
  else if (sel.key === "always") parts.push(h("p", { class: "hint" }, "Taken after every reply from the caller in this step."));
  else {
    const c = e.condition;
    const flip = (type) => {
      if (c.type === type) return;
      e.condition = type === "prompt" ? { type: "prompt", text: "" } : { type: "equation", match: "all", rules: [[varIds()[0] || "", "exists"]] };
      changed(true);
      rerender();
    };
    parts.push(h("div", { class: "field" }, h("span", { class: "label" }, "Condition"),
      h("div", { class: "seg", role: "group", "aria-label": "Condition type" },
        ["prompt", "equation"].map((t) => h("button", { type: "button", class: c.type === t ? "on" : "", "aria-pressed": c.type === t ? "true" : "false",
          onclick: () => flip(t) }, t === "prompt" ? "Prompt" : "Equation")))));
    if (c.type === "prompt") {
      parts.push(area(c, "text", { label: "When", rows: 3, redraw: true, hint: "The model decides, inside the reply it speaks." }));
    } else parts.push(...rulesEditor(c, rerender));
  }
  add(body, parts);
}

function rulesEditor(c, rerender) {
  const { operators, unary_operators: unary } = state.defaults;
  c.rules ||= [];
  const rows = (c.rules || []).map((r, i) => {
    const varSel = h("select", { "aria-label": `Rule ${i + 1} variable` }, varIds().map((v) => h("option", { value: v, selected: v === r[0] }, v)));
    const opSel = h("select", { "aria-label": `Rule ${i + 1} operator` }, operators.map((o) => h("option", { value: o, selected: o === r[1] }, o.replace("_", " "))));
    const val = h("input", { value: r[2] ?? "", disabled: unary.includes(r[1]), "aria-label": `Rule ${i + 1} value` });
    varSel.addEventListener("change", () => { r[0] = varSel.value; changed(true); });
    opSel.addEventListener("change", () => {
      r[1] = opSel.value;
      if (unary.includes(r[1])) r.length = 2; else if (r.length < 3) r.push("");
      changed(true);
      rerender();
    });
    val.addEventListener("input", () => { r[2] = val.value; changed(true); });
    return h("div", { class: "rule" }, varSel, opSel, val,
      h("button", { type: "button", class: "ghost icon-only", "aria-label": `Remove rule ${i + 1}`,
        onclick: () => { c.rules.splice(i, 1); changed(true); rerender(); } }, icon("x")));
  });
  return [
    choice(c, "match", [["all", "All rules hold"], ["any", "Any rule holds"]], { label: "Rules", fallback: "all", redraw: true,
      hint: "Checked by code on settled values; no model involved." }),
    h("div", { class: "rules" }, rows),
    h("button", { type: "button", class: "small", onclick: () => { c.rules.push([varIds()[0] || "", "exists"]); changed(true); rerender(); } },
      icon("plus"), "Add a rule"),
  ];
}
