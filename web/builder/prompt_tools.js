// A prompt agent's tools, in its form: one closed row each, saying what the tool is for and whether it asks first. A row opens on a click; a new tool, or one that just got a problem, starts open.
// What most tools never need is folded away once more, under "More settings".
import { $$, fill, h } from "./dom.js";
import { pairs, section } from "./fields.js";
import { TOOL_FIELDS, keyOf, listEditor, moreSettings } from "./global_panel.js";
import { state } from "./state.js";

const open = new Set();         // the rows that are open, across redraws
const troubled = new Set();     // the tools that had a problem when last checked: a row opens by itself only once

/** The problems, as the server words them, that are about the tool at ``i``. It calls one without an id by its number. */
export function toolProblems(tools, i, errors) {
  const names = tools[i].id ? [tools[i].id] : [String(i + 1), "(no id)"];
  return errors.filter((e) => names.includes(/^tool (.+?): /i.exec(e)?.[1]));
}
const inMoreSettings = (error) => /response_variables|mock/.test(error);

function summary(tool, troubles) {
  const chip = (label, cls = "") => h("span", { class: `chip ${cls}` }, label);
  return [h("b", {}, tool.id?.replace(/_/g, " ") || "New tool"),
    troubles ? chip("Needs fixing", "bad") : null, tool.ask_first ? chip("Asks first") : null, tool.changes && !tool.ask_first ? chip("Changes something") : null,
    tool.description ? h("span", { class: "hint" }, tool.description) : null];
}

function row(tool, head, body) {
  const about = h("span", { class: "tool-about" }, summary(tool, troubled.has(keyOf(tool))));
  const el = section(keyOf(tool), about, null, open, head, body);
  el.classList.add("tool-row");
  el.addEventListener("input", () => fill(about, summary(tool, troubled.has(keyOf(tool)))));
  return el;
}

const TOOLS = {
  key: "tools", title: "Tool", row,
  hint: "Web addresses the agent can call to look something up or get something done. It decides when, from each one's description.",
  make: () => {
    const tool = { id: "", description: "", url: "", method: "POST", parameters: {}, response_variables: {}, timeout_ms: 5000 };
    open.add(keyOf(tool));
    return tool;
  },
  fields: (t, rerender) => [
    TOOL_FIELDS.description(t), TOOL_FIELDS.url(t),
    pairs(t, "parameters", { label: "What to send", names: "Name", values: "What it is, such as \"the day they asked for\"",
      hint: "The agent fills these in from the conversation. Write \"optional\" in the description of one it may leave out." }),
    TOOL_FIELDS.asksFirst(t, rerender),
    moreSettings(t,
      TOOL_FIELDS.method(t),
      pairs(t, "headers", { label: "Headers (optional)", names: "Name", values: "Value", hint: "Sent with every call, such as a key the address asks for." }),
      TOOL_FIELDS.timeout(t), TOOL_FIELDS.changes(t),
      pairs(t, "response_variables", { label: "What to keep from its reply (optional)", names: "Name", values: "Where it is in the reply",
        hint: 'For example "account.found", or "0.name" for the first of a list. The agent reads the whole reply either way.' }),
      TOOL_FIELDS.mock(t), TOOL_FIELDS.tester(t)),
  ],
};

export const toolList = (rerender) => listEditor(TOOLS, rerender);

/** Mark the rows with a problem, and open one that has just got it, without touching the fields. */
export function markToolProblems() {
  const unfold = (el) => { const head = el.querySelector(".acc-head"); if (head.getAttribute("aria-expanded") === "false") head.click(); };
  $$("#form .tool-row").forEach((el, i) => {
    const tool = state.flow.tools[i], key = keyOf(tool), found = toolProblems(state.flow.tools, i, state.errors);
    if (found.length && !troubled.has(key)) {
      unfold(el);
      if (found.some(inMoreSettings)) unfold(el.querySelector(".acc"));
    }
    found.length ? troubled.add(key) : troubled.delete(key);
    fill(el.querySelector(".tool-about"), summary(tool, found.length));
  });
}
