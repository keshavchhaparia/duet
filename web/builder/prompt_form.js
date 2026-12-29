// The editor of a prompt agent: one form in the middle of the page, where a flow has its canvas. What the agent
// says first and its prompt are always open, since many agents need nothing else; the rest folds away below. The
// lists and settings are the ones the flow's panel uses (global_panel.js). Problems the server finds are shown in
// the part they are about, as well as behind the button in the top bar.
import { turnIntoFlow } from "./assistant_panel.js";
import { $, $$, fill, h, icon } from "./dom.js";
import { area, choice, optionList, section, text } from "./fields.js";
import { channelField, chatStyleField, libraryPicker, listEditor, modelFields, voiceField, voiceStyleField } from "./global_panel.js";
import { markToolProblems, toolList } from "./prompt_tools.js";
import { HELPER, channels, state } from "./state.js";

const ENDINGS = {
  key: "endings", title: "Endings", make: () => ({ id: "", type: "end", when: "", say: "" }),
  hint: "How a conversation can finish. The agent picks the one that fits, and its last line is said word for word.",
  fields: (e, rerender) => [
    choice(e, "type", [["end", "Ends the conversation"], ["transfer", "Passes them to a person"]], { label: "What happens", fallback: "end", after: rerender }),
    text(e, "when", { label: "When", placeholder: "they have what they need" }),
    area(e, "say", { label: "The last thing it says", rows: 2 }),
    e.type === "transfer" ? text(e, "destination", { label: "Where to", placeholder: "A phone number or a team" }) : null,
  ],
};
const DETAILS = {
  key: "details", title: "What to write down", make: () => ({ id: "", description: "", type: "text" }),
  hint: "Things worth keeping from the conversation, such as a name or an order number. Tests can check them.",
  fields: (d, rerender) => [
    area(d, "description", { label: "What it is", rows: 2 }),
    choice(d, "type", state.defaults.variable_types, { label: "Type", fallback: "text", after: rerender }),
    d.type === "enum" ? optionList(d, "options", { label: "Choices", hint: "Press Enter after each one." }) : null,
  ],
};

// Which part of the form a problem belongs to, by how the server's sentence starts (prompt_config.py, and the
// flow's own checks in flow_config.py for what both kinds have).
const PARTS = [["prompt", /^Write a prompt/], ["tools", /^tool /i], ["endings", /^ending /i], ["details", /^(detail|variable) /i],
  ["tests", /^test /i], ["knowledge", /^knowledge/i]];
export const partOf = (error) => PARTS.find(([, starts]) => starts.test(error))?.[0] || "";

const problems = (part) => h("ul", { class: "form-problems", role: "status", dataset: { part } });

/** Show each problem in its part, without touching the fields (someone may be typing in one). */
export function markFormProblems() {
  for (const el of $$("#form .form-problems")) {
    fill(el, state.errors.filter((e) => partOf(e) === el.dataset.part).map((e) => h("li", {}, e)));
  }
  markToolProblems();
}

function flowOffer() {
  const out = h("p", { class: "field-error", role: "alert" });
  const go = async () => { out.textContent = await turnIntoFlow(); };
  return h("div", { class: "form-offer" },
    h("div", { class: "grow" }, h("h2", {}, "When a prompt is not enough"),
      h("p", { class: "hint" }, "A flow keeps to its steps in order, and can require a clear yes before anything happens. "
        + `${HELPER} can build one from this agent. It becomes a new agent, and this one stays as it is.`), out),
    h("button", { type: "button", onclick: go }, icon("split"), "Turn into a flow"));
}

export function renderPromptForm() {
  const root = $("#form"), agent = state.flow, open = state.openSections, scroll = root.scrollTop;
  const again = () => renderPromptForm();
  const part = (key, title, ...body) => section(key, title, agent[{ knowledge: "knowledge_bases" }[key] || key].length, open, problems(key), ...body);
  fill(root, h("div", { class: "form-inner" },
    area(agent, "first_message", { label: "What it says first", rows: 2, placeholder: "Hi, how can I help?",
      hint: "Said word for word. Leave it empty and the agent waits for the person to speak." }),
    area(agent, "prompt", { label: "Prompt", rows: 14, placeholder: "You are the front desk of a small bicycle shop. Be warm and brief...",
      hint: "Who the agent is, what it helps with, and what it must never do. Write it as you would explain the job to a new colleague." }),
    problems("prompt"),
    h("div", { class: "form-parts" },
      part("tools", "Tools", toolList(again)),
      part("knowledge", "Documents", libraryPicker(again), listEditor("knowledge", again)),
      part("endings", "Endings", listEditor(ENDINGS, again)),
      part("details", "What to write down", listEditor(DETAILS, again)),
      part("tests", "Tests", listEditor("tests", again)),
      section("voice", "Voice, chat and model", null, open, channelField(again), modelFields(),
        channels().includes("voice") ? [voiceField(), voiceStyleField()] : null,
        channels().includes("chat") ? chatStyleField() : null)),
    flowOffer()));
  root.scrollTop = scroll;
  markFormProblems();
}
