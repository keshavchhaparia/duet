// "Save as test": a conversation that is over (a call or chat just had in Talk, or a saved one in Calls) becomes a draft
// test case. What the person should know is asked in one place: what should have happened, and which set it goes into.
import { h, icon } from "./dom.js";
import { emit, state } from "./state.js";
import { tests } from "./tests_panel.js";
import { reviewPlayed } from "./tests_sets.js";

/** What the form holds while it is filled in. */
export const blankTest = () => ({ note: "", into: "", drafting: false });

/** ``form``: a ``blankTest``, kept by whoever shows this. ``other``: a second button, or null. */
export function testForm(form, onSave, other = null) {
  return [
    h("p", { class: "hint" }, "Save it as a test so every run replays it. If the agent got something wrong, say what should have happened."),
    h("textarea", { rows: 2, placeholder: "What should have happened? (optional)", "aria-label": "What should have happened",
      oninput: (ev) => { form.note = ev.target.value; } }, form.note),
    h("div", { class: "row" },
      h("select", { "aria-label": "Save into", onchange: (ev) => { form.into = ev.target.value; } },
        h("option", { value: "" }, "into a new set"),
        tests.sets.filter((s) => s.kind !== "imported").map((s) => h("option", { value: s.id, selected: form.into === s.id }, `into ${s.name}`))),
      h("span", { class: "grow" }), other,
      h("button", { type: "button", class: "primary", disabled: form.drafting, onclick: onSave },
        icon("sparkles"), form.drafting ? "Writing the test..." : "Save as test")),
  ];
}

/** Open the Tests drawer on the draft, to review and keep it. */
export function reviewDraft(draft, into) {
  reviewPlayed(draft, into, () => emit("panel"));
  state.mode = "sim";
  emit("rail");
  emit("panel");
}
