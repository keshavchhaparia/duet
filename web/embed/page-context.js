// What the person sees on the page, read from its accessibility tree, made safe to send and small enough
// for a prompt. Used by duet-embed.js; nothing leaves the browser that has not been through here.
//
//   capture(doc, budget)  -> PAGE   the page now: route, title, headings, an open dialog, visible errors and
//                                   the things a person can use (links, buttons, fields, tabs), each with a
//                                   ref the agent can point at (written on the element as data-duet-ref)
//   redact(text)                    emails and long numbers out of visible text
//   trim(page, budget)              drop elements until the page fits the token budget
//
// PAGE and the redaction and trimming rules are the server's too (duet/flows/page.py), which checks it all
// again; keep the two in step (tests/test_flows_page.py runs both on the same cases).
//
// Privacy: field values are never read, only whether a field is filled. Text inside an element marked
// data-duet-private (a user menu, a members table) is replaced by "(private)". Emails and long numbers
// are removed from every piece of text. Short page text (paragraphs, status lines) is read only from the
// main region or an open dialog, never the header, navigation or a sidebar: a name in running text cannot
// be caught by a pattern, so a site marks such places data-duet-private.

export const CHARS_PER_TOKEN = 4;
export const MAX_TEXT = 80;
export const MAX_HEADINGS = 8;
export const MAX_ERRORS = 5;
export const MAX_TEXTS = 8;
export const MAX_ELEMENTS = 200;
export const REF_ATTR = "data-duet-ref";
export const PRIVATE_ATTR = "data-duet-private";
export const PRIVATE = "(private)";
// Trimming drops elements from the end of the least useful region first: an open dialog is what the
// person is doing now, and the navigation is how the agent finds its way to anything not on this page.
export const KEEP_ORDER = ["dialog", "nav", "main", "header", "aside", "page"];

const EMAIL = /[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/gi;
const NUMBER = /\+?\d[\d\s().-]{5,}\d/g; // phone, card, account and other long numbers

export function redact(text) {
  const out = String(text ?? "").replace(EMAIL, "[email]").replace(NUMBER, "[number]");
  return out.split(/\s+/).filter(Boolean).join(" ").slice(0, MAX_TEXT);
}

export function estimateTokens(page) {
  return Math.floor(JSON.stringify(page).length / CHARS_PER_TOKEN);
}

export function trim(page, budget) {
  const out = { ...page, elements: [...page.elements] };
  const rank = Object.fromEntries(KEEP_ORDER.map((w, i) => [w, i]));
  while (out.elements.length && estimateTokens(out) > budget) {
    let worst = 0;
    out.elements.forEach((e, i) => {
      const w = out.elements[worst];
      if (rank[e.where] > rank[w.where] || (rank[e.where] === rank[w.where] && i > worst)) worst = i;
    });
    out.elements.splice(worst, 1);
    out.omitted += 1;
  }
  return out;
}

// ---- reading the DOM ------------------------------------------------------------------------------

const USABLE = [
  "a[href]", "button", "input:not([type=hidden])", "select", "textarea", "summary",
  ...["button", "link", "tab", "menuitem", "checkbox", "radio", "switch", "combobox", "textbox", "searchbox",
      "option", "slider", "spinbutton"].map((r) => `[role=${r}]`),
].join(",");
const INPUT_ROLES = { checkbox: "checkbox", radio: "radio", range: "slider", number: "spinbutton", search: "searchbox",
  submit: "button", button: "button", reset: "button", image: "button" };
const TEXT_ROLES = ["textbox", "searchbox", "spinbutton"];
const REGIONS = [
  ["dialog", "dialog,[role=dialog],[role=alertdialog]"], ["nav", "nav,[role=navigation]"],
  ["header", "header,[role=banner]"], ["aside", "aside,[role=complementary]"], ["main", "main,[role=main]"],
];

function visible(el) {
  if (el.closest("[hidden],[inert],[aria-hidden=true]")) return false;
  if (!el.getClientRects().length) return false;
  const style = getComputedStyle(el);
  return style.visibility !== "hidden" && style.display !== "none";
}

function roleOf(el) {
  const explicit = el.getAttribute("role");
  if (explicit) return explicit;
  const tag = el.tagName.toLowerCase();
  if (tag === "a") return "link";
  if (tag === "button" || tag === "summary") return "button";
  if (tag === "select") return el.multiple ? "listbox" : "combobox";
  if (tag === "textarea") return "textbox";
  if (tag === "input") return INPUT_ROLES[(el.type || "text").toLowerCase()] || "textbox";
  return "";
}

// A label's own words, without the text of the controls inside it (a select's options, a field's value).
function ownText(node) {
  let out = "";
  for (const child of node.childNodes) {
    if (child.nodeType === Node.TEXT_NODE) out += " " + child.textContent;
    else if (child.nodeType === Node.ELEMENT_NODE && !child.matches("input,select,textarea,option")) out += " " + ownText(child);
  }
  return out.trim();
}

function byIds(doc, ids) {
  return ids.split(/\s+/).map((id) => doc.getElementById(id)).filter(Boolean).map(ownText).join(" ");
}

function nameOf(el, doc) {
  if (el.closest(`[${PRIVATE_ATTR}]`)) return PRIVATE;
  const labelledby = el.getAttribute("aria-labelledby");
  const fromLabel = () => {
    if (!el.labels || !el.labels.length) return "";
    return [...el.labels].map(ownText).join(" ");
  };
  const name = (labelledby && byIds(doc, labelledby)) || el.getAttribute("aria-label") || fromLabel()
    || el.getAttribute("placeholder") || el.getAttribute("title") || el.querySelector?.("img[alt]")?.alt
    || (["input", "select", "textarea"].includes(el.tagName.toLowerCase()) ? "" : el.innerText || el.textContent);
  return redact(name);
}

function regionOf(el) {
  for (const [where, selector] of REGIONS) if (el.closest(selector)) return where;
  return "page";
}

function stateOf(el, role) {
  const a = (name) => el.getAttribute(name);
  const state = [];
  if (a("aria-current") && a("aria-current") !== "false") state.push("current");
  if (a("aria-selected") === "true") state.push("selected");
  if (el.disabled || a("aria-disabled") === "true") state.push("disabled");
  if (el.required || a("aria-required") === "true") state.push("required");
  if (a("aria-invalid") === "true") state.push("invalid");
  if (TEXT_ROLES.includes(role) && "value" in el) state.push(el.value ? "filled" : "empty");
  if (el.checked || a("aria-checked") === "true") state.push("checked");
  if (a("aria-expanded") === "true") state.push("expanded");
  if (a("aria-expanded") === "false") state.push("collapsed");
  return state;
}

let lastRef = 0;
function refOf(el, doc) {
  if (!lastRef) {  // carry on after refs already on the page (a reloaded embed keeps them stable)
    for (const n of doc.querySelectorAll(`[${REF_ATTR}]`)) lastRef = Math.max(lastRef, +n.getAttribute(REF_ATTR).slice(1) || 0);
  }
  if (!el.hasAttribute(REF_ATTR)) el.setAttribute(REF_ATTR, `e${++lastRef}`);
  return el.getAttribute(REF_ATTR);
}

function openDialog(doc) {
  const dialogs = [...doc.querySelectorAll("dialog[open],[role=dialog],[role=alertdialog]")].filter(visible);
  return dialogs[dialogs.length - 1] || null;
}

function dialogName(dialog, doc) {
  if (!dialog) return "";
  const labelledby = dialog.getAttribute("aria-labelledby");
  return redact((labelledby && byIds(doc, labelledby)) || dialog.getAttribute("aria-label")
    || dialog.querySelector("h1,h2,h3")?.textContent || "dialog");
}

// What is wrong with a field, from the browser's validity flags. Never the browser's own message: it can
// quote what was typed ("'sam' is missing an '@'").
const PROBLEMS = [
  ["valueMissing", "is required"], ["typeMismatch", "is not a valid {type}"], ["badInput", "is not a valid {type}"],
  ["patternMismatch", "is not in the format asked for"], ["tooShort", "is too short"], ["tooLong", "is too long"],
  ["rangeUnderflow", "is below the minimum"], ["rangeOverflow", "is above the maximum"],
  ["stepMismatch", "is not an allowed value"], ["customError", "is not accepted"],
];

// Fields the person has used and the browser finds invalid: the browser shows its message as a bubble
// outside the DOM. :user-invalid waits for the person to have edited the field or tried to submit, so a
// fresh empty form shows no errors.
function invalidFields(scope, doc) {
  const out = [];
  for (const el of scope.querySelectorAll("input,select,textarea")) {
    let used = false;
    try { used = el.matches(":user-invalid"); } catch { used = false; }  // older browsers: no such pseudo-class
    const problem = used && visible(el) && PROBLEMS.find(([flag]) => el.validity[flag]);
    if (problem) out.push({ el, message: `${nameOf(el, doc)} ${problem[1].replace("{type}", el.type || "value")}` });
  }
  return out;
}

function shownText(scope) {
  const nodes = [...scope.querySelectorAll("p,[role=status],[aria-live=polite]")]
    .filter((n) => ["main", "dialog", "page"].includes(regionOf(n)) && !n.closest("[data-duet-embed]"));
  return texts(nodes, MAX_TEXTS);
}

function texts(nodes, limit) {
  const out = [];
  for (const n of nodes) {
    if (out.length >= limit) break;
    if (!visible(n)) continue;
    const t = n.closest(`[${PRIVATE_ATTR}]`) ? "" : redact(n.innerText || n.textContent);
    if (t && !out.includes(t)) out.push(t);
  }
  return out;
}

// Most of the page drawn as pictures (a canvas app, a screenshot of a UI): the element list may miss what
// the person sees. Version 1 only says so; a screenshot to a vision model is the planned fallback.
function drawnAsPictures(doc, elementCount) {
  const view = innerWidth * innerHeight || 1;
  let area = 0;
  for (const el of doc.querySelectorAll("canvas,img,svg,video")) {
    const r = el.getBoundingClientRect();
    area += Math.max(0, Math.min(r.right, innerWidth) - Math.max(r.left, 0)) * Math.max(0, Math.min(r.bottom, innerHeight) - Math.max(r.top, 0));
  }
  return area / view > 0.6 && elementCount < 5;
}

export function capture(doc = document, budget = 1200) {
  const dialog = openDialog(doc);
  // A modal dialog blocks the page behind it: what is there is not usable now.
  const modal = dialog && (dialog.matches("dialog:modal") || dialog.getAttribute("aria-modal") === "true");
  const scope = modal ? dialog : doc;
  const elements = [];
  for (const el of scope.querySelectorAll(USABLE)) {
    if (elements.length >= MAX_ELEMENTS) break;
    if (el.closest("[data-duet-embed]") || !visible(el)) continue;
    const role = roleOf(el);
    elements.push({ ref: refOf(el, doc), role, name: nameOf(el, doc), where: regionOf(el), state: stateOf(el, role) });
  }
  const native = invalidFields(scope, doc);
  for (const { el } of native) {
    const e = elements.find((x) => x.ref === el.getAttribute(REF_ATTR));
    if (e && !e.state.includes("invalid")) e.state.push("invalid");
  }
  const invalid = [...doc.querySelectorAll("[aria-invalid=true]")].flatMap((el) =>
    ["aria-errormessage", "aria-describedby"].map((a) => el.getAttribute(a)).filter(Boolean)
      .flatMap((ids) => ids.split(/\s+/).map((id) => doc.getElementById(id)).filter(Boolean)));
  const page = {
    path: redact(location.pathname) || "/",
    title: redact(doc.title),
    headings: texts((dialog || doc).querySelectorAll("h1,h2,h3,[role=heading]"), MAX_HEADINGS),
    dialog: dialogName(dialog, doc),
    errors: [...texts([...doc.querySelectorAll("[role=alert]"), ...invalid], MAX_ERRORS),
      ...native.map((f) => redact(f.message))].slice(0, MAX_ERRORS),
    text: shownText(dialog || doc.querySelector("main,[role=main]") || doc.body),
    elements,
    omitted: 0,
    visual: drawnAsPictures(doc, elements.length),
  };
  return trim(page, budget);
}
