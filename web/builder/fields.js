// Form controls bound to a path in an object: typing writes the value straight into the flow.
//
//   text(obj, "llm.model", { label, hint, as: "num" | "csv" | "null" | "json", redraw, after })
//
// as: num -> a number (blank -> null), csv -> a list, null -> blank becomes null, json -> parsed (an
// invalid draft is marked and not written), jsonOrNull -> the same, blank meaning "none". redraw: the canvas shows this value. after: called after
// the write (for a field that changes which other fields show).
import { h, icon, nextId } from "./dom.js";
import { changed } from "./edit.js";
import { getPath, setPath } from "./state.js";

function shown(value, as) {
  if (as === "csv") return (value || []).join(", ");
  if (as === "json") return JSON.stringify(value ?? {}, null, 2);
  if (as === "jsonOrNull") return value == null ? "" : JSON.stringify(value, null, 2);
  return value ?? "";
}

function parsed(el, as) {
  const v = el.value;
  if (as === "num") return v.trim() === "" ? null : Number(v);
  if (as === "csv") return v.split(",").map((x) => x.trim()).filter(Boolean);
  if (as === "null") return v.trim() === "" ? null : v;
  if (as === "json") return JSON.parse(v || "{}");
  if (as === "jsonOrNull") return v.trim() === "" ? null : JSON.parse(v);
  return v;
}

function bind(el, obj, path, opts, event = "input") {
  el.addEventListener(event, () => {
    let value;
    try {
      value = parsed(el, opts.as);
      el.removeAttribute("aria-invalid");
    } catch {
      el.setAttribute("aria-invalid", "true");
      return;
    }
    setPath(obj, path, value);
    changed(Boolean(opts.redraw));
    opts.after?.(value);
  });
  return el;
}

/** A label above a control, with an optional hint under it. */
export function field(label, control, hint) {
  if (label) control.id ||= nextId();
  return h("div", { class: "field" },
    label ? h("label", { for: control.id }, label) : null,
    control,
    hint ? h("p", { class: "hint" }, hint) : null);
}

const isCode = (opts) => opts.mono || opts.as === "json" || opts.as === "jsonOrNull";
const current = (obj, path, opts) => getPath(obj, path) ?? opts.fallback;

export function text(obj, path, opts = {}) {
  const el = h("input", { type: opts.as === "num" ? "number" : "text", value: shown(current(obj, path, opts), opts.as),
    placeholder: opts.placeholder, class: opts.mono ? "mono" : null, disabled: opts.disabled, "aria-label": opts.label ? null : opts.aria });
  return field(opts.label, bind(el, obj, path, opts), opts.hint);
}

export function area(obj, path, opts = {}) {
  const el = h("textarea", { rows: opts.rows || 3, placeholder: opts.placeholder, spellcheck: isCode(opts) ? "false" : null,
    class: isCode(opts) ? "mono" : null, "aria-label": opts.label ? null : opts.aria });
  el.value = shown(current(obj, path, opts), opts.as);
  return field(opts.label, bind(el, obj, path, opts), opts.hint);
}

/** choices: [value] or [[value, label]]. blank: a first option meaning "not set" (written as ""). */
export function choice(obj, path, choices, opts = {}) {
  const cur = current(obj, path, opts) ?? "";
  const el = h("select", { "aria-label": opts.label ? null : opts.aria, disabled: opts.disabled },
    opts.blank !== undefined ? h("option", { value: "" }, opts.blank) : null,
    choices.map((c) => {
      const [value, label] = Array.isArray(c) ? c : [c, c];
      return h("option", { value, selected: value === cur }, label);
    }));
  if (cur && !choices.some((c) => (Array.isArray(c) ? c[0] : c) === cur)) {
    el.prepend(h("option", { value: cur, selected: true }, `${cur} (unknown)`));
  }
  return field(opts.label, bind(el, obj, path, opts, "change"), opts.hint);
}

export function check(obj, path, label, opts = {}) {
  const el = h("input", { type: "checkbox", checked: Boolean(current(obj, path, opts)), id: nextId() });
  el.addEventListener("change", () => {
    setPath(obj, path, el.checked);
    changed(Boolean(opts.redraw));
    opts.after?.(el.checked);
  });
  return h("div", { class: "check" }, el, h("label", { for: el.id }, label),
    opts.hint ? h("p", { class: "hint" }, opts.hint) : null);
}

/** A labelled on/off switch (a button with aria-pressed), for choices that change what else shows. */
export function toggle(on, title, sub, onToggle, opts = {}) {
  return h("button", { type: "button", class: `toggle ${on ? "on" : ""}`, "aria-pressed": on ? "true" : "false",
    disabled: opts.disabled, onclick: onToggle },
    h("span", { class: "sw", "aria-hidden": "true" }),
    h("span", { class: "t" }, h("b", {}, title), sub ? h("span", {}, sub) : null));
}

/** A ticked list of ids: ``chosen`` is edited in place. */
export function checklist(list, chosen, onChange, empty = "None defined yet.") {
  if (!list.length) return h("p", { class: "hint" }, empty);
  return h("div", { class: "checklist" }, list.map((id) => {
    const el = h("input", { type: "checkbox", checked: chosen.includes(id), id: nextId() });
    el.addEventListener("change", () => {
      const next = list.filter((x) => (x === id ? el.checked : chosen.includes(x)));
      onChange(next);
    });
    return h("div", { class: "check" }, el, h("label", { for: el.id, class: "mono" }, id));
  }));
}

/** A small icon-only button with a visible-on-focus label for screen readers. */
export function iconButton(name, label, onclick, cls = "ghost icon-only") {
  return h("button", { type: "button", class: cls, title: label, "aria-label": label, onclick }, icon(name));
}

/** A collapsible section of the settings panel, remembered across redraws. */
export function section(key, title, count, openSet, ...body) {
  const open = openSet.has(key);
  const id = `sec-${key}`;
  const head = h("button", { type: "button", class: "acc-head", "aria-expanded": open ? "true" : "false", "aria-controls": id,
    onclick: () => {
      const now = !openSet.has(key);
      now ? openSet.add(key) : openSet.delete(key);
      head.setAttribute("aria-expanded", now ? "true" : "false");
      wrap.classList.toggle("open", now);
    } }, h("span", {}, title), count !== null && count !== undefined ? h("span", { class: "count" }, String(count)) : null,
    icon("chevron", "icon cv"));
  const wrap = h("section", { class: `acc ${open ? "open" : ""}` }, head, h("div", { class: "acc-body", id }, body));
  return wrap;
}


/** A list of short choices (an enum's options, a component's buttons): one chip each, removable, and a box
 * that adds one on Enter, or several when what is typed or pasted has commas. Redraws itself in place. */
export function optionList(obj, key, opts = {}) {
  const wrap = h("div", { class: "option-list" });
  const draw = () => {
    const list = Array.isArray(obj[key]) ? obj[key] : [];
    const set = (next) => { obj[key] = next; changed(); draw(); };
    const input = h("input", { type: "text", placeholder: list.length ? "Add another" : "Add an option", "aria-label": `Add to ${opts.label || "the list"}` });
    const add = () => {
      const fresh = input.value.split(",").map((x) => x.trim()).filter((x) => x && !list.includes(x));
      if (fresh.length) set([...list, ...fresh]);
      input.value = "";
      wrap.querySelector("input")?.focus();
    };
    input.addEventListener("keydown", (ev) => { if (ev.key === "Enter") { ev.preventDefault(); add(); } });
    input.addEventListener("input", () => { if (input.value.includes(",")) add(); });
    input.addEventListener("blur", () => { if (input.value.trim()) add(); });
    wrap.replaceChildren(
      h("div", { class: "option-chips" }, list.map((o, i) => h("span", { class: "chip option" }, o,
        h("button", { type: "button", class: "ghost icon-only", title: `Remove ${o}`, "aria-label": `Remove ${o}`,
          onclick: () => set(list.filter((_, j) => j !== i)) }, icon("x"))))),
      input);
  };
  draw();
  return field(opts.label, wrap, opts.hint);
}

/** An object of short texts (a name and what it means) as rows of two boxes, for people who don't write JSON.
 * Redraws itself in place. A row counts once it has a name; the rows keep their order. */
export function pairs(obj, key, opts = {}) {
  const wrap = h("div", { class: "pairs" });
  const rows = Object.entries(obj[key] || {});
  const write = () => { obj[key] = Object.fromEntries(rows.filter(([name]) => name.trim()).map(([name, v]) => [name.trim(), v])); changed(); };
  const draw = () => {
    const box = (i, col, label) => h("input", { type: "text", value: rows[i][col], placeholder: label, class: col ? null : "mono",
      "aria-label": `${col ? "Description" : "Name"}, row ${i + 1}`, oninput: (ev) => { rows[i][col] = ev.target.value; write(); } });
    const add = () => { rows.push(["", ""]); draw(); [...wrap.querySelectorAll(".pair")].at(-1).querySelector("input").focus(); };
    wrap.replaceChildren(...rows.map((row, i) => h("div", { class: "pair" }, box(i, 0, opts.names), box(i, 1, opts.values),
      iconButton("x", `Remove ${row[0] || "this row"}`, () => { rows.splice(i, 1); write(); draw(); }))),
    h("button", { type: "button", class: "small", onclick: add }, icon("plus"), "Add a row"));
  };
  draw();
  return h("div", { class: "field", role: "group", "aria-label": opts.label }, h("span", { class: "label" }, opts.label), wrap,
    opts.hint ? h("p", { class: "hint" }, opts.hint) : null);
}
