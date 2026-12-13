// A small pop-up menu under a button: items are [label, action] or "-" for a separator.
// Arrow keys move through it, Escape closes it and gives focus back to the button.
import { $$, h } from "./dom.js";

let open = null;

export function closeMenu() {
  if (!open) return;
  open.el.remove();
  window.removeEventListener("mousedown", onOutside, true);
  open.anchor?.focus({ preventScroll: true });
  open = null;
}

function onOutside(ev) {
  if (open && !open.el.contains(ev.target)) closeMenu();
}

export function openMenu(anchor, items, emptyText = "Nothing to add") {
  closeMenu();
  const r = anchor.getBoundingClientRect();
  const buttons = items.map((it) => it === "-" ? h("div", { class: "sep", role: "separator" })
    : h("button", { type: "button", role: "menuitem", onclick: () => { closeMenu(); it[1](); } }, it[0]));
  const el = h("div", { class: "menu", role: "menu", style: { left: `${r.left}px`, top: `${r.bottom + 4}px` } },
    buttons.length ? buttons : h("p", { class: "hint" }, emptyText));
  el.addEventListener("keydown", (ev) => {
    const list = $$("button", el), i = list.indexOf(document.activeElement);
    if (ev.key === "ArrowDown") { ev.preventDefault(); list[(i + 1) % list.length]?.focus(); }
    if (ev.key === "ArrowUp") { ev.preventDefault(); list[(i - 1 + list.length) % list.length]?.focus(); }
    if (ev.key === "Escape") { ev.preventDefault(); closeMenu(); }
  });
  document.body.append(el);
  open = { el, anchor };
  el.querySelector("button")?.focus({ preventScroll: true });
  setTimeout(() => window.addEventListener("mousedown", onOutside, true), 0);
}
