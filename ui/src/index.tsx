/*! web/vendor/duet-ui.js: Duet's chat components, built from ui/ (React, Tailwind, lucide icons).
    Licenses of the bundled packages are at the end of the file; versions and the rebuild command are in
    ui/README.md. */

// One component per host element, drawn in the element's own shadow root so the page's styles and these
// never meet. web/flows-components.js is the only caller:
//
//   draw(host, view, {submit, busy})   draws or redraws; view is an activity's content.view
//   forget(host)                        unmounts
//
// submit(values) is called with {variable: value}; the page turns it into the A2UI action it sends back.

import * as React from "react";
import { createRoot, type Root } from "react-dom/client";
import css from "../dist/styles.css";
import { Choices } from "./components/choices";
import { DatePick } from "./components/date";
import { Form } from "./components/form";
import { InfoCard, LinkCard } from "./components/show";
import type { Props, Values, View } from "./types";

const KINDS: Record<View["kind"], (p: Props) => React.ReactNode> = {
  buttons: Choices,
  date: DatePick,
  form: Form,
  card: InfoCard,
  link: LinkCard,
};

function Frame({ view, submit, busy }: Props) {
  const Kind = KINDS[view.kind];
  if (!Kind) return null;
  if (view.closed) {
    // the conversation moved on: still readable, no longer usable
    return (
      <div className="space-y-1 opacity-55 grayscale-[.4]" inert>
        <Kind view={view} submit={() => {}} busy />
        <p className="text-xs text-muted-foreground">No longer needed</p>
      </div>
    );
  }
  return (
    <div className={busy ? "pointer-events-none opacity-60 transition-opacity" : "transition-opacity"} aria-busy={busy}>
      <Kind view={view} submit={submit} busy={busy} />
    </div>
  );
}

let sheet: CSSStyleSheet | null = null;
const roots = new WeakMap<HTMLElement, Root>();

export function draw(host: HTMLElement, view: View, { submit, busy = false }: { submit: (v: Values) => void; busy?: boolean }) {
  let root = roots.get(host);
  if (!root) {
    const shadow = host.shadowRoot ?? host.attachShadow({ mode: "open" });
    sheet ??= (() => { const s = new CSSStyleSheet(); s.replaceSync(css); return s; })();
    shadow.adoptedStyleSheets = [sheet];
    root = createRoot(shadow);
    roots.set(host, root);
  }
  // keyed by what it shows, so an answered or reopened component starts from clean state
  root.render(<Frame key={`${view.surface}:${Boolean(view.chosen)}:${view.closed}`} view={view} submit={submit} busy={busy} />);
}

export function forget(host: HTMLElement) {
  roots.get(host)?.unmount();
  roots.delete(host);
}
