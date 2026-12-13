// A form: every field the step needs at once, one Send. Choices are segmented buttons (a few) or a
// select (many); the rest are typed. Every field is required, as the server checks.
import * as React from "react";
import { Check, ChevronDown } from "lucide-react";
import { cn } from "../lib";
import { Button, Card, Input } from "./ui";
import type { Field, Props, Values } from "../types";

// More choices than this read better as a select than as buttons.
const SEGMENTS_MAX = 4;

export function Form({ view, submit, busy }: Props) {
  const [values, setValues] = React.useState<Values>({});
  if (view.chosen) return <Answered view={view} />;
  const set = (id: string, v: string) => setValues((was) => ({ ...was, [id]: v }));
  const ready = view.fields.every((f) => (values[f.id] ?? "").trim() !== "");
  const lone = view.fields.length === 1 && Boolean(view.title);
  const send = (e?: React.FormEvent) => { e?.preventDefault(); if (ready && !busy) submit(values); };
  return (
    <form onSubmit={send} noValidate>
      <Card
        title={lone ? undefined : view.title || undefined}
        footer={<Button type="submit" disabled={!ready || busy}>Send</Button>}
      >
        <div className="space-y-3.5">
          {view.fields.map((f) => (
            <FieldInput key={f.id} field={f} value={values[f.id] ?? ""} onChange={(v) => set(f.id, v)} busy={busy} />
          ))}
        </div>
      </Card>
    </form>
  );
}

function FieldInput({ field, value, onChange, busy }: { field: Field; value: string; onChange: (v: string) => void; busy: boolean }) {
  const id = `f-${field.id}`;
  const label = <label htmlFor={id} className="mb-1.5 block text-xs font-medium text-foreground">{field.name}</label>;
  if (field.options.length && field.options.length <= SEGMENTS_MAX) {
    return (
      <div role="radiogroup" aria-labelledby={id}>
        <span id={id} className="mb-1.5 block text-xs font-medium text-foreground">{field.name}</span>
        <div className="flex flex-wrap gap-1.5">
          {field.options.map((o) => {
            const on = value === o.value;
            return (
              <button key={o.value} type="button" role="radio" aria-checked={on} disabled={busy} onClick={() => onChange(o.value)}
                className={cn(
                  "inline-flex h-9 cursor-pointer items-center gap-1.5 rounded-lg border px-3 text-sm font-medium transition-colors",
                  "focus-visible:ring-3 focus-visible:ring-ring focus-visible:outline-none [&_svg]:size-3.5",
                  on ? "border-primary bg-primary/10 text-primary" : "border-input bg-card text-foreground hover:bg-muted",
                )}>
                {on ? <Check aria-hidden="true" /> : null}{o.label}
              </button>
            );
          })}
        </div>
      </div>
    );
  }
  if (field.options.length) {
    return (
      <div>
        {label}
        <div className="relative">
          <select id={id} value={value} disabled={busy} onChange={(e) => onChange(e.target.value)}
            className="h-10 w-full cursor-pointer appearance-none rounded-lg border border-input bg-card pr-9 pl-3 text-base text-foreground outline-none focus-visible:border-primary focus-visible:ring-3 focus-visible:ring-ring md:text-sm">
            <option value="" disabled>Choose one</option>
            {field.options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
          </select>
          <ChevronDown className="pointer-events-none absolute top-1/2 right-3 size-4 -translate-y-1/2 text-muted-foreground" aria-hidden="true" />
        </div>
      </div>
    );
  }
  return (
    <div>
      {label}
      <Input id={id} value={value} disabled={busy} onChange={(e) => onChange(e.target.value)}
        type="text" inputMode={field.type === "number" ? "decimal" : undefined}
        autoComplete="off" />
    </div>
  );
}

function Answered({ view }: { view: Props["view"] }) {
  const shown = (f: Field) => {
    const v = String(view.chosen?.[f.id] ?? "");
    return f.options.find((o) => o.value.toLowerCase() === v.toLowerCase())?.label ?? v;
  };
  return (
    <Card title={view.title || "Sent"} icon={<Check />}>
      <dl className="divide-y text-sm">
        {view.fields.map((f) => (
          <div key={f.id} className="grid grid-cols-[minmax(6rem,40%)_minmax(0,1fr)] gap-3 py-1.5 first:pt-0 last:pb-0">
            <dt className="text-muted-foreground">{f.name}</dt>
            <dd className="font-medium break-words">{shown(f)}</dd>
          </div>
        ))}
      </dl>
    </Card>
  );
}
