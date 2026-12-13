// A date: the next days as tappable tiles (one tap answers), or any date from the calendar input.
import * as React from "react";
import { CalendarDays } from "lucide-react";
import { cn, DAYS_AHEAD } from "../lib";
import { Button, Card, Chosen, Input } from "./ui";
import type { Props } from "../types";

const iso = (d: Date) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
const fromIso = (s: string) => { const [y, m, d] = s.split("-").map(Number); return new Date(y, m - 1, d); };
const long = (s: string) => fromIso(s).toLocaleDateString(undefined, { weekday: "long", day: "numeric", month: "long" });

function nextDays(): Date[] {
  const today = new Date();
  return Array.from({ length: DAYS_AHEAD }, (_, i) => new Date(today.getFullYear(), today.getMonth(), today.getDate() + i));
}

export function DatePick({ view, submit, busy }: Props) {
  const field = view.fields[0]?.id ?? "";
  const [other, setOther] = React.useState("");
  const [typing, setTyping] = React.useState(false);
  if (view.chosen) {
    const value = String(view.chosen[field] ?? "");
    return <Chosen icon={<CalendarDays />}>{/^\d{4}-\d{2}-\d{2}/.test(value) ? long(value.slice(0, 10)) : value}</Chosen>;
  }
  const send = (value: string) => value && submit({ [field]: value });
  return (
    <Card title={view.title || "Pick a day"} icon={<CalendarDays />}>
      <div role="list" aria-label="Days" className="-mx-1 flex gap-1.5 overflow-x-auto px-1 pb-1 [scrollbar-width:thin]">
        {nextDays().map((d, i) => (
          <button
            key={iso(d)}
            type="button"
            role="listitem"
            disabled={busy}
            onClick={() => send(iso(d))}
            aria-label={d.toLocaleDateString(undefined, { weekday: "long", day: "numeric", month: "long" })}
            className={cn(
              "flex w-14 shrink-0 cursor-pointer flex-col items-center rounded-lg border border-border bg-card py-2 transition-colors",
              "hover:border-primary hover:bg-primary/10 focus-visible:ring-3 focus-visible:ring-ring focus-visible:outline-none disabled:opacity-50",
            )}
          >
            <span className="text-[11px] font-medium text-muted-foreground uppercase">
              {i === 0 ? "Today" : d.toLocaleDateString(undefined, { weekday: "short" })}
            </span>
            <span className="text-lg leading-tight font-semibold tabular-nums">{d.getDate()}</span>
            <span className="text-[11px] text-muted-foreground">{d.toLocaleDateString(undefined, { month: "short" })}</span>
          </button>
        ))}
      </div>
      {typing ? (
        <form className="mt-3 flex gap-2" onSubmit={(e) => { e.preventDefault(); send(other); }}>
          <Input type="date" value={other} min={iso(new Date())} onChange={(e) => setOther(e.target.value)} aria-label="Another date" autoFocus />
          <Button type="submit" disabled={busy || !other} className="h-10">Choose</Button>
        </form>
      ) : (
        <button type="button" onClick={() => setTyping(true)} className="mt-2 cursor-pointer text-xs font-medium text-primary hover:underline">
          Another date
        </button>
      )}
    </Card>
  );
}
