// Buttons: a few short options are quick replies (pills under the reply); many, or long ones, a list.
// One tap answers. Once answered, it folds down to the choice.
import { Check, ChevronRight } from "lucide-react";
import { cn, QUICK_REPLIES_MAX, QUICK_REPLY_MAX_CHARS } from "../lib";
import { Card, Chosen } from "./ui";
import type { Option, Props } from "../types";

export function Choices({ view, submit, busy }: Props) {
  const field = view.fields[0]?.id ?? "";
  const pick = (o: Option) => submit({ [field]: o.value });
  if (view.chosen) {
    const value = String(view.chosen[field] ?? "");
    const picked = view.options.find((o) => o.value.toLowerCase() === value.toLowerCase());
    return <Chosen icon={<Check />}>{picked?.label ?? value}</Chosen>;
  }
  const quick = view.options.length <= QUICK_REPLIES_MAX && view.options.every((o) => o.label.length <= QUICK_REPLY_MAX_CHARS);
  return quick ? <QuickReplies view={view} pick={pick} busy={busy} /> : <List view={view} pick={pick} busy={busy} />;
}

type Pick = { view: Props["view"]; pick: (o: Option) => void; busy: boolean };

function QuickReplies({ view, pick, busy }: Pick) {
  return (
    <div className="space-y-2">
      {view.title ? <p className="text-xs font-medium text-muted-foreground">{view.title}</p> : null}
      <div className="flex flex-wrap gap-2">
        {view.options.map((o) => (
          <button
            key={o.value}
            type="button"
            disabled={busy}
            onClick={() => pick(o)}
            className={cn(
              "inline-flex min-h-9 cursor-pointer items-center rounded-full border border-primary/40 bg-card px-4 text-sm font-medium text-primary transition-colors",
              "hover:border-primary hover:bg-primary/10 active:bg-primary/15 pointer-coarse:min-h-11",
              "focus-visible:ring-3 focus-visible:ring-ring focus-visible:outline-none disabled:cursor-not-allowed disabled:opacity-50",
            )}
          >
            {o.label}
          </button>
        ))}
      </div>
    </div>
  );
}

function List({ view, pick, busy }: Pick) {
  return (
    <Card title={view.title || undefined} className="[&>div:last-child]:p-0">
      <ul role="listbox" className="divide-y">
        {view.options.map((o) => (
          <li key={o.value}>
            <button
              type="button"
              role="option"
              aria-selected={false}
              disabled={busy}
              onClick={() => pick(o)}
              className={cn(
                "group flex w-full cursor-pointer items-center gap-3 px-4 py-3 text-left text-sm font-medium transition-colors",
                "hover:bg-muted focus-visible:bg-muted focus-visible:outline-none disabled:cursor-not-allowed disabled:opacity-60",
              )}
            >
              <span className="min-w-0 flex-1 truncate">{o.label}</span>
              <ChevronRight className="size-4 shrink-0 text-muted-foreground transition-transform group-hover:translate-x-0.5" aria-hidden="true" />
            </button>
          </li>
        ))}
      </ul>
    </Card>
  );
}
