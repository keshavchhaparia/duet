// What the agent shows rather than asks: a card of text, or a link to open.
import { ExternalLink, Info } from "lucide-react";
import { Card } from "./ui";
import type { Props } from "../types";

export function InfoCard({ view }: Props) {
  return (
    <Card title={view.title || undefined} icon={<Info />}>
      {view.text ? <p className="text-sm whitespace-pre-line">{view.text}</p> : null}
    </Card>
  );
}

export function LinkCard({ view }: Props) {
  const host = view.url ? new URL(view.url).host : "";
  const body = (
    <div className="flex items-center gap-3 px-4 py-3">
      <span className="flex size-9 shrink-0 items-center justify-center rounded-lg bg-primary/10 text-primary"><ExternalLink className="size-4" aria-hidden="true" /></span>
      <span className="min-w-0 flex-1">
        <span className="block truncate text-sm font-semibold">{view.title || host || "Link"}</span>
        {view.text ? <span className="block truncate text-xs text-muted-foreground">{view.text}</span> : null}
        {host ? <span className="block truncate text-xs text-primary">{host}</span> : null}
      </span>
    </div>
  );
  return (
    <div className="w-full max-w-md overflow-hidden rounded-xl border bg-card shadow-xs transition-colors hover:border-primary/50 hover:bg-muted">
      {view.url ? <a href={view.url} target="_blank" rel="noopener noreferrer" className="block focus-visible:ring-3 focus-visible:ring-ring focus-visible:outline-none">{body}</a> : body}
    </div>
  );
}
