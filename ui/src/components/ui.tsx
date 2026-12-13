// The few building blocks the components share, in the shadcn style.
import * as React from "react";
import { cn } from "../lib";

type ButtonProps = React.ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "primary" | "outline" | "ghost" };

export function Button({ className, variant = "primary", ...props }: ButtonProps) {
  return (
    <button
      type="button"
      className={cn(
        "inline-flex h-9 cursor-pointer items-center justify-center gap-1.5 rounded-lg border px-3.5 text-sm font-medium whitespace-nowrap transition-colors outline-none select-none",
        "focus-visible:ring-3 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-50 [&_svg]:size-4 [&_svg]:shrink-0",
        variant === "primary" && "border-transparent bg-primary text-primary-foreground hover:bg-primary/85",
        variant === "outline" && "border-border bg-card text-foreground hover:bg-muted",
        variant === "ghost" && "border-transparent bg-transparent text-muted-foreground hover:bg-muted hover:text-foreground",
        className,
      )}
      {...props}
    />
  );
}

export function Input({ className, ...props }: React.InputHTMLAttributes<HTMLInputElement>) {
  return (
    <input
      className={cn(
        "h-10 w-full min-w-0 rounded-lg border border-input bg-card px-3 text-base text-foreground transition-colors outline-none md:text-sm",
        "placeholder:text-muted-foreground focus-visible:border-primary focus-visible:ring-3 focus-visible:ring-ring",
        "[color-scheme:light_dark]",
        className,
      )}
      {...props}
    />
  );
}

// A card: a tinted header with the title, then the body, then an optional footer of actions.
export function Card({ title, subtitle, icon, children, footer, className }: {
  title?: string; subtitle?: string; icon?: React.ReactNode; children?: React.ReactNode;
  footer?: React.ReactNode; className?: string;
}) {
  return (
    <div className={cn("w-full max-w-md overflow-hidden rounded-xl border bg-card text-foreground shadow-xs", className)}>
      {title ? (
        <div className="flex items-start gap-2.5 border-b bg-muted px-4 py-3">
          {icon ? <span className="mt-0.5 text-primary [&_svg]:size-4">{icon}</span> : null}
          <div className="min-w-0">
            <p className="text-sm font-semibold tracking-tight">{title}</p>
            {subtitle ? <p className="mt-0.5 text-xs text-muted-foreground">{subtitle}</p> : null}
          </div>
        </div>
      ) : null}
      {children ? <div className="px-4 py-3">{children}</div> : null}
      {footer ? <div className="flex justify-end gap-2 border-t bg-muted px-3 py-2.5">{footer}</div> : null}
    </div>
  );
}

// An answered component, folded down to what was chosen.
export function Chosen({ icon, children }: { icon: React.ReactNode; children: React.ReactNode }) {
  return (
    <div className="inline-flex max-w-md items-center gap-2 rounded-full border border-primary/30 bg-primary/10 px-3 py-1.5 text-sm text-foreground [&_svg]:size-3.5 [&_svg]:shrink-0 [&_svg]:text-primary">
      {icon}
      <span className="min-w-0 truncate">{children}</span>
    </div>
  );
}
