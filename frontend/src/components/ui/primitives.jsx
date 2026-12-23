import { Link } from "react-router-dom";

// Small, shared UI building blocks. Semantic color tokens only (see index.css).

export function Card({ title, actions, children, className = "" }) {
  return (
    <section className={`rounded-lg border border-border bg-surface ${className}`}>
      {(title || actions) && (
        <header className="flex items-center justify-between border-b border-border px-4 py-3">
          <h2 className="text-sm font-semibold">{title}</h2>
          {actions}
        </header>
      )}
      <div className="p-4">{children}</div>
    </section>
  );
}

export function PageHeader({ title, description, actions }) {
  return (
    <div className="mb-6 flex items-start justify-between gap-4">
      <div>
        <h1 className="text-xl font-semibold tracking-tight">{title}</h1>
        {description && <p className="mt-1 max-w-3xl text-sm text-muted">{description}</p>}
      </div>
      {actions}
    </div>
  );
}

const TONES = {
  ok: "bg-success/15 text-success",
  warn: "bg-warning/15 text-warning",
  error: "bg-danger/15 text-danger",
  neutral: "bg-surface-2 text-muted",
  accent: "bg-accent/15 text-accent",
};

export function Badge({ tone = "neutral", children }) {
  return (
    <span className={`inline-flex items-center rounded px-2 py-0.5 text-xs font-medium ${TONES[tone]}`}>
      {children}
    </span>
  );
}

export function EmptyState({ title, children }) {
  return (
    <div className="rounded-lg border border-dashed border-border px-6 py-10 text-center">
      <p className="text-sm font-medium">{title}</p>
      {children && <div className="mx-auto mt-2 max-w-md text-sm text-muted">{children}</div>}
    </div>
  );
}

export function ErrorState({ error }) {
  return (
    <div role="alert" className="rounded-lg border border-danger/40 bg-danger/10 px-4 py-3 text-sm">
      <p className="font-medium text-danger">{error?.message ?? "Something went wrong"}</p>
      {(error?.code || error?.requestId) && (
        <p className="mt-1 font-mono text-xs text-muted">
          {error.code}
          {error.requestId && ` · request ${error.requestId}`}
        </p>
      )}
    </div>
  );
}

export function Spinner({ label = "Loading" }) {
  return (
    <div className="flex items-center gap-2 text-sm text-muted" role="status">
      <span className="h-3 w-3 animate-spin rounded-full border-2 border-muted border-t-transparent" />
      {label}
    </div>
  );
}

/** Headline number with a label; ``to`` makes the tile a link (keyboard focusable). */
export function StatTile({ label, value, hint, mono = false, to }) {
  const body = (
    <>
      <p className="text-[11px] uppercase tracking-wide text-muted">{label}</p>
      <p className={`text-lg font-semibold ${mono ? "font-mono" : ""}`}>{value}</p>
      {hint && <div className="text-[11px] text-muted">{hint}</div>}
    </>
  );
  const cls = "block rounded-md border border-border px-3 py-2";
  return to ? (
    <Link to={to} className={`${cls} hover:border-accent focus-visible:border-accent`}>
      {body}
    </Link>
  ) : (
    <div className={cls}>{body}</div>
  );
}
