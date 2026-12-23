const STYLE = {
  warning: "border-warning/40 bg-warning/10",
  info: "border-border bg-surface-2",
};

export default function WarningsPanel({ document: doc, onPageClick }) {
  const items = doc.warnings ?? [];
  if (doc.status === "failed" && doc.error) {
    return (
      <div role="alert" className="rounded-lg border border-danger/40 bg-danger/10 px-4 py-3 text-sm">
        <p className="font-medium text-danger">Processing failed</p>
        <p className="mt-1">{doc.error}</p>
        {items.map((w) => (
          <PageList key={w.code} pages={w.pages} onPageClick={onPageClick} />
        ))}
      </div>
    );
  }
  if (!items.length) return null;
  return (
    <div className="space-y-2">
      {items.map((w) => (
        <div key={w.code} role={w.severity === "warning" ? "alert" : "status"} className={`rounded-lg border px-4 py-3 text-sm ${STYLE[w.severity]}`}>
          <p className={w.severity === "warning" ? "font-medium text-warning" : "text-muted"}>
            {w.severity === "warning" ? "Warning" : "Note"}
          </p>
          <p className="mt-0.5">{w.message}</p>
          <PageList pages={w.pages} onPageClick={onPageClick} />
        </div>
      ))}
    </div>
  );
}

function PageList({ pages, onPageClick }) {
  if (!pages?.length) return null;
  return (
    <div className="mt-2 flex flex-wrap gap-1">
      {pages.map((p) => (
        <button
          key={p}
          type="button"
          onClick={() => onPageClick?.(p)}
          className="rounded bg-surface px-1.5 py-0.5 font-mono text-xs hover:text-accent"
        >
          p.{p}
        </button>
      ))}
    </div>
  );
}
