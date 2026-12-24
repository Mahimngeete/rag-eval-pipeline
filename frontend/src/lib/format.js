export function formatBytes(n) {
  if (n == null) return "—";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

/** Health components as named in the UI. */
export const COMPONENT_LABEL = { database: "Database (SQLite)", vector_store: "Vector store (ChromaDB)" };

/** One line that identifies a vector index in a select box. */
export function indexLabel(i) {
  const p = i.chunking_params ?? {};
  const size = p.chunk_size ? ` ${p.chunk_size}/${p.chunk_overlap ?? 0}` : "";
  return `${i.embedding_model.split("/").pop()} · ${i.chunking_strategy}${size} · ${i.distance_metric} · ${i.documents_indexed} doc${i.documents_indexed === 1 ? "" : "s"}`;
}

export function formatDate(iso) {
  if (!iso) return "—";
  return new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

/** "p. 3", "pp. 3–4"; unpaginated formats (DOCX/TXT/MD) have no page numbers to cite. */
export function formatPages(pages, paginated = true) {
  if (!paginated) return "no pages";
  if (!pages?.length) return "—";
  const lo = Math.min(...pages);
  const hi = Math.max(...pages);
  return lo === hi ? `p. ${lo}` : `pp. ${lo}–${hi}`;
}

export function formatNumber(n, digits = 0) {
  if (n == null || Number.isNaN(n)) return "—";
  return n.toLocaleString(undefined, { maximumFractionDigits: digits });
}

export const STATUS_META = {
  uploaded: { label: "Queued", tone: "neutral" },
  processing: { label: "Processing…", tone: "accent" },
  processed: { label: "Processed", tone: "ok" },
  processed_with_warnings: { label: "Processed · warnings", tone: "warn" },
  failed: { label: "Failed", tone: "error" },
};
