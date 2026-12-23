import { useEffect, useRef, useState } from "react";
import { Badge, EmptyState } from "../ui/primitives";
import { formatNumber, formatPages } from "../../lib/format";

const score = (v, d = 3) => (v == null ? "—" : formatNumber(v, d));
const rank = (r) => (r == null ? "" : ` #${r}`);

/** Every ranked candidate with every score it received (final top-K highlighted). */
export function ChunksTable({ trace }) {
  const [open, setOpen] = useState(null);
  const ret = trace.retrieval;
  const rows = ret.candidates ?? [];
  const usedAs = Object.fromEntries((trace.context?.sources ?? []).map((s) => [s.chunk_id, s.n]));
  if (!rows.length) return <EmptyState title="No chunks retrieved">{ret.notes.join(" ")}</EmptyState>;
  const rerankOn = rows.some((r) => r.rerank_score != null);
  const hybrid = ret.config.method === "hybrid";
  return (
    <div className="-mx-4 overflow-x-auto">
      <table className="w-full text-left text-xs">
        <thead className="text-[11px] uppercase tracking-wide text-muted">
          <tr>
            <th className="whitespace-nowrap px-2 py-2 font-medium">Final</th>
            <th className="whitespace-nowrap px-2 py-2 font-medium">Chunk</th>
            <th className="whitespace-nowrap px-2 py-2 font-medium">Dense sim.</th>
            <th className="whitespace-nowrap px-2 py-2 font-medium">BM25</th>
            {hybrid && <th className="whitespace-nowrap px-2 py-2 font-medium">RRF</th>}
            {rerankOn && <th className="whitespace-nowrap px-2 py-2 font-medium">Rerank</th>}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.chunk_id} className={`border-t border-border align-top ${r.final_rank ? "" : "text-muted"}`}>
              <td className="whitespace-nowrap px-2 py-2 font-mono">
                {r.final_rank ? `#${r.final_rank}` : "—"}
                {usedAs[r.chunk_id] && <span className="ml-1 rounded bg-accent/15 px-1 text-accent">[{usedAs[r.chunk_id]}]</span>}
              </td>
              <td className="min-w-[11rem] px-2 py-2">
                <p className="font-medium text-fg">
                  {r.filename} · {formatPages(r.pages, r.pages?.length > 0)}
                </p>
                <span className="my-1 flex flex-wrap items-center gap-1" aria-label="Found by">
                  {r.retrieved_by.map((b) => (
                    <Badge key={b} tone="neutral">
                      {b}
                    </Badge>
                  ))}
                </span>
                <button type="button" className="text-left text-muted hover:text-fg" onClick={() => setOpen(open === r.chunk_id ? null : r.chunk_id)}>
                  {open === r.chunk_id ? r.text : `${r.text.slice(0, 110)}${r.text.length > 110 ? "…" : ""}`}
                </button>
              </td>
              <td className="whitespace-nowrap px-2 py-2 font-mono">
                {score(r.dense_similarity)}
                <span className="block text-muted">{rank(r.dense_rank)}</span>
              </td>
              <td className="whitespace-nowrap px-2 py-2 font-mono">
                {score(r.bm25_score, 2)}
                <span className="block text-muted">{rank(r.bm25_rank)}</span>
                {r.bm25_matched_terms?.length > 0 && <p className="text-[10px] text-muted">{r.bm25_matched_terms.join(", ")}</p>}
              </td>
              {hybrid && (
                <td className="whitespace-nowrap px-2 py-2 font-mono">
                  {score(r.rrf_score, 4)}
                  <span className="block text-muted">{rank(r.fused_rank)}</span>
                </td>
              )}
              {rerankOn && (
                <td className="whitespace-nowrap px-2 py-2 font-mono">
                  {score(r.rerank_score, 2)}
                  <span className="block text-muted">{rank(r.rerank_rank)}</span>
                </td>
              )}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-2 px-4 text-[11px] text-muted">
        Dense similarity is cosine (higher is closer). BM25 and rerank scores are only comparable within this query. #n = rank in that list.
      </p>
    </div>
  );
}

/** The numbered sources exactly as given to the LLM. */
export function SourcesPanel({ trace, focus }) {
  const refs = useRef({});
  const sources = trace.context?.sources ?? [];
  const cited = new Set((trace.citations?.valid ?? []).map((c) => c.n));
  useEffect(() => {
    if (focus != null) refs.current[focus]?.scrollIntoView?.({ block: "nearest", behavior: "smooth" });
  }, [focus]);
  if (!sources.length) return <EmptyState title="No sources">No context was given to the model.</EmptyState>;
  return (
    <ol className="space-y-3" aria-label="Sources">
      {sources.map((s) => (
        <li
          key={s.n}
          ref={(el) => (refs.current[s.n] = el)}
          aria-current={focus === s.n ? "true" : undefined}
          className={`rounded-md border p-3 ${focus === s.n ? "border-accent ring-1 ring-accent" : "border-border"}`}
        >
          <div className="mb-1 flex flex-wrap items-center gap-2 text-xs">
            <span className="font-mono font-semibold">[{s.n}]</span>
            <span className="font-medium">{s.filename}</span>
            <span className="text-muted">{s.page_label ?? "no page numbers (unpaginated format)"}</span>
            {cited.has(s.n) ? <Badge tone="ok">cited</Badge> : <Badge>not cited</Badge>}
            {s.suspicious.length > 0 && <Badge tone="warn">instruction-like text: {s.suspicious.join(", ")}</Badge>}
          </div>
          <p className="max-h-48 overflow-y-auto whitespace-pre-wrap text-xs leading-relaxed">{s.text}</p>
        </li>
      ))}
    </ol>
  );
}
