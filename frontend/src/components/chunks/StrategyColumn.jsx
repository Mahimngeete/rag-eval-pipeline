import { useState } from "react";
import { formatNumber, formatPages } from "../../lib/format";
import SizeHistogram from "../charts/SizeHistogram";
import { Button } from "../ui/controls";
import { EmptyState, ErrorState, Spinner } from "../ui/primitives";
import { histogram } from "./strategyMeta";

const PAGE_SIZE = 40;

function Stat({ label, value }) {
  return (
    <div className="rounded-md bg-surface-2 px-2.5 py-1.5">
      <p className="text-[11px] text-muted">{label}</p>
      <p className="font-mono text-sm">{value}</p>
    </div>
  );
}

export function ChunkCard({ chunk, paginated, selected, onSelect }) {
  return (
    <button
      type="button"
      onClick={() => onSelect(chunk)}
      aria-pressed={selected}
      className={`block w-full rounded-md border px-3 py-2 text-left transition-colors ${
        selected ? "border-accent bg-accent/8" : "border-border bg-surface hover:border-muted"
      }`}
    >
      <div className="mb-1 flex flex-wrap items-center gap-x-3 gap-y-0.5 font-mono text-[11px] text-muted">
        <span className="text-fg">#{chunk.index}</span>
        <span className={chunk.pages.length > 1 ? "text-accent" : undefined}>{formatPages(chunk.pages, paginated)}</span>
        <span>{formatNumber(chunk.char_count)} chars</span>
        <span>{chunk.token_count != null ? `${formatNumber(chunk.token_count)} tok` : "tokens n/a"}</span>
      </div>
      <p className="line-clamp-4 whitespace-pre-wrap text-xs leading-relaxed">{chunk.text}</p>
    </button>
  );
}

export default function StrategyColumn({ strategy, color, query, bins, yMax, paginated, selectedId, onSelect, ran }) {
  const [visible, setVisible] = useState(PAGE_SIZE);
  const { data, error, isFetching } = query;

  let body;
  if (!strategy.available) {
    body = <EmptyState title="Unavailable">{strategy.unavailable_reason}</EmptyState>;
  } else if (!ran) {
    body = <EmptyState title="Not run yet">Adjust the parameters and press “Run chunking”.</EmptyState>;
  } else if (isFetching) {
    body = <Spinner label="Chunking…" />;
  } else if (error) {
    body = <ErrorState error={error} />;
  } else if (data && data.chunks.length === 0) {
    body = <EmptyState title="No chunks produced">The document has no extractable text.</EmptyState>;
  } else if (data) {
    const s = data.stats;
    body = (
      <>
        <div className="grid grid-cols-2 gap-2">
          <Stat label="Chunks" value={formatNumber(s.count)} />
          <Stat label="Mean chars" value={formatNumber(s.chars?.mean)} />
          <Stat label="Min / max chars" value={`${formatNumber(s.chars?.min)} / ${formatNumber(s.chars?.max)}`} />
          <Stat label={`Mean tokens (${s.tokenizer})`} value={s.tokens ? formatNumber(s.tokens.mean) : "n/a"} />
          <Stat label="Multi-page chunks" value={paginated ? formatNumber(s.multi_page_chunks) : "n/a"} />
          <Stat label="Time" value={`${formatNumber(data.elapsed_ms, 1)} ms`} />
        </div>
        {bins && (
          <div className="mt-3">
            <SizeHistogram data={histogram(data.chunks, bins)} color={color} yMax={yMax} label={`${strategy.label} chunk size distribution`} />
          </div>
        )}
        {data.truncated && (
          <p className="mt-2 text-xs text-warning">Showing the first {data.chunks.length} of {s.count} chunks.</p>
        )}
        <p className="mt-3 font-mono text-[10px] text-muted" title="Chunking config ID (content hash of strategy + params)">
          config {data.config_id}
        </p>
        <ul className="mt-2 space-y-2" aria-label={`${strategy.label} chunks`}>
          {data.chunks.slice(0, visible).map((c) => (
            <li key={c.index}>
              <ChunkCard chunk={c} paginated={paginated} selected={selectedId === `${strategy.name}:${c.index}`} onSelect={(ch) => onSelect(strategy.name, ch)} />
            </li>
          ))}
        </ul>
        {visible < data.chunks.length && (
          <Button size="sm" className="mt-2 w-full" onClick={() => setVisible((v) => v + PAGE_SIZE)}>
            Show more ({data.chunks.length - visible} remaining)
          </Button>
        )}
      </>
    );
  }

  return (
    <section className="min-w-0 rounded-lg border border-border bg-surface p-3">
      <header className="mb-3 flex items-center gap-2">
        <span className="h-2.5 w-2.5 rounded-sm" style={{ background: color }} aria-hidden />
        <h3 className="text-sm font-semibold">{strategy.label}</h3>
      </header>
      {body}
    </section>
  );
}
