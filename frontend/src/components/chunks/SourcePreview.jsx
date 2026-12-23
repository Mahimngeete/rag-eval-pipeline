import { useEffect, useRef } from "react";
import { formatPages } from "../../lib/format";

/**
 * Renders the source pages a chunk comes from, highlighting the chunk's exact
 * character range. Offsets are those of the backend's joined document text, and each
 * page reports its [char_start, char_end) span in that text, so the mapping is exact.
 * Overlap with the previous/next chunk is shaded so overlap settings are visible.
 */
export function segmentPage(page, chunk, prev, next) {
  const ps = page.char_start;
  const pe = page.char_end;
  const cuts = new Set([ps, pe]);
  for (const x of [chunk.char_start, chunk.char_end, prev?.char_end, next?.char_start]) {
    if (x != null && x > ps && x < pe) cuts.add(x);
  }
  const points = [...cuts].sort((a, b) => a - b);
  const segs = [];
  for (let i = 0; i < points.length - 1; i++) {
    const a = points[i];
    const b = points[i + 1];
    const inChunk = a >= chunk.char_start && b <= chunk.char_end;
    const overlap = inChunk && ((prev && a < prev.char_end) || (next && b > next.char_start));
    segs.push({ text: page.clean_text.slice(a - ps, b - ps), kind: inChunk ? (overlap ? "overlap" : "chunk") : "context" });
  }
  return segs;
}

const KIND = {
  chunk: "bg-accent/20 text-fg rounded-sm",
  overlap: "bg-accent-2/30 text-fg rounded-sm",
  context: "text-muted",
};

function MissingPage({ page }) {
  const reason = page.image_only
    ? "images only — likely scanned; no extractable text (OCR not supported)"
    : page.extraction_error
      ? `extraction failed: ${page.extraction_error}`
      : "blank page";
  return (
    <section>
      <h4 className="mb-1 text-xs font-semibold uppercase tracking-wide text-muted">Page {page.page_number}</h4>
      <p className={`rounded-md border border-dashed px-3 py-2 text-xs ${page.image_only ? "border-warning/50 text-warning" : "border-border text-muted"}`}>
        {reason}
      </p>
    </section>
  );
}

export default function SourcePreview({ pagesData, chunk, prev, next, strategyLabel, showAll = false }) {
  const markRef = useRef(null);
  useEffect(() => {
    markRef.current?.scrollIntoView?.({ block: "center", behavior: "smooth" });
  }, [chunk?.char_start, chunk?.char_end, showAll]);

  if (!chunk && !showAll) {
    return <p className="text-sm text-muted">Select a chunk to see exactly where it comes from in the source text.</p>;
  }
  const paginated = pagesData.paginated;
  const pages = showAll
    ? pagesData.pages
    : pagesData.pages.filter(
        (p) => p.char_start != null && p.char_start < chunk.char_end && chunk.char_start < p.char_end,
      );

  let firstMarkPage = null;
  let firstMarkIndex = -1;
  if (chunk) {
    for (const p of pages) {
      if (p.char_start == null) continue;
      const idx = segmentPage(p, chunk, prev, next).findIndex((s) => s.kind !== "context");
      if (idx >= 0) {
        firstMarkPage = p.page_number;
        firstMarkIndex = idx;
        break;
      }
    }
  }

  if (!chunk) {
    return (
      <div className="space-y-4">
        {pages.map((p) =>
          p.char_start == null ? (
            <MissingPage key={p.page_number} page={p} />
          ) : (
            <section key={p.page_number}>
              <h4 className="mb-1 text-xs font-semibold uppercase tracking-wide text-muted">
                {paginated ? `Page ${p.page_number}` : "Document"}
              </h4>
              <p className="whitespace-pre-wrap rounded-md border border-border bg-canvas p-3 font-mono text-xs leading-relaxed">{p.clean_text}</p>
            </section>
          ),
        )}
      </div>
    );
  }

  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted">
        <span className="font-medium text-fg">
          {strategyLabel} · chunk #{chunk.index}
        </span>
        <span>{formatPages(chunk.pages, paginated)}</span>
        <span>
          chars {chunk.char_start}–{chunk.char_end}
        </span>
        <span className="flex items-center gap-1">
          <span className="inline-block h-2.5 w-2.5 rounded-sm bg-accent/40" /> chunk
        </span>
        <span className="flex items-center gap-1">
          <span className="inline-block h-2.5 w-2.5 rounded-sm bg-accent-2/50" /> overlap with neighbour
        </span>
      </div>
      <div className="space-y-4">
        {pages.map((p) =>
          p.char_start == null ? (
            <MissingPage key={p.page_number} page={p} />
          ) : (
          <section key={p.page_number}>
            <h4 className="mb-1 text-xs font-semibold uppercase tracking-wide text-muted">
              {paginated ? `Page ${p.page_number}` : "Document"}
            </h4>
            <p className="whitespace-pre-wrap rounded-md border border-border bg-canvas p-3 font-mono text-xs leading-relaxed">
              {segmentPage(p, chunk, prev, next).map((s, i) => {
                // The scroll anchor goes on the first highlighted segment of the first page.
                const isMark = p.page_number === firstMarkPage && i === firstMarkIndex;
                return (
                  <span key={i} ref={isMark ? markRef : undefined} className={KIND[s.kind]}>
                    {s.text}
                  </span>
                );
              })}
            </p>
          </section>
          ),
        )}
      </div>
    </div>
  );
}
