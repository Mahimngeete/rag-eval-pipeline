import { useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api } from "../api/client";
import SourcePreview from "../components/chunks/SourcePreview";
import StrategyColumn from "../components/chunks/StrategyColumn";
import StrategyConfig, { toApiParams } from "../components/chunks/StrategyConfig";
import { STRATEGY_COLOR, STRATEGY_ORDER, buildBins, histogram } from "../components/chunks/strategyMeta";
import WarningsPanel from "../components/documents/WarningsPanel";
import { Button, Field, SegmentedControl, Select } from "../components/ui/controls";
import { Card, EmptyState, ErrorState, PageHeader, Spinner } from "../components/ui/primitives";
import { useChunkPreview, useStrategies } from "../hooks/useChunks";
import { useAvailableEmbeddingOptions } from "../hooks/useIndexes";
import { USABLE, useDocuments, usePages } from "../hooks/useDocuments";

function PreviewPanel({ pagesQuery, selection, previews, strategies, onClose, docId }) {
  const [view, setView] = useState("chunk");
  const chunks = selection ? previews[selection.strategy]?.data?.chunks ?? [] : [];
  const pos = selection ? chunks.findIndex((c) => c.index === selection.index) : -1;
  const chunk = pos >= 0 ? chunks[pos] : null;
  const label = strategies.find((s) => s.name === selection?.strategy)?.label;

  return (
    <Card
      title="Source preview"
      actions={
        <div className="flex items-center gap-2">
          <SegmentedControl
            label="Preview scope"
            value={view}
            onChange={setView}
            options={[
              { value: "chunk", label: "Chunk pages" },
              { value: "all", label: "Full document" },
            ]}
          />
          <a href={api.documentFileUrl(docId)} target="_blank" rel="noreferrer" className="text-xs text-accent hover:underline">
            Original file ↗
          </a>
          {onClose && (
            <Button size="sm" variant="ghost" onClick={onClose} aria-label="Close preview">
              ✕
            </Button>
          )}
        </div>
      }
    >
      {pagesQuery.isLoading && <Spinner label="Loading document text" />}
      {pagesQuery.error && <ErrorState error={pagesQuery.error} />}
      {pagesQuery.data && (
        <div className="max-h-[70vh] overflow-y-auto pr-1">
          <SourcePreview
            pagesData={pagesQuery.data}
            chunk={chunk}
            prev={pos > 0 ? chunks[pos - 1] : null}
            next={pos >= 0 && pos < chunks.length - 1 ? chunks[pos + 1] : null}
            strategyLabel={label}
            showAll={view === "all"}
          />
        </div>
      )}
    </Card>
  );
}

export default function ChunkExplorer() {
  const [params, setParams] = useSearchParams();
  const docId = params.get("doc") || "";
  const docs = useDocuments();
  const strategiesQ = useStrategies();
  const availableModels = useAvailableEmbeddingOptions();

  const [mode, setMode] = useState("compare");
  const [forms, setForms] = useState({});
  const [applied, setApplied] = useState({});
  const [selection, setSelection] = useState(null);

  const strategies = useMemo(() => {
    const list = strategiesQ.data?.strategies ?? [];
    return STRATEGY_ORDER.map((n) => list.find((s) => s.name === n)).filter(Boolean);
  }, [strategiesQ.data]);

  // A strategy's form starts from server-provided defaults (configs/presets.yaml).
  const formOf = (s) => forms[s.name] ?? s.defaults;

  // Reset results when the document changes (state adjusted during render, not in an effect).
  const [shownDoc, setShownDoc] = useState(docId);
  if (shownDoc !== docId) {
    setShownDoc(docId);
    setApplied({});
    setSelection(null);
  }

  const usableDocs = (docs.data ?? []).filter((d) => USABLE.has(d.status));
  const doc = usableDocs.find((d) => d.id === docId);
  const pagesQuery = usePages(docId, { enabled: Boolean(doc) });

  const previews = {
    fixed: useChunkPreview(docId, "fixed", applied.fixed),
    large: useChunkPreview(docId, "large", applied.large),
    semantic: useChunkPreview(docId, "semantic", applied.semantic),
  };

  const active = mode === "compare" ? strategies : strategies.filter((s) => s.name === mode);
  const runnable = active.filter((s) => s.available && formOf(s));

  function run() {
    setSelection(null);
    setApplied((a) => {
      const next = { ...a };
      for (const s of runnable) next[s.name] = toApiParams(formOf(s));
      return next;
    });
  }

  const loaded = active.map((s) => previews[s.name].data).filter(Boolean);
  const bins = buildBins(loaded);
  const yMax = bins ? Math.max(1, ...loaded.map((p) => Math.max(...histogram(p.chunks, bins).map((b) => b.count)))) : null;

  // Only models whose provider is usable here - never offer one that would fail or be swapped.
  const embeddingOptions = availableModels.options;

  return (
    <>
      <PageHeader
        title="Chunk Explorer"
        description="See how each strategy splits the same document. Every chunk keeps its exact character offsets and source pages — the same data citations and retrieval evaluation rely on. These are previews: nothing is stored or searchable until the document is indexed on its page (Vector indexing)."
      />

      <Card className="mb-4">
        <div className="flex flex-wrap items-end gap-4">
          <div className="w-full max-w-sm">
            <Field label="Document">
              <Select
                value={docId}
                onChange={(v) => setParams(v ? { doc: v } : {})}
                options={[{ value: "", label: usableDocs.length ? "Select a document…" : "No processed documents" }, ...usableDocs.map((d) => ({ value: d.id, label: d.filename }))]}
              />
            </Field>
          </div>
          <div>
            <span className="mb-1 block text-xs font-medium text-muted">View</span>
            <SegmentedControl
              label="Strategy view"
              value={mode}
              onChange={(m) => {
                setMode(m);
                setSelection(null);
              }}
              options={[{ value: "compare", label: "Compare all" }, ...strategies.map((s) => ({ value: s.name, label: s.label }))]}
            />
          </div>
          <Button variant="primary" onClick={run} disabled={!doc || !runnable.length}>
            Run chunking
          </Button>
        </div>

        {strategiesQ.error && <div className="mt-4"><ErrorState error={strategiesQ.error} /></div>}
        {strategies.length > 0 && (
          <div className={`mt-4 grid gap-4 ${mode === "compare" ? "lg:grid-cols-3" : "max-w-xl"}`}>
            {active.map((s) => (
              <div key={s.name} className="rounded-md border border-border p-3">
                <p className="mb-1 flex items-center gap-2 text-sm font-medium">
                  <span className="h-2.5 w-2.5 rounded-sm" style={{ background: STRATEGY_COLOR[s.name] }} aria-hidden />
                  {s.label}
                </p>
                <p className="mb-3 text-xs text-muted">{s.description}</p>
                {formOf(s) || !s.available ? (
                  <StrategyConfig strategy={s} value={formOf(s)} onChange={(v) => setForms((f) => ({ ...f, [s.name]: v }))} embeddingOptions={embeddingOptions} />
                ) : (
                  <Spinner />
                )}
              </div>
            ))}
          </div>
        )}
      </Card>

      {docs.isLoading && <Spinner />}
      {docs.error && <ErrorState error={docs.error} />}
      {docs.data && !usableDocs.length && (
        <EmptyState title="No processed documents">
          <Link to="/documents" className="text-accent hover:underline">
            Upload a document
          </Link>{" "}
          to explore its chunks.
        </EmptyState>
      )}
      {docs.data && usableDocs.length > 0 && !doc && <EmptyState title="Select a document to begin" />}

      {doc && (
        <div className="space-y-4">
          <WarningsPanel document={doc} />
          <div className={mode === "compare" ? "space-y-4" : "grid gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)]"}>
            <div className={mode === "compare" ? "grid gap-4 lg:grid-cols-3" : ""}>
              {active.map((s) => (
                <StrategyColumn
                  key={`${docId}-${s.name}`}
                  strategy={s}
                  color={STRATEGY_COLOR[s.name]}
                  query={previews[s.name]}
                  ran={Boolean(applied[s.name])}
                  bins={bins}
                  yMax={yMax}
                  paginated={doc.paginated !== false}
                  selectedId={selection ? `${selection.strategy}:${selection.index}` : null}
                  onSelect={(strategy, chunk) => setSelection({ strategy, index: chunk.index })}
                />
              ))}
            </div>
            {(mode !== "compare" || selection) && (
              <div className={mode === "compare" ? "" : "lg:sticky lg:top-0 lg:self-start"}>
                <PreviewPanel
                  docId={docId}
                  pagesQuery={pagesQuery}
                  selection={selection}
                  previews={previews}
                  strategies={strategies}
                  onClose={mode === "compare" ? () => setSelection(null) : null}
                />
              </div>
            )}
          </div>
        </div>
      )}
    </>
  );
}
