import { useState } from "react";
import StrategyConfig from "../chunks/StrategyConfig";
import { toApiParams } from "../chunks/strategyMeta";
import { Button, Field, Select } from "../ui/controls";
import { Badge, EmptyState, ErrorState, Spinner } from "../ui/primitives";
import { useStrategies } from "../../hooks/useChunks";
import {
  INDEX_ACTIVE,
  useAvailableEmbeddingOptions,
  useDocumentIndexes,
  useIndexDocument,
  useIndexes,
} from "../../hooks/useIndexes";
import { formatDate, formatNumber } from "../../lib/format";
import { splitRef } from "../../lib/modelRef";

const STATUS_TONE = { indexed: "ok", failed: "error", queued: "accent", indexing: "accent" };

function IndexStatusBadge({ status }) {
  return <Badge tone={STATUS_TONE[status] ?? "neutral"}>{status}</Badge>;
}

function Stat({ label, value }) {
  return (
    <div>
      <dt className="text-[11px] uppercase tracking-wide text-muted">{label}</dt>
      <dd className="font-mono text-sm">{value}</dd>
    </div>
  );
}

function EntryRow({ entry, index }) {
  const s = entry.stats ?? {};
  const perChunk = entry.embed_ms != null && entry.chunk_count ? entry.embed_ms / entry.chunk_count : null;
  return (
    <li className="rounded-md border border-border p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="min-w-0">
          <p className="truncate text-sm font-medium">
            {index ? `${index.embedding_provider} · ${index.embedding_model}` : entry.index_id}
          </p>
          {index && (
            <p className="font-mono text-xs text-muted">
              {index.chunking_strategy} chunking · {index.embedding_dimension}d · {index.distance_metric} ·{" "}
              <span title="Content-addressed index id">{entry.index_id}</span>
            </p>
          )}
        </div>
        <IndexStatusBadge status={entry.status} />
      </div>
      {INDEX_ACTIVE.has(entry.status) && <div className="mt-2"><Spinner label="Embedding chunks…" /></div>}
      {entry.status === "failed" && entry.error && (
        <p className="mt-2 rounded bg-danger/10 px-2 py-1.5 text-xs text-danger">
          {entry.error}
          {s.error_code && <span className="ml-1 font-mono text-muted">({s.error_code})</span>}
        </p>
      )}
      {entry.status === "indexed" && (
        <dl className="mt-3 grid grid-cols-3 gap-3 sm:grid-cols-6">
          <Stat label="Chunks" value={formatNumber(entry.chunk_count)} />
          <Stat label="Embed" value={`${formatNumber(entry.embed_ms, 0)} ms`} />
          <Stat label="Per chunk" value={perChunk != null ? `${formatNumber(perChunk, 2)} ms` : "—"} />
          <Stat label="Cache hits" value={`${s.cache_hits ?? 0} / ${(s.cache_hits ?? 0) + (s.cache_misses ?? 0)}`} />
          <Stat label="Batches" value={s.batches ?? "—"} />
          <Stat label="Updated" value={<span className="font-sans text-xs">{formatDate(entry.updated_at)}</span>} />
        </dl>
      )}
    </li>
  );
}

/**
 * Index the document with a chosen chunking + embedding configuration. Identical
 * configurations are reused by the backend (nothing is re-embedded); the response says so.
 */
export default function IndexPanel({ docId }) {
  const strategiesQ = useStrategies();
  const models = useAvailableEmbeddingOptions();
  const entries = useDocumentIndexes(docId);
  const all = useIndexes();
  const mutation = useIndexDocument(docId);

  const [chosenStrategy, setStrategy] = useState(null);
  const [forms, setForms] = useState({});
  const [chosenModel, setModelKey] = useState("");
  const [distance, setDistance] = useState("cosine");
  const [force, setForce] = useState(false);

  const strategies = strategiesQ.data?.strategies ?? [];
  const strategy = chosenStrategy ?? strategiesQ.data?.default_strategy ?? "fixed"; // Settings default
  // Derived, not synced in effects: server defaults until the user edits; first available model.
  const formFor = (name) => forms[name] ?? strategies.find((s) => s.name === name)?.defaults;
  const modelKey = chosenModel || models.options[0]?.value || "";

  if (strategiesQ.isLoading || models.isLoading) return <Spinner />;
  if (strategiesQ.error) return <ErrorState error={strategiesQ.error} />;
  if (models.error) return <ErrorState error={models.error} />;

  const current = strategies.find((s) => s.name === strategy);
  const indexById = Object.fromEntries((all.data ?? []).map((i) => [i.index_id, i]));
  const noModels = models.options.length === 0;
  const result = mutation.data;

  const submit = () =>
    mutation.mutate({
      chunking: { strategy, params: formFor(strategy) ? toApiParams(formFor(strategy)) : null },
      embedding: splitRef(modelKey),
      distance_metric: distance,
      force,
    });

  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,380px)_1fr]">
      <div className="space-y-3">
        {noModels ? (
          <EmptyState title="No embedding provider available">
            Enable a provider on the backend (see Settings → Embedding providers).
          </EmptyState>
        ) : (
          <>
            <Field label="Embedding model">
              <Select value={modelKey} onChange={setModelKey} options={models.options} aria-label="Embedding model" />
            </Field>
            <div className="grid grid-cols-2 gap-3">
              <Field label="Chunking strategy">
                <Select
                  value={strategy}
                  onChange={setStrategy}
                  aria-label="Chunking strategy"
                  options={strategies.map((s) => ({ value: s.name, label: s.label ?? s.name, disabled: !s.available }))}
                />
              </Field>
              <Field label="Distance">
                <Select
                  value={distance}
                  onChange={setDistance}
                  aria-label="Distance metric"
                  options={[
                    { value: "cosine", label: "Cosine" },
                    { value: "l2", label: "L2 (Euclidean)" },
                    { value: "ip", label: "Inner product" },
                  ]}
                />
              </Field>
            </div>
            {current && formFor(strategy) && (
              <StrategyConfig
                strategy={current}
                value={formFor(strategy)}
                onChange={(v) => setForms((f) => ({ ...f, [strategy]: v }))}
                embeddingOptions={models.options}
              />
            )}
            <label className="flex items-center gap-2 text-sm">
              <input type="checkbox" checked={force} onChange={(e) => setForce(e.target.checked)} />
              Re-index even if this exact configuration is already indexed
            </label>
            <Button variant="primary" onClick={submit} disabled={mutation.isPending || !modelKey || !current?.available}>
              {mutation.isPending ? "Indexing…" : "Index document"}
            </Button>
            {mutation.isError && <ErrorState error={mutation.error} />}
            {result?.reused && (
              <p role="status" className="rounded-md bg-success/10 px-3 py-2 text-sm text-success">
                Already indexed with this exact configuration — reused {formatNumber(result.entry.chunk_count)} vectors, nothing
                was re-embedded.
              </p>
            )}
          </>
        )}
      </div>
      <div>
        <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted">Indexes containing this document</h3>
        {entries.isLoading && <Spinner />}
        {entries.error && <ErrorState error={entries.error} />}
        {entries.data?.length === 0 && (
          <EmptyState title="Not indexed yet">Choose a configuration and index the document to make it searchable.</EmptyState>
        )}
        {entries.data?.length > 0 && (
          <ul className="space-y-2">
            {entries.data.map((e) => (
              <EntryRow key={e.index_id} entry={e} index={indexById[e.index_id]} />
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
