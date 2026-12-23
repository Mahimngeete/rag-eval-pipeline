import { Field, NumberInput, SegmentedControl, Select } from "../ui/controls";
import { Badge, Spinner } from "../ui/primitives";
import { useIndexDetail } from "../../hooks/useRag";

function Section({ title, children, aside }) {
  return (
    <fieldset className="space-y-3 border-t border-border pt-4 first:border-t-0 first:pt-0">
      <legend className="flex w-full items-center justify-between text-xs font-semibold uppercase tracking-wide text-muted">
        {title}
        {aside}
      </legend>
      {children}
    </fieldset>
  );
}

function Toggle({ checked, onChange, label, disabled }) {
  return (
    <label className={`flex items-center gap-2 text-sm ${disabled ? "opacity-50" : ""}`}>
      <input type="checkbox" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      {label}
    </label>
  );
}

export function indexLabel(i) {
  const p = i.chunking_params ?? {};
  const size = p.chunk_size ? ` ${p.chunk_size}/${p.chunk_overlap}` : "";
  return `${i.embedding_model.split("/").pop()} · ${i.chunking_strategy}${size} · ${i.distance_metric} · ${i.documents_indexed} doc${i.documents_indexed === 1 ? "" : "s"}`;
}

function DocumentFilter({ indexId, documentsIndexed, value, onChange }) {
  const { data, isLoading } = useIndexDetail(indexId, documentsIndexed);
  if (!indexId) return null;
  if (isLoading) return <Spinner label="Loading documents" />;
  const docs = (data?.documents ?? []).filter((d) => d.status === "indexed");
  const selected = value ?? docs.map((d) => d.document_id);
  const toggle = (id, on) => {
    const next = on ? [...selected, id] : selected.filter((x) => x !== id);
    onChange(next.length === docs.length ? null : next);
  };
  return (
    <div>
      <p className="mb-1 text-xs text-muted">Documents ({value ? `${value.length} of ${docs.length}` : `all ${docs.length}`})</p>
      <ul className="max-h-32 space-y-1 overflow-y-auto" aria-label="Document filter">
        {docs.map((d) => (
          <li key={d.document_id}>
            <label className="flex items-center gap-2 text-sm">
              <input
                type="checkbox"
                checked={selected.includes(d.document_id)}
                disabled={selected.length === 1 && selected.includes(d.document_id)}
                onChange={(e) => toggle(d.document_id, e.target.checked)}
              />
              <span className="truncate" title={d.filename}>
                {d.filename}
              </span>
            </label>
          </li>
        ))}
      </ul>
    </div>
  );
}

export default function ConfigPanel({ cfg, set, indexes, llmOptions, rerankerOptions, llmStatus, rerankerStatus }) {
  const usable = indexes.filter((i) => i.documents_indexed > 0);
  const llmReasons = llmStatus.filter((p) => !p.available && p.reason);
  const rerankReason = rerankerStatus.find((p) => !p.available)?.reason;

  return (
    <div className="space-y-4">
      <Section title="Data">
        <Field label="Embedding model / index">
          <Select
            aria-label="Vector index"
            value={cfg.indexId}
            onChange={(v) => set({ indexId: v, documentIds: null })}
            // Only indexes with fully indexed documents; the Playground always selects one of them.
            options={
              usable.length
                ? usable.map((i) => ({ value: i.index_id, label: indexLabel(i) }))
                : [{ value: "", label: "No indexed documents" }]
            }
          />
        </Field>
        <DocumentFilter
          indexId={cfg.indexId}
          documentsIndexed={usable.find((i) => i.index_id === cfg.indexId)?.documents_indexed}
          value={cfg.documentIds}
          onChange={(v) => set({ documentIds: v })}
        />
      </Section>

      <Section title="Retrieval">
        <SegmentedControl
          label="Retrieval method"
          value={cfg.method}
          onChange={(v) => set({ method: v })}
          options={[
            { value: "dense", label: "Dense" },
            { value: "bm25", label: "BM25" },
            { value: "hybrid", label: "Hybrid" },
          ]}
        />
        <div className="grid grid-cols-2 gap-3">
          <Field label="Top-K (final)">
            <NumberInput aria-label="Top-K" value={cfg.top_k} min={1} max={50} onChange={(v) => set({ top_k: v || 1 })} />
          </Field>
          <Field label="Candidates / retriever">
            <NumberInput aria-label="Candidates per retriever" value={cfg.candidate_k} min={1} max={200} onChange={(v) => set({ candidate_k: v || 1 })} />
          </Field>
        </div>
        {cfg.method !== "bm25" && (
          <div className="flex items-end gap-3">
            <Toggle checked={cfg.thresholdOn} onChange={(v) => set({ thresholdOn: v })} label="Min similarity" />
            <NumberInput
              aria-label="Similarity threshold"
              value={cfg.similarity_threshold}
              step={0.05}
              min={-1}
              max={1}
              disabled={!cfg.thresholdOn}
              onChange={(v) => set({ similarity_threshold: v })}
            />
          </div>
        )}
        {cfg.method === "hybrid" && (
          <div className="grid grid-cols-3 gap-2">
            <Field label="RRF k">
              <NumberInput aria-label="RRF k" value={cfg.rrf_k} min={1} max={1000} onChange={(v) => set({ rrf_k: v || 1 })} />
            </Field>
            <Field label="Dense w">
              <NumberInput aria-label="Dense weight" value={cfg.dense_weight} min={0} max={10} step={0.1} onChange={(v) => set({ dense_weight: v })} />
            </Field>
            <Field label="BM25 w">
              <NumberInput aria-label="BM25 weight" value={cfg.bm25_weight} min={0} max={10} step={0.1} onChange={(v) => set({ bm25_weight: v })} />
            </Field>
          </div>
        )}
      </Section>

      <Section title="Reranking" aside={cfg.rerankOn ? <Badge tone="accent">on</Badge> : <Badge>off</Badge>}>
        <Toggle checked={cfg.rerankOn} disabled={!rerankerOptions.length} onChange={(v) => set({ rerankOn: v })} label="Cross-encoder reranking" />
        {!rerankerOptions.length && (
          <p className="text-xs text-warning">
            {cfg.rerankDefaultUnavailable ? "Reranking is on by default, but " : ""}no reranker is available{rerankReason ? `: ${rerankReason}` : ""}.
          </p>
        )}
        {cfg.rerankOn && (
          <div className="grid grid-cols-[1fr_96px] gap-3">
            <Field label="Reranker">
              <Select aria-label="Reranker model" value={cfg.rerankerRef} onChange={(v) => set({ rerankerRef: v })} options={rerankerOptions} />
            </Field>
            <Field label="Rerank top">
              <NumberInput aria-label="Rerank candidates" value={cfg.rerankCandidates} min={1} max={200} onChange={(v) => set({ rerankCandidates: v || 1 })} />
            </Field>
          </div>
        )}
      </Section>

      <Section title="Generation">
        <Field label="LLM">
          <Select
            aria-label="LLM"
            value={cfg.llmRef}
            disabled={!llmOptions.length}
            onChange={(v) => set({ llmRef: v })}
            options={llmOptions.length ? llmOptions : [{ value: "", label: "No LLM available" }]}
          />
        </Field>
        {llmReasons.map((p) => (
          <p key={p.provider} className="text-xs text-muted">
            <span className="font-mono">{p.provider}</span>: {p.reason}
          </p>
        ))}
        <div className="grid grid-cols-2 gap-3">
          <Field label="Temperature">
            <NumberInput aria-label="Temperature" value={cfg.temperature} min={0} max={2} step={0.1} onChange={(v) => set({ temperature: v })} />
          </Field>
          <Field label="Max tokens">
            <NumberInput aria-label="Max tokens" value={cfg.max_tokens} min={16} max={8192} step={64} onChange={(v) => set({ max_tokens: v || 16 })} />
          </Field>
        </div>
        <Field label="Query rewriting">
          <Select
            aria-label="Query rewriting"
            value={cfg.query_rewrite}
            onChange={(v) => set({ query_rewrite: v })}
            options={[
              { value: "auto", label: "Auto (follow-ups only)" },
              { value: "always", label: "Always" },
              { value: "never", label: "Never" },
            ]}
          />
        </Field>
      </Section>
    </div>
  );
}
