import { useState } from "react";
import { Button, Field, NumberInput, SegmentedControl, Select, TextInput } from "../ui/controls";
import { ErrorState } from "../ui/primitives";
import { useCreateExperiment, useCreateRetrievalMatrix, useEvaluationOptions } from "../../hooks/useEvaluation";
import { useIndexes } from "../../hooks/useIndexes";
import { splitRef, useRagOptions } from "../../hooks/useRag";
import { buildBody, parseKs } from "../../lib/experimentForm";
import { ANSWER_METRICS } from "../../lib/metrics";

/** Every catalog model is listed; unavailable ones say why (a run would fail with 503). */
function modelOptions(statuses = []) {
  return statuses.flatMap((p) =>
    p.models.map((m) => ({
      value: `${p.provider}/${m.model}`,
      label: `${m.label ?? m.model}${p.available ? "" : " — unavailable"}`,
    })),
  );
}

function indexLabel(i) {
  const p = i.chunking_params ?? {};
  const size = p.chunk_size ? ` ${p.chunk_size}/${p.chunk_overlap ?? 0}` : "";
  return `${i.chunking_strategy}${size} · ${i.embedding_model.split("/").pop()} · ${i.documents_indexed} doc(s)`;
}

export default function ExperimentForm({ datasets, initialDataset, onCreated }) {
  const { data: indexes = [] } = useIndexes();
  const { data: rag } = useRagOptions();
  const { data: opts } = useEvaluationOptions();
  const usableIndexes = indexes.filter((i) => i.documents_indexed > 0);
  const [s, setS] = useState(() => ({
    name: "",
    dataset_id: initialDataset ?? datasets[0]?.id ?? "",
    index_id: "",
    mode: "retrieval",
    // null = the configured default (Settings), resolved at render time below.
    method: null,
    top_k: null,
    candidate_k: null,
    rerank: null,
    reranker: "",
    k_values: null,
    llm: "",
    temperature: null,
    max_tokens: null,
    judge: "",
    allow_same_model: false,
    judge_metrics: null,
  }));
  const set = (patch) => setS((p) => ({ ...p, ...patch }));
  const create = useCreateExperiment();
  const matrix = useCreateRetrievalMatrix();
  const [result, setResult] = useState(null);

  // Defaults resolved at render time (no effects): explicit choices win.
  const indexId = s.index_id || usableIndexes[0]?.index_id || "";
  const llm = s.llm || rag?.default_llm || "";
  const judge = s.judge === "none" ? "" : s.judge || opts?.default_judge || "";
  const reranker = s.reranker || rag?.default_reranker || "";
  const judgeMetrics = s.judge_metrics ?? opts?.judge_metrics ?? [];
  const dr = rag?.defaults?.retrieval ?? {};
  const dg = rag?.defaults?.generation ?? {};
  const v = {
    method: s.method ?? dr.method ?? "hybrid",
    top_k: s.top_k ?? dr.top_k ?? 5,
    candidate_k: s.candidate_k ?? dr.candidate_k ?? 20,
    rerank: s.rerank ?? dr.rerank?.enabled ?? false,
    k_values: s.k_values ?? (opts?.default_k_values ?? [1, 3, 5]).join(", "),
    temperature: s.temperature ?? dg.temperature ?? 0,
    max_tokens: s.max_tokens ?? dg.max_tokens ?? 1024,
  };
  const resolved = { ...s, ...v, index_id: indexId, llm, judge, reranker, judge_metrics: judgeMetrics };
  const ks = parseKs(v.k_values);
  const sameModel = s.mode === "end_to_end" && judge && judge === llm;
  const valid = s.name.trim() && s.dataset_id && indexId && ks && (s.mode === "retrieval" || llm);
  const error = create.error ?? matrix.error;

  const submit = (e) => {
    e.preventDefault();
    create.mutate(buildBody(resolved), {
      onSuccess: (exp) => {
        setResult({ kind: "one", exp });
        onCreated?.(exp);
      },
    });
  };
  const createMatrix = () =>
    matrix.mutate(
      {
        name_prefix: s.name.trim() || "Retrieval matrix",
        dataset_id: s.dataset_id,
        index_id: indexId,
        k_values: ks,
        retrieval: { top_k: v.top_k, candidate_k: v.candidate_k, rerank: splitRef(reranker) },
      },
      { onSuccess: (list) => setResult({ kind: "matrix", list }) },
    );

  return (
    <form onSubmit={submit} className="space-y-4" aria-label="New experiment">
      <div className="grid gap-3 md:grid-cols-3">
        <Field label="Name">
          <TextInput aria-label="Experiment name" value={s.name} onChange={(v) => set({ name: v })} placeholder="e.g. hybrid vs dense" />
        </Field>
        <Field label="Dataset (a frozen snapshot is taken)">
          <Select
            aria-label="Dataset"
            value={s.dataset_id}
            onChange={(v) => set({ dataset_id: v })}
            options={datasets.map((d) => ({ value: d.id, label: `${d.name} · ${d.stats.questions} q · v${d.version}` }))}
          />
        </Field>
        <Field label="Index (chunking + embedding)">
          <Select
            aria-label="Index"
            value={indexId}
            onChange={(v) => set({ index_id: v })}
            options={usableIndexes.length ? usableIndexes.map((i) => ({ value: i.index_id, label: indexLabel(i) })) : [{ value: "", label: "No indexes yet" }]}
          />
        </Field>
      </div>

      <SegmentedControl
        label="Experiment type"
        value={s.mode}
        onChange={(v) => set({ mode: v })}
        options={[
          { value: "retrieval", label: "Retrieval only (no LLM calls)" },
          { value: "end_to_end", label: "End-to-end (generation + judge)" },
        ]}
      />

      <fieldset className="grid gap-3 md:grid-cols-5">
        <legend className="mb-1 text-xs font-semibold uppercase tracking-wide text-muted">Retrieval</legend>
        <Field label="Method">
          <Select
            aria-label="Retrieval method"
            value={v.method}
            onChange={(v) => set({ method: v })}
            options={[
              { value: "dense", label: "Dense" },
              { value: "bm25", label: "BM25" },
              { value: "hybrid", label: "Hybrid (RRF)" },
            ]}
          />
        </Field>
        <Field label="Top-K (final)">
          <NumberInput aria-label="Top-K" min={1} max={50} value={v.top_k} onChange={(v) => set({ top_k: v })} />
        </Field>
        <Field label="Candidates / retriever">
          <NumberInput aria-label="Candidates" min={1} max={200} value={v.candidate_k} onChange={(v) => set({ candidate_k: v })} />
        </Field>
        <Field label="Reranking">
          <Select
            aria-label="Reranking"
            value={v.rerank ? "on" : "off"}
            onChange={(v) => set({ rerank: v === "on" })}
            options={[
              { value: "off", label: "Off" },
              { value: "on", label: "Cross-encoder" },
            ]}
          />
        </Field>
        <Field label="Metrics @k" hint={ks ? "k > top-k is dropped" : "e.g. 1, 3, 5"}>
          <TextInput aria-label="k values" value={v.k_values} onChange={(v) => set({ k_values: v })} />
        </Field>
        {v.rerank && (
          <Field label="Reranker model">
            <Select aria-label="Reranker model" value={reranker} onChange={(v) => set({ reranker: v })} options={modelOptions(rag?.rerankers)} />
          </Field>
        )}
      </fieldset>

      {s.mode === "end_to_end" && (
        <fieldset className="grid gap-3 md:grid-cols-4">
          <legend className="mb-1 text-xs font-semibold uppercase tracking-wide text-muted">Generation & judge</legend>
          <Field label="Generator LLM">
            <Select aria-label="Generator LLM" value={llm} onChange={(v) => set({ llm: v })} options={modelOptions(rag?.llm)} />
          </Field>
          <Field label="Temperature">
            <NumberInput aria-label="Temperature" min={0} max={2} step={0.1} value={v.temperature} onChange={(v) => set({ temperature: v })} />
          </Field>
          <Field label="Max tokens">
            <NumberInput aria-label="Max tokens" min={16} max={8192} value={v.max_tokens} onChange={(v) => set({ max_tokens: v })} />
          </Field>
          <Field label="Judge model (separate from the generator)">
            <Select
              aria-label="Judge model"
              value={judge || "none"}
              onChange={(v) => set({ judge: v })}
              options={[{ value: "none", label: "No judge (no LLM-judged metrics)" }, ...modelOptions(rag?.llm)]}
            />
          </Field>
          {judge && (
            <div className="md:col-span-4">
              <p className="mb-1 text-xs font-medium text-muted">Judge metrics</p>
              <div className="flex flex-wrap gap-x-4 gap-y-1">
                {(opts?.judge_metrics ?? []).map((m) => (
                  <label key={m} className="flex items-center gap-1.5 text-sm" title={ANSWER_METRICS[m]?.help}>
                    <input
                      type="checkbox"
                      checked={judgeMetrics.includes(m)}
                      onChange={(e) =>
                        set({ judge_metrics: e.target.checked ? [...judgeMetrics, m] : judgeMetrics.filter((x) => x !== m) })
                      }
                    />
                    {ANSWER_METRICS[m]?.label ?? m}
                  </label>
                ))}
              </div>
            </div>
          )}
          {sameModel && (
            <label className="flex items-center gap-2 text-xs text-warning md:col-span-4">
              <input type="checkbox" checked={s.allow_same_model} onChange={(e) => set({ allow_same_model: e.target.checked })} />
              The judge is the generator model. Accept self-evaluation bias (recorded with the results)?
            </label>
          )}
        </fieldset>
      )}

      {error && <ErrorState error={error} />}
      {result?.kind === "one" && (
        <p className="text-sm" role="status">
          {result.exp.reused
            ? `An identical configuration already exists: “${result.exp.name}” (nothing duplicated).`
            : `Created “${result.exp.name}” (config ${result.exp.config_hash.slice(0, 8)}).`}
          {result.exp.warnings.map((w) => (
            <span key={w} className="block text-xs text-warning">
              {w}
            </span>
          ))}
        </p>
      )}
      {result?.kind === "matrix" && (
        <p className="text-sm" role="status">
          Retrieval matrix: {result.list.filter((e) => !e.reused).length} new, {result.list.filter((e) => e.reused).length} already
          existed. Run them, then compare in Analytics.
        </p>
      )}
      <div className="flex flex-wrap justify-end gap-2">
        <Button
          onClick={createMatrix}
          disabled={!s.dataset_id || !indexId || !ks || matrix.isPending}
          title="Dense, BM25 and Hybrid, each with and without reranking: 6 retrieval-only experiments that differ in one factor"
        >
          Create retrieval matrix (6)
        </Button>
        <Button type="submit" variant="primary" disabled={!valid || (sameModel && !s.allow_same_model) || create.isPending}>
          Create experiment
        </Button>
      </div>
    </form>
  );
}
