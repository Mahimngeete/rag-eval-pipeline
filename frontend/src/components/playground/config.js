import { splitRef } from "../../lib/modelRef";

/** Playground form state, initialised from the server's defaults (configs/presets.yaml). */
export function initialConfig(options, { llmOptions, rerankerOptions }) {
  const r = options.defaults.retrieval;
  const g = options.defaults.generation ?? {};
  const defaultLlm = options.default_llm;
  const defaultReranker = options.default_reranker;
  const llmAvailable = llmOptions.some((o) => o.value === defaultLlm);
  const rerankerAvailable = rerankerOptions.some((o) => o.value === defaultReranker);
  return {
    indexId: "",
    documentIds: null, // null = every document in the index
    method: r.method,
    top_k: r.top_k,
    candidate_k: r.candidate_k,
    thresholdOn: r.similarity_threshold != null,
    similarity_threshold: r.similarity_threshold ?? 0.3,
    rrf_k: r.rrf_k,
    dense_weight: r.dense_weight,
    bm25_weight: r.bm25_weight,
    // The default may be "on", but only if a reranker can actually run here.
    rerankOn: r.rerank.enabled && rerankerAvailable,
    rerankDefaultUnavailable: r.rerank.enabled && !rerankerAvailable,
    rerankerRef: rerankerAvailable ? defaultReranker : rerankerOptions[0]?.value ?? "",
    rerankCandidates: r.rerank.candidate_count,
    llmRef: llmAvailable ? defaultLlm : llmOptions[0]?.value ?? "",
    temperature: g.temperature ?? 0,
    max_tokens: g.max_tokens ?? 1024,
    query_rewrite: g.query_rewrite ?? "auto",
  };
}

export function retrievalBody(cfg) {
  const reranker = splitRef(cfg.rerankerRef);
  return {
    method: cfg.method,
    top_k: cfg.top_k,
    candidate_k: Math.max(cfg.candidate_k, cfg.top_k),
    similarity_threshold: cfg.thresholdOn ? cfg.similarity_threshold : null,
    rrf_k: cfg.rrf_k,
    dense_weight: cfg.dense_weight,
    bm25_weight: cfg.bm25_weight,
    document_ids: cfg.documentIds,
    rerank: cfg.rerankOn
      ? { enabled: true, provider: reranker.provider, model: reranker.model, candidate_count: Math.max(cfg.rerankCandidates, cfg.top_k) }
      : { enabled: false },
  };
}

export function generationBody(cfg) {
  const llm = splitRef(cfg.llmRef);
  return {
    provider: llm.provider,
    model: llm.model,
    temperature: cfg.temperature,
    max_tokens: cfg.max_tokens,
    query_rewrite: cfg.query_rewrite,
  };
}

export const METHOD_LABEL = { dense: "Dense", bm25: "BM25", hybrid: "Hybrid (RRF)" };
