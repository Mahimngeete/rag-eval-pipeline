/** Pure helpers for the experiment form: k-value parsing and the API request body. */
import { splitRef } from "../hooks/useRag";

export function parseKs(text) {
  const ks = text.split(/[,\s]+/).filter(Boolean).map(Number);
  return ks.length && ks.every((k) => Number.isInteger(k) && k >= 1 && k <= 100) ? [...new Set(ks)].sort((a, b) => a - b) : null;
}

export function buildBody(s) {
  const ks = parseKs(s.k_values);
  const rr = splitRef(s.reranker);
  const retrieval = {
    method: s.method,
    top_k: s.top_k,
    candidate_k: s.candidate_k,
    rerank: s.rerank ? { enabled: true, provider: rr.provider, model: rr.model } : { enabled: false },
  };
  const body = { name: s.name, dataset_id: s.dataset_id, index_id: s.index_id, mode: s.mode, retrieval, k_values: ks };
  if (s.mode === "end_to_end") {
    const g = splitRef(s.llm);
    body.generation = { provider: g.provider, model: g.model, temperature: s.temperature, max_tokens: s.max_tokens };
    if (s.judge) {
      const j = splitRef(s.judge);
      body.judge = { provider: j.provider, model: j.model, allow_same_model: s.allow_same_model };
      body.judge_metrics = s.judge_metrics;
    }
  }
  return body;
}
