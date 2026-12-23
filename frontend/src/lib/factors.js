/**
 * Configuration factors (mirrors backend app/services/experiments/compare.py FACTORS).
 * Used to find *controlled* comparisons: runs whose configurations differ in one factor.
 */
const FACTORS = [
  ["index.chunking", "chunking"],
  ["index.embedding", "embedding_model"],
  ["index.distance_metric", "embedding_model"],
  ["index.index_id", "index"],
  ["corpus", "corpus"],
  ["retrieval.method", "retrieval_method"],
  ["retrieval.rerank", "reranking"],
  ["retrieval.top_k", "top_k"],
  ["retrieval.document_ids", "corpus"],
  ["retrieval.", "retrieval_params"],
  ["generation.provider", "llm"],
  ["generation.model", "llm"],
  ["generation.params", "llm"],
  ["generation.", "generation_params"],
  ["prompt_versions.answer", "prompt"],
  ["prompt_versions.rewrite", "prompt"],
  ["prompt_versions.judge", "judge"],
  ["judge", "judge"],
  ["judge_metrics", "metric_settings"],
  ["k_values", "metric_settings"],
  ["mode", "mode"],
];
const NON_CAUSAL = new Set(["judge", "metric_settings", "index"]);

export const FACTOR_LABEL = {
  chunking: "Chunking strategy",
  embedding_model: "Embedding model",
  retrieval_method: "Retrieval method",
  reranking: "Reranking",
  top_k: "Top-K",
  retrieval_params: "Retrieval parameters",
  llm: "LLM",
  generation_params: "Generation parameters",
  prompt: "Prompt version",
  corpus: "Document set",
  mode: "Experiment type",
  judge: "Judge",
  metric_settings: "Metric settings",
  index: "Index",
  other: "Other",
};

export function flatten(obj, prefix = "") {
  if (obj && typeof obj === "object" && !Array.isArray(obj)) {
    return Object.entries(obj).reduce((acc, [k, v]) => ({ ...acc, ...flatten(v, `${prefix}${k}.`) }), {});
  }
  return { [prefix.replace(/\.$/, "")]: obj };
}

export function factorOf(key) {
  return FACTORS.find(([p]) => key.startsWith(p))?.[1] ?? "other";
}

/** Causal factors in which two configurations differ. */
export function differingFactors(a, b) {
  const fa = flatten(a);
  const fb = flatten(b);
  const keys = new Set([...Object.keys(fa), ...Object.keys(fb)]);
  const out = new Set();
  for (const k of keys) {
    if (JSON.stringify(fa[k]) !== JSON.stringify(fb[k])) out.add(factorOf(k));
  }
  return [...out].filter((f) => !NON_CAUSAL.has(f));
}

/**
 * For an anchor run, group other finished runs on the same questions + corpus by the single
 * factor they change: { chunking: [run, ...], llm: [...] }. Runs differing in 0 factors are
 * repeat runs ("reproducibility"); runs differing in 2+ are left out (confounded).
 */
export function controlledComparisons(anchor, runs) {
  const groups = {};
  for (const r of runs) {
    if (r.id === anchor.id || r.experiment.dataset_hash !== anchor.experiment.dataset_hash) continue;
    const f = differingFactors(anchor.experiment.configuration, r.experiment.configuration);
    const key = f.length === 0 ? "reproducibility" : f.length === 1 ? f[0] : null;
    if (key && key !== "corpus") (groups[key] ??= []).push(r);
  }
  return groups;
}
