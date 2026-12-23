// Editable settings: field definitions and pure helpers (validated again by the backend).

export function getPath(obj, path) {
  return path.split(".").reduce((o, k) => (o == null ? undefined : o[k]), obj);
}

export function unflatten(flat) {
  const out = {};
  for (const [path, value] of Object.entries(flat)) {
    const keys = path.split(".");
    let node = out;
    for (const k of keys.slice(0, -1)) node = node[k] ??= {};
    node[keys.at(-1)] = value;
  }
  return out;
}

export const fieldId = (f) => `${f.section}:${f.key}`;

/** Text shown in an input for a stored value. */
export function toInput(field, value) {
  if (field.type === "kvalues") return (value ?? []).join(", ");
  if (field.type === "json") return JSON.stringify(value ?? null);
  if (field.type === "bool") return Boolean(value);
  if (value == null) return "";
  return value;
}

/** Parse an input back to the stored value; returns { value } or { error }. */
export function fromInput(field, input) {
  switch (field.type) {
    case "number":
      if (input === "" || input == null) return field.nullable ? { value: null } : { error: "Required" };
      if (Number.isNaN(Number(input))) return { error: "Not a number" };
      return { value: Number(input) };
    case "kvalues": {
      const parts = String(input)
        .split(/[,\s]+/)
        .filter(Boolean);
      const ks = parts.map(Number);
      if (!ks.length || ks.some((k) => !Number.isInteger(k) || k < 1 || k > 100))
        return { error: "Whole numbers from 1 to 100, e.g. 1, 3, 5, 10" };
      return { value: [...new Set(ks)].sort((a, b) => a - b) };
    }
    case "json":
      try {
        return { value: JSON.parse(input) };
      } catch {
        return { error: "Not valid JSON" };
      }
    case "bool":
      return { value: Boolean(input) };
    default:
      return { value: input };
  }
}

export const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

/** Changed fields grouped by section: { section: nested values }. */
export function changesBySection(fields, edits) {
  const flat = {};
  for (const f of fields) {
    const id = fieldId(f);
    if (!(id in edits)) continue;
    (flat[f.section] ??= {})[f.key] = edits[id];
  }
  return Object.fromEntries(Object.entries(flat).map(([s, v]) => [s, unflatten(v)]));
}

export function modelOptions(catalog, kind, providers) {
  const status = new Map((providers?.models ?? []).map((m) => [`${m.kind}:${m.provider}/${m.model}`, m]));
  return (catalog?.[kind] ?? []).map((e) => {
    const ref = `${e.provider}/${e.model}`;
    const st = status.get(`${kind}:${ref}`);
    const suffix = st && !st.available ? " — unavailable" : "";
    const name = e.label ?? e.model;
    // Catalog labels often name the provider already ("Llama 3.3 70B (Groq)").
    const provider = name.toLowerCase().includes(e.provider.toLowerCase()) ? "" : ` (${e.provider})`;
    return { value: ref, label: `${name}${provider}${suffix}` };
  });
}

const PERCENT = "Similarity 0–1 (cosine); empty = no threshold";

export const RETRIEVAL_FIELDS = [
  {
    section: "retrieval",
    key: "method",
    label: "Default method",
    type: "select",
    options: [
      { value: "dense", label: "Dense (embeddings)" },
      { value: "bm25", label: "BM25 (keywords)" },
      { value: "hybrid", label: "Hybrid (RRF)" },
    ],
  },
  { section: "retrieval", key: "top_k", label: "Top-K (chunks to the LLM)", type: "number", min: 1, max: 50 },
  { section: "retrieval", key: "candidate_k", label: "Candidates per retriever", type: "number", min: 1, max: 200 },
  {
    section: "retrieval",
    key: "similarity_threshold",
    label: "Similarity threshold",
    type: "number",
    nullable: true,
    min: -1,
    max: 1,
    step: 0.05,
    hint: PERCENT,
  },
  { section: "retrieval", key: "hybrid.rrf_k", label: "RRF k", type: "number", min: 1, max: 1000, hint: "Σ w/(k + rank)" },
  { section: "retrieval", key: "hybrid.dense_weight", label: "Dense weight (RRF)", type: "number", min: 0, max: 10, step: 0.1 },
  { section: "retrieval", key: "hybrid.bm25_weight", label: "BM25 weight (RRF)", type: "number", min: 0, max: 10, step: 0.1 },
  { section: "retrieval", key: "rerank.enabled", label: "Rerank by default", type: "bool" },
  {
    section: "retrieval",
    key: "rerank.candidate_count",
    label: "Rerank candidates",
    type: "number",
    min: 1,
    max: 200,
    hint: "Fused candidates scored by the cross-encoder",
  },
];

export const GENERATION_FIELDS = [
  { section: "generation", key: "temperature", label: "Temperature", type: "number", min: 0, max: 2, step: 0.1 },
  { section: "generation", key: "max_tokens", label: "Max output tokens", type: "number", min: 16, max: 8192 },
  {
    section: "generation",
    key: "max_context_chars",
    label: "Context budget (characters)",
    type: "number",
    min: 500,
    max: 200000,
    hint: "Chunks beyond this budget are skipped (and reported)",
  },
  {
    section: "conversation",
    key: "query_rewrite",
    label: "Query rewriting",
    type: "select",
    options: [
      { value: "auto", label: "Auto (only with history)" },
      { value: "always", label: "Always" },
      { value: "never", label: "Never" },
    ],
  },
  { section: "conversation", key: "history_turns", label: "History turns", type: "number", min: 0, max: 20 },
];

export const EVALUATION_FIELDS = [
  { section: "evaluation", key: "judge_temperature", label: "Judge temperature", type: "number", min: 0, max: 1, step: 0.1 },
  { section: "evaluation", key: "judge_max_tokens", label: "Judge max tokens", type: "number", min: 256, max: 8192 },
  {
    section: "evaluation",
    key: "k_values",
    label: "Metric cut-offs (k)",
    type: "kvalues",
    hint: "Retrieval metrics@k; k above an experiment's top-k is dropped",
  },
];

const SPLITTER = (strategy) => [
  { section: "chunking", key: `${strategy}.chunk_size`, label: "Chunk size (characters)", type: "number", min: 50 },
  { section: "chunking", key: `${strategy}.chunk_overlap`, label: "Overlap (characters)", type: "number", min: 0 },
  {
    section: "chunking",
    key: `${strategy}.separators`,
    label: "Separators (JSON list, tried in order)",
    type: "json",
    wide: true,
  },
];

export const CHUNKING_GROUPS = [
  ["Fixed-size", SPLITTER("fixed")],
  ["Large chunks", SPLITTER("large")],
  [
    "Semantic",
    [
      {
        section: "chunking",
        key: "semantic.breakpoint_threshold_type",
        label: "Breakpoint threshold",
        type: "select",
        options: [
          { value: "percentile", label: "Percentile" },
          { value: "standard_deviation", label: "Standard deviation" },
          { value: "interquartile", label: "Interquartile" },
        ],
      },
      { section: "chunking", key: "semantic.breakpoint_threshold_amount", label: "Threshold amount", type: "number", step: 0.5 },
      { section: "chunking", key: "semantic.buffer_size", label: "Sentence window", type: "number", min: 0, hint: "Neighbouring sentences embedded together" },
      { section: "chunking", key: "semantic.min_chunk_chars", label: "Minimum chunk (characters)", type: "number", min: 1 },
      { section: "chunking", key: "semantic.max_chunk_chars", label: "Maximum chunk (characters)", type: "number", min: 1 },
    ],
  ],
];

export const DEFAULT_STRATEGY_FIELD = {
  section: "chunking",
  key: "default_strategy",
  label: "Default strategy",
  type: "select",
  options: [
    { value: "fixed", label: "Fixed-size" },
    { value: "large", label: "Large chunks" },
    { value: "semantic", label: "Semantic" },
  ],
};
