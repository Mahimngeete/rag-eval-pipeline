/** Labels, definitions and formatting for evaluation metrics (shared by every eval view). */

export const RETRIEVAL_METRICS = [
  { key: "hit", label: "Hit rate", help: "Share of questions with ≥1 relevant chunk in the top k" },
  { key: "precision", label: "Precision", help: "Relevant chunks in the top k ÷ k" },
  { key: "recall", label: "Recall", help: "Relevant chunks in the top k ÷ all relevant chunks in the corpus" },
  { key: "evidence_recall", label: "Evidence recall", help: "Labelled pages covered by the top k ÷ labelled pages (chunking-independent)" },
  { key: "mrr", label: "MRR", help: "1 ÷ rank of the first relevant chunk (0 if none in the top k)" },
  { key: "map", label: "MAP", help: "Average precision at each relevant rank ÷ min(R, k)" },
  { key: "ndcg", label: "NDCG", help: "Graded: DCG ÷ ideal DCG, gain 2^grade − 1" },
];

export const ANSWER_METRICS = {
  faithfulness: { label: "Faithfulness", help: "Share of the answer's claims supported by the retrieved context (not correctness)" },
  answer_relevancy: { label: "Answer relevancy", help: "How directly the answer addresses the question (judge, 1–5 scaled to 0–1)" },
  context_precision: { label: "Context precision", help: "Rank-aware share of retrieved sources useful for the reference answer" },
  context_recall: { label: "Context recall", help: "Share of reference-answer statements supported by the context" },
  answer_correctness: { label: "Answer correctness", help: "Agreement with the human reference answer: TP ÷ (TP + ½(FP + FN))" },
  citation_accuracy: { label: "Citation accuracy", help: "Cited sentences whose cited sources support them (invalid citations count as wrong)" },
  conflict_handling: { label: "Conflict handling", help: "Conflicting questions: did the answer acknowledge the conflict?" },
};

export const REFUSAL_METRICS = [
  { key: "answer_rate", label: "Answered (should answer)", higher: true },
  { key: "false_refusal_rate", label: "False refusals", higher: false },
  { key: "correct_refusal_rate", label: "Correct refusals (should refuse)", higher: true },
  { key: "missed_refusal_rate", label: "Missed refusals", higher: false },
  { key: "refusal_precision", label: "Refusal precision", higher: true },
  { key: "unsupported_answer_rate", label: "Answers with unsupported claims", higher: false },
  { key: "conflict_acknowledged_rate", label: "Conflicts acknowledged", higher: true },
];

export const VERDICT_STATUS = {
  ok: { label: "scored", tone: "ok" },
  not_applicable: { label: "not applicable", tone: "neutral" },
  missing_ground_truth: { label: "no reference", tone: "warn" },
  not_evaluated: { label: "no judge", tone: "neutral" },
  judge_invalid_response: { label: "invalid judge output", tone: "error" },
  judge_error: { label: "judge failed", tone: "error" },
};

export const RUN_STATUS = {
  queued: { label: "Queued", tone: "neutral" },
  running: { label: "Running…", tone: "accent" },
  completed: { label: "Completed", tone: "ok" },
  completed_with_errors: { label: "Completed · errors", tone: "warn" },
  failed: { label: "Failed", tone: "error" },
  aborted: { label: "Aborted", tone: "error" },
  interrupted: { label: "Interrupted", tone: "warn" },
  created: { label: "Not run", tone: "neutral" },
};

export const QUESTION_TYPES = {
  answerable: "Answerable",
  out_of_scope: "Out of scope",
  insufficient_evidence: "Insufficient evidence",
  conflicting: "Conflicting sources",
};

export const OUTCOME = {
  answered: { label: "answered", tone: "ok" },
  correct_refusal: { label: "correct refusal", tone: "ok" },
  false_refusal: { label: "false refusal", tone: "error" },
  missed_refusal: { label: "missed refusal", tone: "error" },
};

export function fmt(v, digits = 3) {
  if (v == null || Number.isNaN(v)) return "—";
  return Number(v).toFixed(digits);
}

export function fmtPct(v) {
  if (v == null || Number.isNaN(v)) return "—";
  return `${(v * 100).toFixed(1)}%`;
}

export function fmtCI(ci) {
  return ci ? `[${fmt(ci[0])}, ${fmt(ci[1])}]` : "n < 2";
}

export function signed(v, digits = 3) {
  if (v == null) return "—";
  return `${v > 0 ? "+" : v < 0 ? "−" : "±"}${Math.abs(v).toFixed(digits)}`;
}

/** "retrieval.ndcg@5" -> "NDCG@5"; "answer.faithfulness" -> "Faithfulness". */
export function metricLabel(key) {
  const [group, name] = key.includes(".") ? key.split(".", 2) : ["", key];
  if (group === "refusal") return "Correct refusal behaviour";
  const [base, k] = name.split("@");
  const r = RETRIEVAL_METRICS.find((m) => m.key === base);
  if (r) return `${r.label}@${k}`;
  return ANSWER_METRICS[base]?.label ?? name;
}

export function metricHelp(key) {
  const name = key.includes(".") ? key.split(".", 2)[1] : key;
  const base = name.split("@")[0];
  return RETRIEVAL_METRICS.find((m) => m.key === base)?.help ?? ANSWER_METRICS[base]?.help ?? "";
}

/** Short human summary of an experiment configuration (what makes it different). */
export function configSummary(cfg) {
  const r = cfg.retrieval;
  const parts = [
    `${cfg.index.chunking_strategy} chunks`,
    cfg.index.embedding_model.split("/").pop(),
    `${r.method}${r.rerank.enabled ? " + rerank" : ""}`,
    `top-${r.top_k}`,
  ];
  if (cfg.generation) parts.push(`${cfg.generation.provider}/${cfg.generation.model}`);
  return parts.join(" · ");
}

/** Experiment names are free text: label each run with name + run timestamp when repeated. */
export function runLabels(runs) {
  const counts = {};
  for (const r of runs) counts[r.experiment_name] = (counts[r.experiment_name] ?? 0) + 1;
  return Object.fromEntries(
    runs.map((r, i) => [
      r.run_id,
      counts[r.experiment_name] > 1 ? `${r.experiment_name} (run ${i + 1})` : r.experiment_name,
    ]),
  );
}

export const SERIES = Array.from({ length: 8 }, (_, i) => `var(--color-series-${i + 1})`);
