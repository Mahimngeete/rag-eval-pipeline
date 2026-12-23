import axios from "axios";

/**
 * Single Axios instance for the whole app. The backend returns errors as
 * { error: { code, message, details, request_id } }; every failure is normalized
 * into an ApiError so components handle one shape.
 */
export const API_BASE = import.meta.env.VITE_API_BASE_URL || "/api";

export const http = axios.create({ baseURL: API_BASE, timeout: 30_000 });

export class ApiError extends Error {
  constructor({ status, code, message, details, requestId }) {
    super(message);
    this.name = "ApiError";
    this.status = status ?? null;
    this.code = code ?? "unknown_error";
    this.details = details ?? {};
    this.requestId = requestId ?? null;
  }
}

export function normalizeError(err) {
  if (err instanceof ApiError) return err;
  const res = err?.response;
  if (res) {
    const e = res.data?.error;
    return new ApiError({
      status: res.status,
      code: e?.code ?? `http_${res.status}`,
      message: e?.message ?? res.statusText ?? "Request failed",
      details: e?.details,
      requestId: e?.request_id ?? res.headers?.["x-request-id"],
    });
  }
  if (err?.code === "ECONNABORTED") {
    return new ApiError({ code: "timeout", message: "The request timed out" });
  }
  return new ApiError({
    code: "network_error",
    message: "Cannot reach the RAGBench backend. Is it running?",
  });
}

http.interceptors.response.use(
  (r) => r,
  (err) => Promise.reject(normalizeError(err)),
);

const get = (url, config) => http.get(url, config).then((r) => r.data);
const post = (url, body, config) => http.post(url, body, config).then((r) => r.data);

export const api = {
  health: () => get("/health"),
  overview: () => get("/overview"),
  providers: () => get("/providers"),
  // A connection check lists the provider's models (no generation, no tokens).
  checkProvider: (provider) => post(`/providers/${provider}/check`, null, { timeout: 60_000 }),
  // One minimal real request (a few tokens); provider retries/rate limits can take a while.
  verifyModel: (provider, kind, model) => post(`/providers/${provider}/verify`, { kind, model }, { timeout: 180_000 }),
  settings: () => get("/settings"),
  updateSettings: (section, values) => http.put(`/settings/${section}`, { values }).then((r) => r.data),
  resetSettings: (section) => http.delete(`/settings/${section}`).then((r) => r.data),
  modelCatalog: () => get("/config/models"),
  uploadLimits: () => get("/config/upload"),

  // Documents
  documents: () => get("/documents"),
  document: (id) => get(`/documents/${id}`),
  pages: (id, includeRaw = false) => get(`/documents/${id}/pages`, { params: { include_raw: includeRaw } }),
  uploadDocuments: (files, onProgress) => {
    const form = new FormData();
    for (const f of files) form.append("files", f, f.name);
    return post("/documents/upload", form, {
      timeout: 300_000,
      onUploadProgress: (e) => onProgress?.(e.total ? e.loaded / e.total : null),
    });
  },
  reprocessDocument: (id) => post(`/documents/${id}/process`),
  deleteDocument: (id) => http.delete(`/documents/${id}`).then(() => null),
  documentFileUrl: (id) => `${API_BASE}/documents/${id}/file`,

  // Chunks
  chunkStrategies: () => get("/chunks/strategies"),
  previewChunks: (id, strategy, params) =>
    post(`/chunks/${id}/preview`, { strategy, params }, { timeout: 120_000 }),

  // Embeddings + vector indexes
  embeddingProviders: () => get("/embeddings/providers"),
  /** body: { chunking: {strategy, params}, embedding: {provider, model}, distance_metric, force } */
  indexDocument: (id, body) => post(`/documents/${id}/index`, body),
  documentIndexes: (id) => get(`/documents/${id}/indexes`),
  indexes: () => get("/indexes"),
  index: (indexId) => get(`/indexes/${indexId}`),
  deleteIndex: (indexId) => http.delete(`/indexes/${indexId}`).then(() => null),

  // Retrieval + RAG (LLM calls can take a while: long timeouts)
  ragOptions: () => get("/rag/options"),
  search: (body) => post("/retrieval/search", body, { timeout: 120_000 }),
  answer: (body) => post("/rag/answer", body, { timeout: 180_000 }),
  chatSessions: () => get("/chat/sessions"),
  chatSession: (id) => get(`/chat/sessions/${id}`),
  createChat: (body = {}) => post("/chat/sessions", body),
  deleteChat: (id) => http.delete(`/chat/sessions/${id}`).then(() => null),
  sendChatMessage: (id, body) => post(`/chat/sessions/${id}/messages`, body, { timeout: 180_000 }),

  // Evaluation datasets
  evaluationOptions: () => get("/evaluation/options"),
  datasets: () => get("/datasets"),
  dataset: (id) => get(`/datasets/${id}`),
  createDataset: (body) => post("/datasets", body),
  updateDataset: (id, body) => http.patch(`/datasets/${id}`, body).then((r) => r.data),
  deleteDataset: (id) => http.delete(`/datasets/${id}`).then(() => null),
  addQuestion: (id, body) => post(`/datasets/${id}/questions`, body),
  updateQuestion: (id, qid, body) => http.put(`/datasets/${id}/questions/${qid}`, body).then((r) => r.data),
  deleteQuestion: (id, qid) => http.delete(`/datasets/${id}/questions/${qid}`).then(() => null),
  importQuestions: (id, file, dryRun) => {
    const form = new FormData();
    form.append("file", file, file.name);
    return post(`/datasets/${id}/import`, form, { params: { dry_run: dryRun }, timeout: 120_000 });
  },
  datasetExportUrl: (id) => `${API_BASE}/datasets/${id}/export`,

  // Experiments, runs, comparisons
  experiments: () => get("/experiments"),
  experiment: (id) => get(`/experiments/${id}`),
  createExperiment: (body) => post("/experiments", body),
  createRetrievalMatrix: (body) => post("/experiments/retrieval-matrix", body),
  updateExperiment: (id, body) => http.patch(`/experiments/${id}`, body).then((r) => r.data),
  deleteExperiment: (id) => http.delete(`/experiments/${id}`).then(() => null),
  startRun: (id) => post(`/experiments/${id}/runs`),
  runs: () => get("/runs"),
  run: (id) => get(`/runs/${id}`),
  runResults: (id) => get(`/runs/${id}/results`),
  runResult: (id, resultId) => get(`/runs/${id}/results/${resultId}`),
  compare: (body) => post("/compare", body, { timeout: 120_000 }),
  runCsvUrl: (id) => `${API_BASE}/runs/${id}/export.csv`,
  runReportUrl: (id) => `${API_BASE}/runs/${id}/report.png`,
  compareReportUrl: (runIds) =>
    `${API_BASE}/compare/report.png?${runIds.map((r) => `run_ids=${encodeURIComponent(r)}`).join("&")}`,
};
