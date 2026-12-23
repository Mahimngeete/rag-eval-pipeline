import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../api/client";
import { ToastProvider } from "../context/ToastProvider";
import { changesBySection, fromInput, modelOptions, toInput, unflatten } from "../lib/settingsFields";
import Overview from "./Overview";
import Settings from "./Settings";

vi.mock("../api/client", () => ({
  API_BASE: "/api",
  api: {
    health: vi.fn(),
    overview: vi.fn(),
    providers: vi.fn(),
    checkProvider: vi.fn(),
    verifyModel: vi.fn(),
    settings: vi.fn(),
    updateSettings: vi.fn(),
    resetSettings: vi.fn(),
  },
}));

function renderPage(element) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <ToastProvider>
        <MemoryRouter>{element}</MemoryRouter>
      </ToastProvider>
    </QueryClientProvider>,
  );
}

const HEALTH = {
  status: "ok",
  version: "0.1.0",
  environment: "development",
  components: { database: { status: "ok", latency_ms: 0.4 }, vector_store: { status: "ok", latency_ms: 2 } },
  providers: { groq: { configured: false }, gemini: { configured: true } },
};

const PROVIDERS = {
  providers: [
    {
      provider: "groq",
      label: "Groq",
      type: "api",
      kinds: ["llm"],
      key_env: "GROQ_API_KEY",
      key_configured: true,
      enabled: { llm: true },
      checkable: true,
      connection: null,
    },
    {
      provider: "fastembed",
      label: "FastEmbed",
      type: "local",
      kinds: ["embedding"],
      key_env: null,
      key_configured: null,
      enabled: { embedding: true },
      checkable: false,
      connection: null,
    },
  ],
  models: [
    {
      kind: "llm",
      provider: "groq",
      model: "llama-3.3-70b-versatile",
      label: "Llama 3.3 70B",
      configured: true,
      available: true,
      reason: null,
      verified: null,
      last_error: null,
    },
    {
      kind: "llm",
      provider: "groq",
      model: "llama-3.1-8b-instant",
      label: "Llama 3.1 8B",
      configured: true,
      available: true,
      reason: null,
      verified: { last_success_at: "2026-12-22T10:00:00Z", success_count: 3, last_latency_ms: 420 },
      last_error: null,
    },
    {
      kind: "embedding",
      provider: "fastembed",
      model: "BAAI/bge-small-en-v1.5",
      label: "BGE small",
      configured: true,
      available: true,
      reason: null,
      verified: null,
      last_error: null,
    },
  ],
  defaults: {},
};

const DEMO = { real: false, inferred: false, components: [{ role: "generator", ref: "inspect/echo-fake", real: false }] };
const REAL = { real: true, inferred: false, components: [{ role: "embedding", ref: "fastembed/bge", real: true }] };
const metric = (mean) => ({ mean, ci95: [mean - 0.1, mean], n: 6 });

const OVERVIEW = {
  documents: { total: 3, processed: 2, with_warnings: 1, failed: 0, in_progress: 0 },
  indexing: { indexes: 1, indexed_documents: 3, indexed_chunks: 42, stored_chunks: 42 },
  evaluation: {
    datasets: 1,
    questions: 8,
    experiments: 3,
    experiments_by_mode: { retrieval: 2, end_to_end: 1 },
    runs: 3,
    runs_by_status: { completed: 3 },
    finished_runs: 3,
    finished_real_runs: 2,
  },
  recent_runs: [
    {
      run_id: "r3",
      experiment_name: "End-to-end (FAKE echo)",
      mode: "end_to_end",
      status: "completed",
      n_total: 8,
      n_ok: 8,
      n_failed: 0,
      dataset: { id: "d", name: "Store policy QA" },
      dataset_version: 4,
      created_at: "2026-12-22T10:00:00Z",
      finished_at: "2026-12-22T10:01:00Z",
      provenance: DEMO,
      headline: { k: 5, hit: metric(1), ndcg: metric(1), faithfulness: metric(1), answer_correctness: metric(0.667) },
    },
  ],
  latest_results: [],
  retrieval_overview: {
    k: 5,
    dataset: { id: "d", name: "Store policy QA" },
    dataset_version: 4,
    index: { chunking: "fixed", embedding: "fastembed/BAAI/bge-small-en-v1.5" },
    top_k: 5,
    other_groups: 0,
    variants: [
      { label: "bm25", method: "bm25", rerank: false, run_id: "r1", provenance: REAL, metrics: { hit: metric(0.833), mrr: metric(0.833), ndcg: metric(0.833), recall: metric(0.833) } },
      { label: "dense", method: "dense", rerank: false, run_id: "r2", provenance: REAL, metrics: { hit: metric(1), mrr: metric(1), ndcg: metric(1), recall: metric(1) } },
    ],
  },
  problems: [
    { kind: "document", level: "warning", title: "scan.pdf", detail: "1 warning(s): image-only page", at: "2026-12-22T09:00:00Z", link: "/documents/x" },
  ],
};
OVERVIEW.latest_results = OVERVIEW.recent_runs;

const section = (values, file = values, overridden = []) => ({
  values,
  file_defaults: file,
  overridden,
  editable: [],
  updated_at: null,
});

const RETRIEVAL = {
  method: "hybrid",
  top_k: 5,
  candidate_k: 20,
  similarity_threshold: null,
  hybrid: { rrf_k: 60, dense_weight: 1, bm25_weight: 1 },
  rerank: { enabled: true, candidate_count: 20 },
};
const SPLIT = { chunk_size: 800, chunk_overlap: 120, separators: ["\n\n", "\n", ". ", " ", ""] };

function settingsPayload({ retrieval = RETRIEVAL, models } = {}) {
  const modelValues = models ?? {
    llm: "groq/llama-3.3-70b-versatile",
    judge: "groq/llama-3.1-8b-instant",
    reranker: "cross_encoder/ms-marco",
    embedding: "fastembed/BAAI/bge-small-en-v1.5",
  };
  return {
    sections: {
      models: section(modelValues),
      retrieval: section(retrieval, RETRIEVAL, retrieval === RETRIEVAL ? [] : ["top_k"]),
      generation: section({ temperature: 0, max_tokens: 1024, max_context_chars: 12000 }),
      conversation: section({ query_rewrite: "auto", history_turns: 3 }),
      evaluation: section({ k_values: [1, 3, 5, 10], judge_temperature: 0, judge_max_tokens: 2048 }),
      chunking: section({
        default_strategy: "fixed",
        fixed: SPLIT,
        large: { ...SPLIT, chunk_size: 2500 },
        semantic: {
          breakpoint_threshold_type: "percentile",
          breakpoint_threshold_amount: 90,
          buffer_size: 1,
          min_chunk_chars: 200,
          max_chunk_chars: 3000,
        },
      }),
    },
    catalog: {
      llm: [
        { provider: "groq", model: "llama-3.3-70b-versatile", label: "Llama 3.3 70B" },
        { provider: "groq", model: "llama-3.1-8b-instant", label: "Llama 3.1 8B" },
      ],
      embedding: [{ provider: "fastembed", model: "BAAI/bge-small-en-v1.5", label: "BGE small" }],
      reranker: [{ provider: "cross_encoder", model: "ms-marco", label: "MS MARCO" }],
      defaults: {},
    },
    rate_limits: { groq: 30 },
    prompt_versions: { answer: "grounded_answer_v1", rewrite: "query_rewrite_v1" },
    infrastructure: [
      { key: "embedding_device", env: "RAGBENCH_EMBEDDING_DEVICE", value: "cpu", description: "Device for local embedding models" },
    ],
    secrets: [
      { env: "GEMINI_API_KEY", configured: true, used_by: ["Gemini"] },
      { env: "GROQ_API_KEY", configured: false, used_by: ["Groq"] },
    ],
    pricing: [
      { kind: "llm", provider: "groq", model: "llama-3.3-70b-versatile", label: "Llama 3.3 70B", status: "n/a", input_per_million: null, output_per_million: null },
      { kind: "embedding", provider: "fastembed", model: "BAAI/bge-small-en-v1.5", label: "BGE small", status: "local", input_per_million: null, output_per_million: null },
    ],
    dependencies: { fastapi: "0.168.3", chromadb: "1.5.9", torch: null },
  };
}

beforeEach(() => {
  vi.clearAllMocks();
  api.health.mockResolvedValue(HEALTH);
  api.providers.mockResolvedValue(PROVIDERS);
});

describe("settings helpers", () => {
  it("parses and formats inputs", () => {
    const k = { type: "kvalues" };
    expect(fromInput(k, "5, 1 3 3")).toEqual({ value: [1, 3, 5] });
    expect(fromInput(k, "0, 3").error).toBeTruthy();
    expect(toInput(k, [1, 3])).toBe("1, 3");
    expect(fromInput({ type: "number", nullable: true }, "")).toEqual({ value: null });
    expect(fromInput({ type: "number" }, "").error).toBe("Required");
    expect(fromInput({ type: "json" }, '["\\n", ""]')).toEqual({ value: ["\n", ""] });
    expect(fromInput({ type: "json" }, "[oops").error).toBeTruthy();
  });

  it("groups changes by section as nested values", () => {
    const fields = [
      { section: "retrieval", key: "top_k" },
      { section: "retrieval", key: "hybrid.rrf_k" },
      { section: "models", key: "llm" },
    ];
    expect(changesBySection(fields, { "retrieval:top_k": 8, "retrieval:hybrid.rrf_k": 30 })).toEqual({
      retrieval: { top_k: 8, hybrid: { rrf_k: 30 } },
    });
    expect(unflatten({ "a.b": 1, c: 2 })).toEqual({ a: { b: 1 }, c: 2 });
  });

  it("labels unavailable models in model options", () => {
    const opts = modelOptions(
      { llm: [{ provider: "gemini", model: "g", label: "G" }] },
      "llm",
      { models: [{ kind: "llm", provider: "gemini", model: "g", available: false }] },
    );
    expect(opts).toEqual([{ value: "gemini/g", label: "G (gemini) — unavailable" }]);
  });

  it("does not repeat the provider when the label already names it", () => {
    // Regression: options read "Llama 3.3 70B (Groq) (groq)".
    const opts = modelOptions(
      { llm: [{ provider: "groq", model: "l", label: "Llama (Groq)" }] },
      "llm",
      { models: [{ kind: "llm", provider: "groq", model: "l", available: true }] },
    );
    expect(opts).toEqual([{ value: "groq/l", label: "Llama (Groq)" }]);
  });

  it("defines the chart series colours outside @theme", () => {
    // Regression: Tailwind prunes unused @theme variables, which turned series 4-8 black in
    // the light theme. The light values must live in a plain :root block.
    const css = readFileSync(resolve(__dirname, "../index.css"), "utf8");
    const root = css.match(/(^|\n):root\s*\{([^}]*)\}/);
    expect(root).not.toBeNull();
    for (let i = 1; i <= 8; i += 1) expect(root[2]).toContain(`--color-series-${i}:`);
  });
});

describe("Overview page", () => {
  it("shows real totals, provenance and the retrieval comparison", async () => {
    api.overview.mockResolvedValue(OVERVIEW);
    renderPage(<Overview />);
    expect(await screen.findByText("Indexed chunks")).toBeInTheDocument();
    expect(screen.getByText("42")).toBeInTheDocument();
    expect(screen.getByText(/2 processed · 1 with warnings · 0 failed/)).toBeInTheDocument();
    expect(screen.getByText(/3 finished · 2 with real providers/)).toBeInTheDocument();
    // A fake-provider run is never shown as model performance without a label.
    expect(screen.getAllByText("demo").length).toBeGreaterThan(0);
    const table = screen.getByRole("table", { name: "Retrieval metrics per configuration" });
    expect(within(table).getAllByText("0.833")).toHaveLength(4); // hit, mrr, ndcg, recall
    expect(screen.getByRole("link", { name: /Compare these runs/ })).toHaveAttribute("href", "/analytics?runs=r1,r2");
    expect(screen.getByText("scan.pdf")).toBeInTheDocument();
    expect(await screen.findByText("Vector store (ChromaDB)")).toBeInTheDocument();
    expect(screen.getByText("1 verified")).toBeInTheDocument();
  });

  it("shows useful empty states", async () => {
    api.overview.mockResolvedValue({
      ...OVERVIEW,
      documents: { total: 0, processed: 0, with_warnings: 0, failed: 0, in_progress: 0 },
      recent_runs: [],
      latest_results: [],
      retrieval_overview: null,
      problems: [],
    });
    renderPage(<Overview />);
    expect(await screen.findByText("Start by uploading documents")).toBeInTheDocument();
    expect(screen.getByText("No finished retrieval experiments yet")).toBeInTheDocument();
    expect(screen.getByText("No finished evaluation runs")).toBeInTheDocument();
    expect(screen.getByText("No recent failures or warnings.")).toBeInTheDocument();
  });

  it("shows the backend error instead of numbers", async () => {
    api.overview.mockRejectedValue({ message: "Backend unreachable", code: "network_error" });
    renderPage(<Overview />);
    expect(await screen.findByText("Backend unreachable")).toBeInTheDocument();
    expect(screen.queryByText("Indexed chunks")).not.toBeInTheDocument();
  });
});

describe("Settings page", () => {
  it("shows key status without values, statuses and n/a prices", async () => {
    api.settings.mockResolvedValue(settingsPayload());
    renderPage(<Settings />);
    expect(await screen.findByText("GROQ_API_KEY")).toBeInTheDocument();
    expect(screen.getByText("not set")).toBeInTheDocument();
    expect(await screen.findAllByText("verified")).not.toHaveLength(0);
    expect(screen.getAllByText("not verified").length).toBeGreaterThan(0);
    expect(screen.getAllByText("n/a")).toHaveLength(2);
    expect(screen.getByText("local model (no API cost)")).toBeInTheDocument();
    expect(screen.getByText("missing")).toBeInTheDocument(); // torch not installed
    expect(screen.getByText("RAGBENCH_EMBEDDING_DEVICE")).toBeInTheDocument();
  });

  it("saves only changed values of a section and confirms with a toast", async () => {
    api.settings.mockResolvedValue(settingsPayload());
    api.updateSettings.mockResolvedValue(settingsPayload({ retrieval: { ...RETRIEVAL, top_k: 8 } }));
    renderPage(<Settings />);
    const topK = await screen.findByLabelText("Top-K (chunks to the LLM)");
    fireEvent.change(topK, { target: { value: "8" } });
    const card = topK.closest("section");
    fireEvent.click(within(card).getByRole("button", { name: "Save" }));
    await waitFor(() => expect(api.updateSettings).toHaveBeenCalledWith("retrieval", { top_k: 8 }));
    expect(await screen.findByText(/Retrieval configuration saved/)).toBeInTheDocument();
    expect(await within(card).findByText(/Changed from file default/)).toBeInTheDocument();
  });

  it("blocks invalid input and reports backend validation errors", async () => {
    api.settings.mockResolvedValue(settingsPayload());
    api.updateSettings.mockRejectedValue({ message: "Invalid retrieval configuration", code: "invalid_retrieval_config" });
    renderPage(<Settings />);
    const ks = await screen.findByLabelText("Metric cut-offs (k)");
    fireEvent.change(ks, { target: { value: "0, 200" } });
    const evalCard = ks.closest("section");
    expect(within(evalCard).getByRole("button", { name: "Save" })).toBeDisabled();

    const cand = screen.getByLabelText("Candidates per retriever");
    fireEvent.change(cand, { target: { value: "2" } });
    fireEvent.click(within(cand.closest("section")).getByRole("button", { name: "Save" }));
    expect(await screen.findByText(/Invalid retrieval configuration/)).toBeInTheDocument();
  });

  it("asks for confirmation before making the judge the generator model", async () => {
    api.settings.mockResolvedValue(settingsPayload());
    api.updateSettings.mockResolvedValue(settingsPayload());
    renderPage(<Settings />);
    const judge = await screen.findByLabelText("Default judge model");
    fireEvent.change(judge, { target: { value: "groq/llama-3.3-70b-versatile" } });
    fireEvent.click(within(judge.closest("section")).getByRole("button", { name: "Save" }));
    expect(await screen.findByText(/self-evaluation bias/)).toBeInTheDocument();
    expect(api.updateSettings).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Save anyway" }));
    await waitFor(() =>
      expect(api.updateSettings).toHaveBeenCalledWith("models", { judge: "groq/llama-3.3-70b-versatile" }),
    );
  });

  it("runs a connection check and shows the result", async () => {
    api.settings.mockResolvedValue(settingsPayload());
    api.checkProvider.mockResolvedValue({ provider: "groq", status: "reachable", ok: true, latency_ms: 210, message: null, models_listed: {} });
    renderPage(<Settings />);
    fireEvent.click(await screen.findByRole("button", { name: "Check connection" }));
    await waitFor(() => expect(api.checkProvider).toHaveBeenCalledWith("groq"));
    expect(await screen.findByText(/Groq is reachable \(210 ms\)/)).toBeInTheDocument();
  });

  it("verifies a model only after confirmation and reports the real result", async () => {
    api.settings.mockResolvedValue(settingsPayload());
    api.verifyModel.mockResolvedValue({
      ok: true,
      verified: true,
      real_provider: true,
      kind: "llm",
      provider: "groq",
      model: "llama-3.3-70b-versatile",
      latency_ms: 321,
      details: { reply: "OK", input_tokens: 30, output_tokens: 1 },
    });
    renderPage(<Settings />);
    await screen.findByRole("button", { name: "Check connection" });
    // Local providers have no Verify button (they are verified by use).
    expect(screen.getAllByRole("button", { name: "Verify" })).toHaveLength(2);
    fireEvent.click(screen.getAllByRole("button", { name: "Verify" })[0]);
    expect(await screen.findByText(/limited to 256 output tokens/)).toBeInTheDocument();
    expect(api.verifyModel).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Send real request" }));
    await waitFor(() => expect(api.verifyModel).toHaveBeenCalledWith("groq", "llm", "llama-3.3-70b-versatile"));
    expect(await screen.findByText(/llama-3.3-70b-versatile verified \(321 ms; reply “OK”, 30 in \/ 1 out tokens\)/)).toBeInTheDocument();
  });

  it("never reports a fake-provider answer or a failure as verified", async () => {
    api.settings.mockResolvedValue(settingsPayload());
    api.verifyModel.mockResolvedValueOnce({
      ok: true,
      verified: false,
      real_provider: false,
      kind: "llm",
      provider: "groq",
      model: "llama-3.3-70b-versatile",
      message: "A fake/test provider answered: this is not a live verification",
      details: {},
    });
    renderPage(<Settings />);
    await screen.findByRole("button", { name: "Check connection" });
    fireEvent.click(screen.getAllByRole("button", { name: "Verify" })[0]);
    fireEvent.click(await screen.findByRole("button", { name: "Send real request" }));
    expect(await screen.findByText(/not a live verification/)).toBeInTheDocument();
    expect(screen.queryByText(/verified \(/)).not.toBeInTheDocument();
    api.verifyModel.mockResolvedValueOnce({
      ok: false,
      verified: false,
      kind: "llm",
      provider: "groq",
      model: "llama-3.3-70b-versatile",
      code: "provider_auth_error",
      message: "Groq rejected the request (HTTP 401)",
    });
    fireEvent.click(screen.getAllByRole("button", { name: "Verify" })[0]);
    fireEvent.click(await screen.findByRole("button", { name: "Send real request" }));
    expect(await screen.findByText(/provider_auth_error - Groq rejected the request/)).toBeInTheDocument();
  });
});
