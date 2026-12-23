import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter, Route, Routes, useLocation } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../api/client";
import { buildBody, parseKs } from "../lib/experimentForm";
import { controlledComparisons, differingFactors } from "../lib/factors";
import { metricLabel, runLabels } from "../lib/metrics";
import { parsePages, toBody } from "../lib/questionForm";
import Analytics from "./Analytics";
import Evaluation from "./Evaluation";
import Experiments from "./Experiments";

vi.mock("../api/client", () => ({
  API_BASE: "/api",
  api: {
    documents: vi.fn(),
    indexes: vi.fn(),
    ragOptions: vi.fn(),
    evaluationOptions: vi.fn(),
    datasets: vi.fn(),
    dataset: vi.fn(),
    createDataset: vi.fn(),
    deleteDataset: vi.fn(),
    addQuestion: vi.fn(),
    updateQuestion: vi.fn(),
    deleteQuestion: vi.fn(),
    importQuestions: vi.fn(),
    datasetExportUrl: (id) => `/api/datasets/${id}/export`,
    experiments: vi.fn(),
    createExperiment: vi.fn(),
    createRetrievalMatrix: vi.fn(),
    deleteExperiment: vi.fn(),
    startRun: vi.fn(),
    runs: vi.fn(),
    run: vi.fn(),
    runResults: vi.fn(),
    runResult: vi.fn(),
    compare: vi.fn(),
    runCsvUrl: (id) => `/api/runs/${id}/export.csv`,
    runReportUrl: (id) => `/api/runs/${id}/report.png`,
    compareReportUrl: () => "/api/compare/report.png",
  },
}));

function Where() {
  const loc = useLocation();
  return <p data-testid="location">{loc.pathname + loc.search}</p>;
}

function renderAt(path, element) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <MemoryRouter initialEntries={[path]}>
        <Routes>
          <Route path="*" element={<>{element}<Where /></>} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

// ------------------------------------------------------------------ fixtures (backend shapes)

const doc = { id: "d1", filename: "policy.pdf", status: "processed" };
const stats = {
  questions: 2,
  by_type: { answerable: 1, out_of_scope: 1 },
  by_difficulty: { easy: 1, unset: 1 },
  with_expected_answer: 1,
  with_relevance_labels: 1,
  issues: { missing_relevance_labels: 1 },
};
const dsSummary = { id: "ds1", name: "Policy QA", description: null, source_format: "manual", version: 3, content_hash: "abcdef1234", created_at: "2026-12-22T10:00:00Z", updated_at: null, stats, experiment_count: 1 };
const question = (over = {}) => ({
  id: "q1", dataset_id: "ds1", position: 0, external_id: "Q1", question: "How long do refunds take?",
  expected_answer: "5 days", relevant: [{ document_id: "d1", pages: [1], grade: 3, page_grades: {} }],
  relevant_chunks: {}, difficulty: "easy", question_type: "answerable", category: null, answerable: true,
  issues: [], created_at: "2026-12-22T10:00:00Z", ...over,
});
const dsDetail = {
  ...dsSummary,
  questions: [
    question(),
    question({ id: "q2", question: "Capital of France?", question_type: "out_of_scope", expected_answer: null, relevant: [], difficulty: null, answerable: false, issues: ["missing_relevance_labels"] }),
  ],
};

const cfg = (over = {}) => ({
  mode: "end_to_end",
  index: { index_id: "i1", chunking_strategy: "fixed", chunking_params: { chunk_size: 800 }, embedding_provider: "fastembed", embedding_model: "BAAI/bge-small-en-v1.5", distance_metric: "cosine" },
  corpus: [{ document_id: "d1", filename: "policy.pdf", sha256: "x" }],
  retrieval: { method: "hybrid", top_k: 5, candidate_k: 20, rerank: { enabled: false, provider: null, model: null } },
  generation: { provider: "groq", model: "llama-3.3-70b-versatile", temperature: 0 },
  judge: { provider: "gemini", model: "gemini-2.5-flash", temperature: 0, same_as_generator: false },
  judge_metrics: ["faithfulness"],
  k_values: [1, 5],
  prompt_versions: { answer: "grounded_answer_v1", rewrite: "query_rewrite_v1", judge: "judge_v1" },
  ...over,
});

const s = (mean, n = 3, ci = [mean - 0.1, mean + 0.1]) => ({ mean, n, ci95: ci, std: 0.1 });
const aggregate = {
  n_questions: 3, n_ok: 3, n_failed: 0, n_not_run: 0,
  retrieval: { "hit@1": s(0.5), "hit@5": s(1, 2), "ndcg@5": s(0.8, 2) },
  retrieval_excluded: { out_of_scope: 1 },
  answer: { faithfulness: s(0.5, 2) },
  answer_status: { faithfulness: { ok: 2, not_applicable: 1 } },
  refusal: { outcomes: { answered: 2, correct_refusal: 1 }, n_should_answer: 2, n_should_refuse: 1, answer_rate: 1, false_refusal_rate: 0, correct_refusal_rate: 1, missed_refusal_rate: 0, refusal_precision: 1, refusal_f1: 1, unsupported_answer_rate: 1, conflict_acknowledged_rate: null, by_type: {} },
  by_difficulty: { easy: { n: 2, retrieval: { "hit@5": s(1, 2) }, answer: {} } },
  by_question_type: { answerable: { n: 2, retrieval: {}, answer: {} } },
  latency_ms: { total_p50: 1200, total_p95: 2100, retrieval_p50: 40, generation_p50: 900 },
  tokens: { input: 300, output: 60, judge_input: null },
  est_cost_usd: null,
  failure_tags: { unfaithful_answer: 2 },
};

const run = (id, over = {}) => ({
  id, experiment_id: `e-${id}`, job_id: null, status: "completed", n_total: 3, n_ok: 3, n_failed: 0, error: null,
  created_at: "2026-12-22T11:00:00Z", started_at: null, finished_at: "2026-12-22T11:01:00Z",
  aggregate, environment: {},
  experiment: { id: `e-${id}`, name: `Exp ${id}`, mode: "end_to_end", configuration: cfg(), dataset_id: "ds1", dataset_version: 3, dataset_hash: "h1" },
  ...over,
});

const result = (over = {}) => ({
  id: "res1", run_id: "r1", question_id: "q1", question: question(), execution_status: "ok", error: null,
  rewritten_query: "How long do refunds take?", retrieved_chunks: [{ rank: 1, chunk_id: "c1", document_id: "d1", filename: "policy.pdf", pages: [1], grade: 3, dense_similarity: 0.8, bm25_score: null, rerank_score: null, source_n: 1, text: "Refunds take 5 days." }],
  generated_answer: "Refunds take 5 days [1].", reference_answer: "5 days", answer_status: "grounded", citations: { invalid: [] },
  retrieval_metrics: { ground_truth: "page", relevant_in_corpus: 1, values: { "hit@5": 1, "ndcg@5": 1 }, warnings: [] },
  answer_metrics: { faithfulness: { metric: "faithfulness", value: 0.5, status: "ok", explanation: "one unsupported claim", details: { claims: [{ claim: "Refunds take 5 days", supported: true }, { claim: "via PayPal", supported: false, reason: "not stated" }] }, raw: "{}", error: null } },
  judge_output: { judge: "gemini/gemini-2.5-flash", prompt_version: "judge_v1" },
  refusal: { outcome: "answered", refused: false, expected_refusal: false },
  latency: { total: 1200 }, token_usage: { input_tokens: 100, output_tokens: 20 }, est_cost_usd: null,
  failure_tags: ["unfaithful_answer"], trace: null, ...over,
});

beforeEach(() => {
  vi.clearAllMocks();
  api.documents.mockResolvedValue([doc]);
  api.indexes.mockResolvedValue([{ index_id: "i1", chunking_strategy: "fixed", chunking_params: { chunk_size: 800, chunk_overlap: 120 }, embedding_model: "BAAI/bge-small-en-v1.5", documents_indexed: 1, documents_in_progress: 0 }]);
  api.ragOptions.mockResolvedValue({
    default_llm: "groq/llama-3.3-70b-versatile",
    default_reranker: "cross_encoder/ms",
    llm: [
      { provider: "groq", available: false, reason: "GROQ_API_KEY is not set", models: [{ model: "llama-3.3-70b-versatile", label: "Llama 3.3 70B" }] },
      { provider: "gemini", available: false, reason: "no key", models: [{ model: "gemini-2.5-flash", label: "Gemini 2.5 Flash" }] },
    ],
    rerankers: [{ provider: "cross_encoder", available: true, models: [{ model: "ms", label: "MS MARCO" }] }],
  });
  api.evaluationOptions.mockResolvedValue({ judge_metrics: ["faithfulness", "answer_correctness"], failure_tags: { unfaithful_answer: "unsupported claims" }, default_judge: "gemini/gemini-2.5-flash" });
  api.datasets.mockResolvedValue([dsSummary]);
  api.dataset.mockResolvedValue(dsDetail);
});

// ------------------------------------------------------------------ pure helpers

describe("evaluation helpers", () => {
  it("parses page lists and builds question bodies", () => {
    expect(parsePages("1, 3-4;7")).toEqual([1, 3, 4, 7]);
    expect(parsePages("2-1")).toBeNull();
    expect(parsePages("abc")).toBeNull();
    const ok = toBody({ question: "Q?", external_id: "", expected_answer: "", question_type: "answerable", difficulty: "", category: "", relevant: [{ document_id: "d1", pages: "1-2", grade: 2 }, { document_id: "", pages: "", grade: 1 }], chunks: "abc:3\nxyz" });
    expect(ok.body).toEqual({ question: "Q?", external_id: null, expected_answer: null, question_type: "answerable", difficulty: null, category: null, relevant: [{ document_id: "d1", pages: [1, 2], grade: 2 }], relevant_chunks: { abc: 3, xyz: 1 } });
    expect(toBody({ question: "Q", relevant: [{ document_id: "d1", pages: "x" }], chunks: "", question_type: "answerable" }).error).toMatch(/Invalid page list/);
    const oos = toBody({ question: "Q", relevant: [{ document_id: "d1", pages: "1" }], chunks: "a:1", question_type: "out_of_scope" });
    expect(oos.body.relevant).toEqual([]);
    expect(oos.body.relevant_chunks).toEqual({});
  });

  it("builds experiment bodies and k values", () => {
    expect(parseKs("5, 1 3 3")).toEqual([1, 3, 5]);
    expect(parseKs("0")).toBeNull();
    const body = buildBody({ name: "x", dataset_id: "ds1", index_id: "i1", mode: "end_to_end", method: "bm25", top_k: 5, candidate_k: 20, rerank: true, reranker: "cross_encoder/ms", k_values: "1,5", llm: "groq/m", temperature: 0, max_tokens: 512, judge: "gemini/j", allow_same_model: false, judge_metrics: ["faithfulness"] });
    expect(body.retrieval.rerank).toEqual({ enabled: true, provider: "cross_encoder", model: "ms" });
    expect(body.generation).toEqual({ provider: "groq", model: "m", temperature: 0, max_tokens: 512 });
    expect(body.judge).toEqual({ provider: "gemini", model: "j", allow_same_model: false });
    const retrievalOnly = buildBody({ name: "x", mode: "retrieval", method: "dense", rerank: false, k_values: "3" });
    expect(retrievalOnly.generation).toBeUndefined();
    expect(retrievalOnly.retrieval.rerank).toEqual({ enabled: false });
  });

  it("finds controlled comparisons (one factor changed, same questions)", () => {
    const base = run("a");
    const chunking = run("b", { experiment: { ...base.experiment, configuration: cfg({ index: { ...cfg().index, chunking_strategy: "semantic" } }) } });
    const both = run("c", { experiment: { ...base.experiment, configuration: cfg({ index: { ...cfg().index, chunking_strategy: "semantic" }, generation: { ...cfg().generation, model: "other" } }) } });
    const otherData = run("d", { experiment: { ...base.experiment, dataset_hash: "h2", configuration: cfg({ retrieval: { ...cfg().retrieval, method: "bm25" } }) } });
    const repeat = run("e");
    expect(differingFactors(base.experiment.configuration, both.experiment.configuration).sort()).toEqual(["chunking", "llm"]);
    const groups = controlledComparisons(base, [base, chunking, both, otherData, repeat]);
    expect(Object.keys(groups).sort()).toEqual(["chunking", "reproducibility"]);
    expect(groups.chunking.map((r) => r.id)).toEqual(["b"]);
  });

  it("labels metrics and disambiguates repeated experiment names", () => {
    expect(metricLabel("retrieval.ndcg@5")).toBe("NDCG@5");
    expect(metricLabel("answer.faithfulness")).toBe("Faithfulness");
    expect(runLabels([{ run_id: "1", experiment_name: "A" }, { run_id: "2", experiment_name: "A" }])).toEqual({ 1: "A (run 1)", 2: "A (run 2)" });
  });
});

// ------------------------------------------------------------------ datasets page

describe("Evaluation datasets page", () => {
  it("shows ground-truth coverage and question issues", async () => {
    renderAt("/evaluation", <Evaluation />);
    expect(await screen.findByText("How long do refunds take?")).toBeInTheDocument();
    expect(screen.getByText("Capital of France?")).toBeInTheDocument();
    expect(screen.getByText("no relevance labels")).toBeInTheDocument();
    expect(screen.getByText(/never as 0/)).toBeInTheDocument();
    expect(screen.getByText("policy.pdf p. 1")).toBeInTheDocument();
    expect(screen.getByText(/version 3/)).toBeInTheDocument();
  });

  it("adds a question with page-level ground truth", async () => {
    api.addQuestion.mockResolvedValue(question({ id: "q3" }));
    renderAt("/evaluation", <Evaluation />);
    fireEvent.click(await screen.findByRole("button", { name: "Add question" }));
    const form = screen.getByRole("form", { name: "Add question" });
    fireEvent.change(within(form).getByLabelText("Question"), { target: { value: "Is water damage covered?" } });
    fireEvent.change(within(form).getByLabelText(/Expected answer/), { target: { value: "No." } });
    fireEvent.change(within(form).getByLabelText("Difficulty"), { target: { value: "hard" } });
    fireEvent.click(within(form).getByRole("button", { name: "Add relevant document" }));
    fireEvent.change(within(form).getByLabelText("Relevant document 1"), { target: { value: "d1" } });
    fireEvent.change(within(form).getByLabelText("Pages 1"), { target: { value: "3" } });
    fireEvent.change(within(form).getByLabelText("Grade 1"), { target: { value: "3" } });
    fireEvent.click(within(form).getByRole("button", { name: "Add question" }));
    await waitFor(() => expect(api.addQuestion).toHaveBeenCalled());
    expect(api.addQuestion.mock.calls[0][0]).toBe("ds1");
    expect(api.addQuestion.mock.calls[0][1]).toMatchObject({ question: "Is water damage covered?", expected_answer: "No.", difficulty: "hard", relevant: [{ document_id: "d1", pages: [3], grade: 3 }] });
  });

  it("shows server validation errors for a question", async () => {
    const err = Object.assign(new Error("Invalid question"), { code: "invalid_question", details: { errors: ["relevant.0.pages: page out of range"] } });
    api.addQuestion.mockRejectedValue(err);
    renderAt("/evaluation", <Evaluation />);
    fireEvent.click(await screen.findByRole("button", { name: "Add question" }));
    const form = screen.getByRole("form", { name: "Add question" });
    fireEvent.change(within(form).getByLabelText("Question"), { target: { value: "Q?" } });
    fireEvent.click(within(form).getByRole("button", { name: "Add question" }));
    expect(await screen.findByText("relevant.0.pages: page out of range")).toBeInTheDocument();
  });

  it("previews an import, lists rejected rows, then imports", async () => {
    const preview = { dry_run: true, format: "csv", rows: 3, imported: 0, duplicates: [{ row: 2, question: "dup", errors: ["duplicate of row 1"] }], invalid: [{ row: 3, question: "bad", errors: ["invalid page 'x'"] }], warnings: [], dataset: dsSummary };
    api.importQuestions.mockResolvedValueOnce(preview).mockResolvedValueOnce({ ...preview, dry_run: false, imported: 1 });
    renderAt("/evaluation", <Evaluation />);
    fireEvent.click(await screen.findByRole("tab", { name: /Import/ }));
    const file = new File(["question\nQ1"], "qa.csv", { type: "text/csv" });
    fireEvent.change(screen.getByLabelText("Dataset file"), { target: { files: [file] } });
    expect(await screen.findByText(/can be imported/)).toBeInTheDocument();
    expect(api.importQuestions).toHaveBeenLastCalledWith("ds1", file, true);
    expect(screen.getByText(/invalid page 'x'/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Import 1 question" }));
    expect(await screen.findByText(/Imported 1/)).toBeInTheDocument();
    expect(api.importQuestions).toHaveBeenLastCalledWith("ds1", file, false);
  });
});

// ------------------------------------------------------------------ experiments page

const experiment = (id, over = {}) => ({
  id, name: `Exp ${id}`, description: null, mode: "end_to_end", config_hash: `hash${id}`, configuration: cfg(),
  dataset_id: "ds1", dataset_name: "Policy QA", dataset_version: 3, dataset_hash: "h1", question_count: 3,
  index_id: "i1", document_ids: ["d1"], status: "completed", created_at: "2026-12-22T10:00:00Z",
  runs: [{ id: `r${id}`, status: "completed", n_total: 3, n_ok: 3, n_failed: 0, error: null, created_at: "2026-12-22T11:00:00Z", aggregate }],
  reused: false, warnings: [], ...over,
});

describe("Experiments page", () => {
  it("lists history with headline metrics and compares selected runs", async () => {
    api.experiments.mockResolvedValue([experiment("1"), experiment("2", { runs: [] })]);
    renderAt("/experiments", <Experiments />);
    expect(await screen.findByText("Exp 1")).toBeInTheDocument();
    expect(screen.getAllByText(/fixed chunks · bge-small-en-v1.5 · hybrid · top-5/)).toHaveLength(2);
    expect(screen.getByText("Not run")).toBeInTheDocument();
    expect(screen.getAllByText("0.800").length).toBeGreaterThan(0); // NDCG@5 headline
    const compare = screen.getByRole("button", { name: "Compare selected (0)" });
    expect(compare).toBeDisabled();
    fireEvent.click(screen.getByLabelText("Select Exp 1 for comparison"));
    expect(screen.getByRole("button", { name: "Compare selected (1)" })).toBeDisabled();
  });

  it("starts a run and surfaces a missing-key error", async () => {
    api.experiments.mockResolvedValue([experiment("1", { runs: [] })]);
    api.startRun.mockRejectedValue(Object.assign(new Error("GROQ_API_KEY is not set in the backend environment"), { code: "llm_provider_unavailable" }));
    renderAt("/experiments", <Experiments />);
    fireEvent.click(await screen.findByRole("button", { name: "Run" }));
    expect(await screen.findByText(/GROQ_API_KEY is not set/)).toBeInTheDocument();
    expect(api.startRun.mock.calls[0][0]).toBe("1");
  });

  it("creates a retrieval-only experiment and reports reuse", async () => {
    api.experiments.mockResolvedValue([]);
    api.createExperiment.mockResolvedValue(experiment("9", { reused: true, warnings: ["k=[10] exceed top_k=5"] }));
    renderAt("/experiments?dataset=ds1", <Experiments />);
    const form = await screen.findByRole("form", { name: "New experiment" });
    fireEvent.change(within(form).getByLabelText("Experiment name"), { target: { value: "dense baseline" } });
    fireEvent.change(within(form).getByLabelText("Retrieval method"), { target: { value: "dense" } });
    await waitFor(() => expect(within(form).getByLabelText("Index")).toHaveValue("i1"));
    fireEvent.click(within(form).getByRole("button", { name: "Create experiment" }));
    await waitFor(() => expect(api.createExperiment).toHaveBeenCalled());
    expect(api.createExperiment.mock.calls[0][0]).toMatchObject({ name: "dense baseline", dataset_id: "ds1", index_id: "i1", mode: "retrieval", retrieval: { method: "dense", rerank: { enabled: false } }, k_values: [1, 3, 5] });
    expect(await screen.findByText(/identical configuration already exists/)).toBeInTheDocument();
    expect(screen.getByText("k=[10] exceed top_k=5")).toBeInTheDocument();
  });
});

// ------------------------------------------------------------------ analytics page

describe("Analytics page", () => {
  it("analyses a single run: metrics with n and CI, refusals, failures, question detail", async () => {
    api.runs.mockResolvedValue([run("r1")]);
    api.run.mockResolvedValue(run("r1"));
    api.runResults.mockResolvedValue([result()]);
    api.runResult.mockResolvedValue(result());
    renderAt("/analytics?runs=r1", <Analytics />);
    expect(await screen.findByText("Retrieval quality @5")).toBeInTheDocument();
    expect(screen.getByText("[0.700, 0.900]")).toBeInTheDocument(); // NDCG@5 CI
    expect(screen.getByText(/1 × out of scope/)).toBeInTheDocument();
    expect(screen.getByText("Refusal behaviour")).toBeInTheDocument();
    expect(screen.getByText("no prices in configs/pricing.yaml")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Question-level CSV" })).toHaveAttribute("href", "/api/runs/r1/export.csv");
    fireEvent.click(await screen.findByText("How long do refunds take?", { selector: "p" }));
    const detail = await screen.findByRole("region", { name: "Question detail" });
    expect(within(detail).getByText("via PayPal")).toBeInTheDocument();
    expect(within(detail).getByText("unsupported")).toBeInTheDocument();
    expect(within(detail).getByText("relevant · 3")).toBeInTheDocument();
    expect(api.runResult).toHaveBeenCalledWith("r1", "res1");
  });

  it("compares runs: names the changed factor, shows paired deltas with CI", async () => {
    api.runs.mockResolvedValue([run("r1"), run("r2")]);
    const cmpRun = (id, method) => ({ run_id: id, experiment_id: `e-${id}`, experiment_name: `Exp ${id}`, mode: "end_to_end", status: "completed", n_ok: 3, n_failed: 0, finished_at: null, configuration: cfg({ retrieval: { ...cfg().retrieval, method } }), aggregate });
    api.compare.mockResolvedValue({
      baseline_run_id: "r1",
      comparable: true,
      issues: [],
      runs: [cmpRun("r1", "dense"), cmpRun("r2", "bm25")],
      config_diff: { keys: { "retrieval.method": ["dense", "bm25"] }, factors: { retrieval_method: ["retrieval.method"] }, causal_factors: ["retrieval_method"], confounded: false },
      metrics: {
        "retrieval.hit@5": { n: 2, means: { r1: 1, r2: 0.5 }, vs_baseline: { r2: { mean_diff: -0.5, ci95: [-1, 0], wins: 0, losses: 1, ties: 1, clear: false } } },
      },
      questions: [{ question_id: "q1", question: "How long do refunds take?", question_type: "answerable", difficulty: "easy", runs: { r1: { status: "ok", values: { "retrieval.hit@5": 1 }, failure_tags: [], result_id: "x1" }, r2: { status: "ok", values: { "retrieval.hit@5": 0 }, failure_tags: ["retrieval_miss"], result_id: "x2" } } }],
    });
    renderAt("/analytics?runs=r1,r2", <Analytics />);
    expect(await screen.findByText(/Controlled comparison of/)).toBeInTheDocument();
    expect(screen.getAllByText("Retrieval method").length).toBeGreaterThan(0);
    expect(screen.getByText("−0.500")).toBeInTheDocument();
    expect(screen.getByText(/\[-1.000, 0.000\] · 0\/1\/1/)).toBeInTheDocument();
    expect(screen.getByText("(no clear difference)")).toBeInTheDocument();
    expect(screen.getByText("retrieval miss")).toBeInTheDocument();
    expect(api.compare).toHaveBeenCalledWith({ run_ids: ["r1", "r2"], baseline_run_id: null });
  });

  it("refuses to compare runs on different question sets", async () => {
    api.runs.mockResolvedValue([run("r1"), run("r2")]);
    api.compare.mockRejectedValue(Object.assign(new Error("These runs used different dataset snapshots"), { code: "not_comparable", details: { issues: [{ level: "error", code: "different_datasets", message: "Their scores are not comparable." }] } }));
    renderAt("/analytics?runs=r1,r2", <Analytics />);
    expect(await screen.findByText("These runs used different dataset snapshots")).toBeInTheDocument();
    expect(screen.getByText("Their scores are not comparable.")).toBeInTheDocument();
  });

  it("offers controlled comparisons from the selected run", async () => {
    const other = run("r2", { experiment: { ...run("r2").experiment, configuration: cfg({ index: { ...cfg().index, chunking_strategy: "semantic" } }) } });
    api.runs.mockResolvedValue([run("r1"), other]);
    api.run.mockResolvedValue(run("r1"));
    api.runResults.mockResolvedValue([]);
    renderAt("/analytics?runs=r1", <Analytics />);
    fireEvent.click(await screen.findByRole("button", { name: "Chunking strategy (1)" }));
    await waitFor(() => expect(screen.getByTestId("location")).toHaveTextContent("/analytics?runs=r1%2Cr2"));
  });
});
