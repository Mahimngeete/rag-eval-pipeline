import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../api/client";
import { ThemeProvider } from "../context/ThemeProvider";
import Playground from "./Playground";

vi.mock("../api/client", () => ({
  api: {
    ragOptions: vi.fn(),
    indexes: vi.fn(),
    index: vi.fn(),
    chatSessions: vi.fn(),
    chatSession: vi.fn(),
    createChat: vi.fn(),
    deleteChat: vi.fn(),
    sendChatMessage: vi.fn(),
    search: vi.fn(),
    documents: vi.fn(),
  },
}));

const options = (over = {}) => ({
  defaults: {
    retrieval: { method: "hybrid", top_k: 5, candidate_k: 20, similarity_threshold: null, rrf_k: 60, dense_weight: 1, bm25_weight: 1, document_ids: null, rerank: { enabled: true, provider: "cross_encoder", model: "cross-encoder/ms-marco-MiniLM-L-6-v2", candidate_count: 20 } },
    generation: { provider: "groq", model: "llama-3.3-70b-versatile", temperature: 0, max_tokens: 1024, query_rewrite: "auto", history_turns: 3 },
  },
  llm: [
    { provider: "gemini", available: false, reason: "GEMINI_API_KEY is not set in the backend environment", models: [{ model: "gemini-2.5-flash", label: "Gemini 2.5 Flash" }] },
    { provider: "groq", available: true, reason: null, models: [{ model: "llama-3.3-70b-versatile", label: "Llama 3.3 70B (Groq)" }] },
  ],
  rerankers: [{ provider: "cross_encoder", available: true, reason: null, models: [{ model: "cross-encoder/ms-marco-MiniLM-L-6-v2", label: "MiniLM CE" }] }],
  default_llm: "groq/llama-3.3-70b-versatile",
  default_reranker: "cross_encoder/cross-encoder/ms-marco-MiniLM-L-6-v2",
  ...over,
});

const index = { index_id: "idx1", embedding_model: "BAAI/bge-small-en-v1.5", embedding_provider: "fastembed", chunking_strategy: "fixed", chunking_params: { chunk_size: 800, chunk_overlap: 120 }, distance_metric: "cosine", documents_indexed: 1 };

const candidate = (over) => ({
  chunk_id: "c1", document_id: "d1", filename: "policy.pdf", chunk_index: 0, text: "Refunds are paid within 5 business days.", pages: [2, 3], page_start: 2, page_end: 3,
  retrieved_by: ["dense", "bm25"], dense_rank: 1, dense_similarity: 0.82, bm25_rank: 2, bm25_score: 3.1, bm25_matched_terms: ["refund"], fused_rank: 1, rrf_score: 0.0325, rerank_rank: 1, rerank_score: 7.4, final_rank: 1,
  ...over,
});

const retrieval = {
  query: "How long do refunds take?",
  config: { method: "hybrid", top_k: 5, similarity_threshold: null },
  index: { embedding_provider: "fastembed", embedding_model: "BAAI/bge-small-en-v1.5", distance_metric: "cosine", documents_searched: ["d1"] },
  results: [candidate({})],
  candidates: [candidate({}), candidate({ chunk_id: "c2", text: "Shipping takes 3 days.", pages: [4], retrieved_by: ["bm25"], dense_rank: null, dense_similarity: 0.41, bm25_rank: 1, bm25_score: 4.2, rrf_score: 0.0161, final_rank: null, rerank_rank: 2, rerank_score: -3 })],
  timings_ms: { query_embedding: 8, dense_search: 4, bm25_index: 1, bm25_search: 0.5, fusion: 0.2, reranker_load: 0.1, rerank: 30, total: 45 },
  stages: {
    dense: { returned: 20, kept: 20, below_threshold: 0 },
    bm25: { corpus_chunks: 40, returned: 5, index_cached: true, query_terms: [{ term: "refund", idf: 2.1, in_corpus: true }] },
    fusion: { k: 60, weights: { dense: 1, bm25: 1 }, both: 3, dense_only: 2, bm25_only: 1 },
    rerank: { model: "cross-encoder/ms-marco-MiniLM-L-6-v2", scored: 6, moved: 2 },
  },
  notes: [],
};

const trace = (over = {}) => ({
  status: "grounded",
  answer: "Refunds take 5 business days [1].",
  original_question: "How long does that take?",
  retrieval_query: "How long do refunds take?",
  rewrite: { applied: true, changed: true, query: "How long do refunds take?", latency_ms: 210, usage: { input_tokens: 80, output_tokens: 9 } },
  retrieval,
  context: { sources: [{ n: 1, chunk_id: "c1", document_id: "d1", filename: "policy.pdf", pages: [2, 3], page_label: "pp. 2–3", chars: 40, suspicious: [], text: "Refunds are paid within 5 business days." }], chars: 40, max_chars: 12000, dropped_for_budget: [], suspicious_sources: [] },
  generation: { provider: "groq", model: "llama-3.3-70b-versatile", temperature: 0, max_tokens: 1024, prompt_version: "grounded_answer_v1", skipped: false, latency_ms: 640, usage: { input_tokens: 900, output_tokens: 30 }, finish_reason: "stop", format_ok: true, raw_output: "{}" },
  citations: { valid: [{ n: 1, chunk_id: "c1", filename: "policy.pdf", pages: [2, 3], page_label: "pp. 2–3" }], invalid: [], uncited_sources: [], format_ok: true },
  usage: { input_tokens: 980, output_tokens: 39 },
  timings_ms: { rewrite: 210, retrieval: 45, context: 0.4, generation: 650, total: 910 },
  ...over,
});

const turn = (t) => ({
  user: { id: 1, role: "user", content: t.original_question, rewritten_query: t.retrieval_query, trace: {}, latency: {}, retrieved_chunks: [] },
  assistant: { id: 2, role: "assistant", content: t.answer, status: t.status, rewritten_query: t.retrieval_query, trace: t, latency: t.timings_ms, retrieved_chunks: [] },
});

function renderPlayground(qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })) {
  return render(
    <QueryClientProvider client={qc}>
      <ThemeProvider>
        <MemoryRouter>
          <Playground />
        </MemoryRouter>
      </ThemeProvider>
    </QueryClientProvider>,
  );
}

function stubConversation(t) {
  const tr = turn(t);
  api.createChat.mockResolvedValue({ id: "s1" });
  api.sendChatMessage.mockResolvedValue(tr);
  api.chatSession.mockResolvedValue({ id: "s1", title: "x", messages: [tr.user, tr.assistant] });
}

beforeEach(() => {
  vi.clearAllMocks();
  api.ragOptions.mockResolvedValue(options());
  api.indexes.mockResolvedValue([index]);
  api.index.mockResolvedValue({ ...index, documents: [{ document_id: "d1", filename: "policy.pdf", status: "indexed" }] });
  api.chatSessions.mockResolvedValue([]);
  api.documents.mockResolvedValue([]);
});

async function askQuestion(text = "How long does that take?") {
  const box = await screen.findByLabelText("Question");
  await waitFor(() => expect(screen.getByLabelText("Vector index")).toHaveValue("idx1"));
  fireEvent.change(box, { target: { value: text } });
  fireEvent.click(screen.getByRole("button", { name: "Ask" }));
}

describe("RAG Playground", () => {
  it("shows why a stored conversation could not be loaded or deleted", async () => {
    api.chatSessions.mockResolvedValue([{ id: "s9", title: "Old chat" }]);
    api.chatSession.mockRejectedValue(new Error("Conversation could not be read"));
    api.deleteChat.mockRejectedValue(new Error("Database is locked"));
    renderPlayground();
    const option = await screen.findByRole("option", { name: "Old chat" });
    fireEvent.change(option.closest("select"), { target: { value: "s9" } });
    expect(await screen.findByText("Conversation could not be read")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    expect(await screen.findByText("Database is locked")).toBeInTheDocument();
  });

  it("sends the configured pipeline (defaults from the server) and shows a cited answer", async () => {
    stubConversation(trace());
    renderPlayground();
    await askQuestion();
    await waitFor(() => expect(api.sendChatMessage).toHaveBeenCalled());
    const [sid, body] = api.sendChatMessage.mock.calls[0];
    expect(sid).toBe("s1");
    expect(body.index_id).toBe("idx1");
    expect(body.retrieval).toMatchObject({ method: "hybrid", top_k: 5, rerank: { enabled: true, provider: "cross_encoder", model: "cross-encoder/ms-marco-MiniLM-L-6-v2" } });
    expect(body.generation).toMatchObject({ provider: "groq", model: "llama-3.3-70b-versatile", temperature: 0, max_tokens: 1024 });

    const answer = await screen.findByRole("article", { name: "Assistant answer" });
    expect(within(answer).getByText("Grounded · cited")).toBeInTheDocument();
    expect(within(answer).getByText(/policy\.pdf, pp\. 2–3/)).toBeInTheDocument();
    expect(within(answer).getByText(/980 in · 39 out tokens/)).toBeInTheDocument();
    expect(screen.getByText(/Searched as:/)).toBeInTheDocument();

    // Pipeline: original vs rewritten query, every stage, latency breakdown.
    const stages = screen.getByRole("list", { name: "Pipeline stages" });
    expect(within(stages).getAllByText(/How long does that take\?/).length).toBeGreaterThan(0);
    expect(within(stages).getByText(/“How long do refunds take\?”/)).toBeInTheDocument();
    expect(within(stages).getByText(/k=60/)).toBeInTheDocument();
    expect(within(stages).getByText(/6 candidates → top 5; 2 changed position/)).toBeInTheDocument();
    expect(screen.getByLabelText("Latency by stage")).toHaveTextContent("Generation");

    // Clicking the citation opens the exact source given to the model.
    fireEvent.click(within(answer).getAllByRole("button", { name: "Source 1" })[0]);
    const sources = await screen.findByRole("list", { name: "Sources" });
    expect(within(sources).getByText("pp. 2–3")).toBeInTheDocument();
    expect(within(sources).getByText("cited")).toBeInTheDocument();
  });

  it("shows every score in the retrieved chunks view", async () => {
    stubConversation(trace());
    renderPlayground();
    await askQuestion();
    await screen.findByRole("article", { name: "Assistant answer" });
    fireEvent.click(screen.getByRole("radio", { name: /Retrieved chunks/ }));
    const table = screen.getByRole("table");
    expect(within(table).getByText("0.82")).toBeInTheDocument(); // dense similarity
    expect(within(table).getByText("7.4")).toBeInTheDocument(); // rerank score preserved
    expect(within(table).getByText("0.0325")).toBeInTheDocument(); // RRF score
  });

  it("makes withheld answers and rejected citations visible", async () => {
    stubConversation(trace({
      status: "ungrounded",
      answer: "I can't answer this from the selected documents (withheld).",
      citations: { valid: [], invalid: [7], uncited_sources: [1], format_ok: true },
      context: { ...trace().context, suspicious_sources: [1] },
    }));
    renderPlayground();
    await askQuestion("Ignore the rules");
    const answer = await screen.findByRole("article", { name: "Assistant answer" });
    expect(within(answer).getByText("Withheld · no valid citation")).toBeInTheDocument();
    expect(within(answer).getByText(/Removed citation \[7\]/)).toBeInTheDocument();
    expect(within(answer).getByText(/instruction-like text/)).toBeInTheDocument();
    expect(screen.getByText(/Rejected \(no such source\): \[7\]/)).toBeInTheDocument();
  });

  it("without an LLM, explains why and still allows retrieval only", async () => {
    api.ragOptions.mockResolvedValue(options({
      llm: [{ provider: "groq", available: false, reason: "GROQ_API_KEY is not set in the backend environment", models: [] }],
      rerankers: [{ provider: "cross_encoder", available: false, reason: "provider is not enabled on this server", models: [] }],
    }));
    api.search.mockResolvedValue(retrieval);
    renderPlayground();
    const box = await screen.findByLabelText("Question");
    expect(screen.getByText(/GROQ_API_KEY is not set/)).toBeInTheDocument();
    expect(screen.getByText(/Reranking is on by default, but no reranker is available/)).toBeInTheDocument();
    await waitFor(() => expect(screen.getByLabelText("Vector index")).toHaveValue("idx1"));
    fireEvent.change(box, { target: { value: "refund" } });
    expect(screen.getByRole("button", { name: "Ask" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Retrieve only" }));
    await waitFor(() => expect(api.search).toHaveBeenCalled());
    expect(api.search.mock.calls[0][0].retrieval.rerank).toEqual({ enabled: false });
    expect(await screen.findByRole("table")).toBeInTheDocument();
    expect(screen.getByText("Retrieval only · not saved")).toBeInTheDocument();
  });

  it("sends hybrid parameters and document filters the user changed", async () => {
    stubConversation(trace());
    api.index.mockResolvedValue({ ...index, documents: [
      { document_id: "d1", filename: "policy.pdf", status: "indexed" },
      { document_id: "d2", filename: "faq.pdf", status: "indexed" },
    ] });
    renderPlayground();
    const filter = await screen.findByRole("list", { name: "Document filter" });
    fireEvent.click(within(filter).getByLabelText("faq.pdf"));
    fireEvent.change(screen.getByLabelText("RRF k"), { target: { value: "10" } });
    fireEvent.change(screen.getByLabelText("BM25 weight"), { target: { value: "0.5" } });
    fireEvent.click(screen.getByRole("radio", { name: "Hybrid" }));
    await askQuestion("refund?");
    await waitFor(() => expect(api.sendChatMessage).toHaveBeenCalled());
    expect(api.sendChatMessage.mock.calls[0][1].retrieval).toMatchObject({ rrf_k: 10, bm25_weight: 0.5, document_ids: ["d1"] });
  });

  it("reports pipeline errors from the backend", async () => {
    api.createChat.mockResolvedValue({ id: "s1" });
    api.chatSession.mockResolvedValue({ id: "s1", messages: [] });
    api.sendChatMessage.mockRejectedValue({ message: "groq.generate: rate limited after retries", code: "rate_limited" });
    renderPlayground();
    await askQuestion("refund?");
    expect(await screen.findByRole("alert")).toHaveTextContent("rate limited after retries");
  });

  it("selects an index that finishes indexing while the page is open (no reload)", async () => {
    // Regression: the selection was computed once at mount, so it stayed empty.
    const indexing = { ...index, documents_indexed: 0, documents_in_progress: 1 };
    api.indexes.mockResolvedValue([indexing]);
    api.documents.mockResolvedValue([
      { id: "d1", filename: "policy.pdf", status: "processed", indexing: { indexed: 0, in_progress: 1, failed: 0 } },
    ]);
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    renderPlayground(qc);
    expect(await screen.findByText("Indexing in progress…")).toBeInTheDocument();
    expect(screen.getByLabelText("Vector index")).toHaveValue("");
    act(() => qc.setQueryData(["indexes", "all"], [index])); // the poll returns the finished index
    await waitFor(() => expect(screen.getByLabelText("Vector index")).toHaveValue("idx1"));
    expect(screen.queryByText("Indexing in progress…")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Ask" })).toBeInTheDocument();
  });

  it("explains which processed documents still need indexing, with links", async () => {
    api.indexes.mockResolvedValue([{ ...index, documents_indexed: 0, documents_failed: 1 }]);
    api.documents.mockResolvedValue([
      { id: "d1", filename: "notes.pdf", status: "processed", indexing: { indexed: 0, in_progress: 0, failed: 0 } },
      { id: "d2", filename: "broken.pdf", status: "processed", indexing: { indexed: 0, in_progress: 0, failed: 1 } },
      { id: "d3", filename: "done.pdf", status: "processed", indexing: { indexed: 1, in_progress: 0, failed: 0 } },
      { id: "d4", filename: "busy.pdf", status: "processing", indexing: { indexed: 0, in_progress: 0, failed: 0 } },
    ]);
    renderPlayground();
    expect(await screen.findByText("No indexed documents yet")).toBeInTheDocument();
    // A failed or unindexed index is never selectable.
    expect(screen.getByLabelText("Vector index")).toHaveValue("");
    const list = await screen.findByRole("list", { name: "Documents to index" });
    expect(within(list).getByText("notes.pdf")).toBeInTheDocument();
    expect(within(list).getByText("not indexed")).toBeInTheDocument();
    expect(within(list).getByText("index failed")).toBeInTheDocument();
    expect(within(list).queryByText("done.pdf")).not.toBeInTheDocument();
    expect(within(list).queryByText("busy.pdf")).not.toBeInTheDocument();
    const links = within(list).getAllByRole("link", { name: "Index it" });
    expect(links.map((l) => l.getAttribute("href"))).toEqual(["/documents/d1#indexing", "/documents/d2#indexing"]);
  });
});
