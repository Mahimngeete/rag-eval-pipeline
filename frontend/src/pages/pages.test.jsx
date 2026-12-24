import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../api/client";
import { ThemeProvider } from "../context/ThemeProvider";
import IndexPanel from "../components/indexes/IndexPanel";
import ChunkExplorer from "./ChunkExplorer";
import DocumentDetail from "./DocumentDetail";
import Documents from "./Documents";

vi.mock("../api/client", () => ({
  api: {
    health: vi.fn(),
    uploadLimits: vi.fn(),
    documents: vi.fn(),
    document: vi.fn(),
    pages: vi.fn(),
    uploadDocuments: vi.fn(),
    reprocessDocument: vi.fn(),
    deleteDocument: vi.fn(),
    documentFileUrl: (id) => `/api/documents/${id}/file`,
    chunkStrategies: vi.fn(),
    previewChunks: vi.fn(),
    embeddingProviders: vi.fn(),
    indexDocument: vi.fn(),
    documentIndexes: vi.fn(),
    indexes: vi.fn(),
    index: vi.fn(),
    deleteIndex: vi.fn(),
  },
}));

const doc = (over = {}) => ({
  id: "d1",
  filename: "handbook.pdf",
  original_filename: "handbook.pdf",
  file_type: "pdf",
  size_bytes: 2048,
  page_count: 3,
  status: "processed",
  error: null,
  uploaded_at: "2026-12-21T10:00:00Z",
  processed_at: "2026-12-21T10:00:01Z",
  paginated: true,
  warnings: [],
  metadata: {},
  ...over,
});

const providers = {
  device: "cpu",
  cache_enabled: true,
  providers: [
    { provider: "fastembed", available: true, reason: null, models: [{ model: "BAAI/bge-small-en-v1.5", dimension: 384, label: "BGE small" }] },
    { provider: "gemini", available: false, reason: "GEMINI_API_KEY is not set", models: [{ model: "gemini-embedding-001", dimension: 768, label: "Gemini" }] },
  ],
};

const indexSummary = (over = {}) => ({
  index_id: "idx1",
  collection_name: "rb_idx1",
  distance_metric: "cosine",
  chunking_config_id: "cc1",
  chunking_strategy: "fixed",
  chunking_params: { chunk_size: 800, chunk_overlap: 120 },
  embedding_config_id: "ec1",
  embedding_provider: "fastembed",
  embedding_model: "BAAI/bge-small-en-v1.5",
  embedding_dimension: 384,
  embedding_params: {},
  created_at: "2026-12-21T10:00:00Z",
  documents_indexed: 1,
  documents_failed: 0,
  documents_in_progress: 0,
  chunks_indexed: 42,
  vectors_in_store: 42,
  total_embed_ms: 840,
  embed_ms_per_chunk: 20,
  cache_hits: 0,
  cache_misses: 42,
  ...over,
});

function renderAt(path, element, routePath) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <ThemeProvider>
        <MemoryRouter initialEntries={[path]}>
          <Routes>
            <Route path={routePath} element={element} />
          </Routes>
        </MemoryRouter>
      </ThemeProvider>
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  vi.clearAllMocks();
  api.uploadLimits.mockResolvedValue({ max_upload_mb: 25, max_files_per_upload: 20, allowed_extensions: [".pdf", ".txt"] });
  api.indexes.mockResolvedValue([]);
  api.documentIndexes.mockResolvedValue([]);
  api.embeddingProviders.mockResolvedValue(providers);
});

describe("Documents page", () => {
  it("shows the empty state from a real (empty) backend response", async () => {
    api.documents.mockResolvedValue([]);
    renderAt("/documents", <Documents />, "/documents");
    expect(await screen.findByText("No documents yet")).toBeInTheDocument();
    expect(await screen.findByText(/up to 25 MB each/)).toBeInTheDocument();
  });

  it("surfaces failures and scanned-page warnings instead of hiding them", async () => {
    api.documents.mockResolvedValue([
      doc({ id: "a", filename: "scan.pdf", status: "failed", error: "No extractable text: the document appears to be scanned" }),
      doc({
        id: "b",
        filename: "mixed.pdf",
        status: "processed_with_warnings",
        warnings: [{ code: "image_only_pages", severity: "warning", message: "1 page contains images but no extractable text", pages: [2] }],
      }),
    ]);
    renderAt("/documents", <Documents />, "/documents");
    expect(await screen.findByText(/appears to be scanned/)).toBeInTheDocument();
    expect(screen.getByText(/1 page contains images/)).toBeInTheDocument();
    expect(screen.getByText("Failed")).toBeInTheDocument();
    expect(screen.getByText("Processed · warnings")).toBeInTheDocument();
  });

  it("shows whether each processed document is searchable, with a link to index it", async () => {
    api.documents.mockResolvedValue([
      doc({ id: "a", filename: "new.pdf", status: "processed", indexing: { indexed: 0, in_progress: 0, failed: 0 } }),
      doc({ id: "b", filename: "ok.pdf", status: "processed", indexing: { indexed: 2, in_progress: 0, failed: 0 } }),
      doc({ id: "c", filename: "busy.pdf", status: "processed", indexing: { indexed: 0, in_progress: 1, failed: 0 } }),
      doc({ id: "d", filename: "bad.pdf", status: "processed", indexing: { indexed: 0, in_progress: 0, failed: 1 } }),
    ]);
    renderAt("/documents", <Documents />, "/documents");
    expect(await screen.findByText("not indexed")).toBeInTheDocument();
    expect(screen.getByText("searchable · 2 indexes")).toBeInTheDocument();
    expect(screen.getByText("indexing…")).toBeInTheDocument();
    expect(screen.getByText("index failed")).toBeInTheDocument();
    const links = screen.getAllByRole("link", { name: "Index" }).map((l) => l.getAttribute("href"));
    expect(links).toEqual(["/documents/a#indexing", "/documents/d#indexing"]);
  });

  it("shows the backend error envelope when listing fails", async () => {
    api.documents.mockRejectedValue({ code: "network_error", message: "Cannot reach the RAGBench backend" });
    renderAt("/documents", <Documents />, "/documents");
    expect(await screen.findByRole("alert")).toHaveTextContent("Cannot reach the RAGBench backend");
  });

  it("reports each uploaded file's outcome", async () => {
    api.documents.mockResolvedValue([]);
    api.uploadDocuments.mockResolvedValue({
      created: 1,
      duplicates: 1,
      rejected: 1,
      results: [
        { filename: "a.pdf", status: "created", document: doc(), error: null },
        { filename: "b.pdf", status: "duplicate", document: doc(), error: { code: "duplicate_file", message: "Identical content already uploaded as 'a.pdf'" } },
        { filename: "c.png", status: "rejected", document: null, error: { code: "unsupported_format", message: "Unsupported file type '.png'" } },
      ],
    });
    renderAt("/documents", <Documents />, "/documents");
    const input = await screen.findByTestId("file-input");
    fireEvent.change(input, { target: { files: [new File(["x"], "a.pdf")] } });
    const list = await screen.findByRole("list", { name: "Upload results" });
    expect(within(list).getByText("Uploaded")).toBeInTheDocument();
    expect(within(list).getByText("Duplicate")).toBeInTheDocument();
    expect(within(list).getByText(/Unsupported file type/)).toBeInTheDocument();
  });
});

const strategies = {
  tokenizer: "cl100k_base",
  strategies: [
    { name: "fixed", label: "Fixed-size", description: "", available: true, defaults: { chunk_size: 800, chunk_overlap: 120, separators: ["\n\n", "\n"] }, schema: { properties: {} } },
    { name: "large", label: "Large chunks", description: "", available: true, defaults: { chunk_size: 2500, chunk_overlap: 300, separators: ["\n"] }, schema: { properties: {} } },
    { name: "semantic", label: "Semantic", description: "", available: false, unavailable_reason: "Semantic chunking needs an embedding provider; none is available yet.", defaults: null, schema: {} },
  ],
};

const preview = (strategy) => ({
  document_id: "d1",
  strategy,
  config_id: `cfg-${strategy}`,
  params: {},
  elapsed_ms: 3.2,
  truncated: false,
  stats: { count: 2, chars: { min: 10, max: 20, mean: 15 }, tokens: { mean: 4 }, multi_page_chunks: 1, tokenizer: "cl100k_base" },
  chunks: [
    { index: 0, text: `${strategy} first chunk`, char_start: 0, char_end: 10, pages: [1], page_start: 1, page_end: 1, char_count: 10, token_count: 3 },
    { index: 1, text: `${strategy} spanning chunk`, char_start: 8, char_end: 28, pages: [1, 2], page_start: 1, page_end: 2, char_count: 20, token_count: 5 },
  ],
});

describe("Chunk Explorer", () => {
  beforeEach(() => {
    api.documents.mockResolvedValue([doc()]);
    api.chunkStrategies.mockResolvedValue(strategies);
    api.pages.mockResolvedValue({
      document_id: "d1",
      paginated: true,
      total_chars: 28,
      pages: [
        { page_number: 1, char_start: 0, char_end: 12, clean_text: "fixed first ", image_only: false },
        { page_number: 2, char_start: 13, char_end: 28, clean_text: "spanning chunk.", image_only: false },
        { page_number: 3, char_start: null, char_end: null, clean_text: "", image_only: true },
      ],
    });
    api.previewChunks.mockImplementation((_id, strategy) => Promise.resolve(preview(strategy)));
  });

  it("explains why semantic chunking is unavailable", async () => {
    renderAt("/chunks?doc=d1", <ChunkExplorer />, "/chunks");
    expect((await screen.findAllByText(/needs an embedding provider/)).length).toBeGreaterThan(0);
  });

  it("runs available strategies side by side with real stats and page references", async () => {
    renderAt("/chunks?doc=d1", <ChunkExplorer />, "/chunks");
    const runBtn = await screen.findByRole("button", { name: "Run chunking" });
    await waitFor(() => expect(runBtn).toBeEnabled());
    fireEvent.click(runBtn);

    await waitFor(() => expect(api.previewChunks).toHaveBeenCalledTimes(2)); // semantic not requested
    expect(api.previewChunks).toHaveBeenCalledWith("d1", "fixed", { chunk_size: 800, chunk_overlap: 120, separators: ["\n\n", "\n"] });

    const fixedList = await screen.findByRole("list", { name: "Fixed-size chunks" });
    expect(within(fixedList).getByText("pp. 1–2")).toBeInTheDocument();
    expect(within(fixedList).getByText("20 chars")).toBeInTheDocument();
    expect(screen.getByRole("list", { name: "Large chunks chunks" })).toBeInTheDocument();

    // Selecting a chunk opens the source preview, including the scanned-page placeholder in full view.
    fireEvent.click(within(fixedList).getByText("fixed spanning chunk"));
    expect(await screen.findByText(/chunk #1/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("radio", { name: "Full document" }));
    expect(await screen.findByText(/likely scanned/)).toBeInTheDocument();
  });
});

describe("Vector indexes", () => {
  it("lists indexes with real counts for embedding comparison", async () => {
    api.documents.mockResolvedValue([doc()]);
    api.indexes.mockResolvedValue([
      indexSummary(),
      indexSummary({ index_id: "idx2", embedding_model: "sentence-transformers/all-MiniLM-L6-v2", embedding_provider: "sentence_transformers", vectors_in_store: 40, embed_ms_per_chunk: 9.5 }),
    ]);
    renderAt("/documents", <Documents />, "/documents");
    expect(await screen.findByText("Vector indexes · 2")).toBeInTheDocument();
    expect(screen.getByText("sentence-transformers/all-MiniLM-L6-v2")).toBeInTheDocument();
    // A vector count that disagrees with indexed chunks is flagged, not hidden.
    expect(screen.getByTitle("Vector count differs from indexed chunks")).toHaveTextContent("40");
  });

  it("offers only available models and reports reuse of an identical config", async () => {
    api.chunkStrategies.mockResolvedValue(strategies);
    api.indexDocument.mockResolvedValue({
      index: indexSummary(),
      entry: { index_id: "idx1", document_id: "d1", status: "indexed", chunk_count: 42, embed_ms: 840, stats: {}, error: null, job_id: null, updated_at: "2026-12-21T10:00:00Z" },
      reused: true,
      job_id: null,
    });
    renderAt("/documents/d1", <IndexPanel docId="d1" />, "/documents/:id");
    const model = await screen.findByLabelText("Embedding model");
    const options = within(model).getAllByRole("option").map((o) => o.textContent);
    expect(options).toEqual(["BGE small · 384d"]); // gemini (no key) is not offered
    expect(screen.getByText("Not indexed yet")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Index document" }));
    await waitFor(() => expect(api.indexDocument).toHaveBeenCalled());
    expect(api.indexDocument).toHaveBeenCalledWith("d1", {
      chunking: { strategy: "fixed", params: { chunk_size: 800, chunk_overlap: 120, separators: ["\n\n", "\n"] } },
      embedding: { provider: "fastembed", model: "BAAI/bge-small-en-v1.5" },
      distance_metric: "cosine",
      force: false,
    });
    expect(await screen.findByText(/nothing\s+was re-embedded/)).toBeInTheDocument();
  });

  it("shows indexing failures with their error code", async () => {
    api.chunkStrategies.mockResolvedValue(strategies);
    api.indexes.mockResolvedValue([indexSummary({ documents_indexed: 0, documents_failed: 1 })]);
    api.documentIndexes.mockResolvedValue([
      { index_id: "idx1", document_id: "d1", status: "failed", chunk_count: 0, embed_ms: null, stats: { error_code: "rate_limited" }, error: "gemini.embed: rate limited after retries", job_id: "j1", updated_at: "2026-12-21T10:00:00Z" },
    ]);
    renderAt("/documents/d1", <IndexPanel docId="d1" />, "/documents/:id");
    expect(await screen.findByText(/rate limited after retries/)).toBeInTheDocument();
    expect(screen.getByText("(rate_limited)")).toBeInTheDocument();
  });
});

describe("Document detail", () => {
  it("keeps the dialog open and shows why a delete failed", async () => {
    api.document.mockResolvedValue({
      id: "d1", filename: "policy.pdf", original_filename: "policy.pdf", file_type: "pdf", status: "processed", size_bytes: 10, page_count: 1,
      metadata: {}, uploaded_at: "2026-12-21T10:00:00Z", indexing: { indexed: 0, in_progress: 0, failed: 0 },
    });
    api.pages.mockResolvedValue({ paginated: true, pages: [] });
    api.documentIndexes.mockResolvedValue([]);
    api.chunkStrategies.mockResolvedValue(strategies);
    api.indexes.mockResolvedValue([]);
    api.deleteDocument.mockRejectedValue(new Error("The file is in use"));
    renderAt("/documents/d1", <DocumentDetail />, "/documents/:id");
    fireEvent.click(await screen.findByRole("button", { name: "Delete" }));
    const dialog = await screen.findByRole("dialog");
    fireEvent.click(within(dialog).getByRole("button", { name: "Delete" }));
    expect(await within(dialog).findByText("The file is in use")).toBeInTheDocument();
  });
});
