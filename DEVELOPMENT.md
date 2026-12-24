# RAGBench — Development Log

Living record of what is built, what is pending, the architectural decisions taken,
and known issues. Updated at the end of every phase.

## Status

| Phase | Scope | Status |
|---|---|---|
| 1 | Architecture, project setup, foundation | ✅ Complete (2026-12-21) |
| 2 | Document ingestion, preprocessing, chunking | ✅ Complete (2026-12-21) |
| 3 | Embedding providers, ChromaDB integration, indexing jobs | ✅ Complete (2026-12-21) |
| 4 | Retrieval (dense/BM25/hybrid/rerank), generation, conversational RAG | ✅ Complete (2026-12-21) |
| 5 | Evaluation & benchmarking: datasets, retrieval/answer metrics, LLM judge, refusal, experiments, comparison dashboard | ✅ Complete (2026-12-23) — LLM judge/providers tested with fakes, **not live-verified** |
| 6 | Overview, Settings, UI polish (revised roadmap) | ✅ Complete (2026-12-23), awaiting approval. Providers still **not live-verified** |
| 7 | Integration and production hardening, real-provider validation | 🟡 In progress (2026-12-23): audit, hardening, verification tooling done; **live verification waiting for rotated keys** |
| 8 | Deployment (Docker, compose, health checks) | Pending |

## Tested environment

- Windows 11, Python **3.12.16** (managed by `uv` 0.14.0), Node 26.13
- Backend pins: `backend/uv.lock` (authoritative) → exported to `backend/requirements.txt`
  and `backend/requirements-dev.txt` (regenerate with `uv export`, see below)
- Key versions: FastAPI 0.168.3, Pydantic 2.14.4, SQLAlchemy 2.1.10, Alembic 1.20.1,
  ChromaDB 1.5.9, structlog 26.1.0, PyMuPDF 2.3, python-docx 1.2.0,
  langchain-text-splitters 1.2.0, tiktoken 0.14.0, charset-normalizer 3.5.3, NumPy 2.5.5,
  fastembed 0.10.0 (onnxruntime 1.32.0), sentence-transformers 6.3.0 (transformers 5.27.1,
  tokenizers 0.23.3), torch 2.16.0+cpu (CPU wheel index, see pyproject), google-genai 1.20.0,
  groq 1.7.0, matplotlib 3.11.2, seaborn 0.13.2 (pandas 3.1.2); frontend lint: ESLint 10 + react-hooks 7
- Frontend: React 19.3, Vite 8.4, Tailwind 4.3, React Router 7.18, TanStack Query 5.108,
  Axios 1.22, Recharts 3.11, Vitest 5.1

## Running locally

```powershell
# backend (from backend/)
uv sync                                   # create .venv from uv.lock
uv run uvicorn app.main:app --reload      # http://localhost:8000/docs
uv run pytest                             # tests (no API calls, no model downloads)
uv run pytest -m models                   # real local models on CPU (downloads ~200 MB once)
uv run pytest -m live                     # real Groq/Gemini calls (keys from the environment or .env)
uv run ruff check . ; uv run ruff format .

# frontend (from frontend/)
npm install
npm run dev                               # http://localhost:5173 (proxies /api -> :8000)
npm test
npm run lint                              # ESLint (react-hooks rules)
```

Migrations run automatically at startup (`RAGBENCH_AUTO_MIGRATE=true`). Manually:
`uv run alembic upgrade head`; new migration: `uv run alembic revision --autogenerate -m "..."`.

After changing dependencies: `uv export --no-hashes --no-dev --emit-index-url -o requirements.txt`
(the index URL is required for the `+cpu` torch wheel) and
`uv export --no-hashes --only-dev -o requirements-dev.txt`.

## Provider configuration and verification

1. Copy `.env.example` to `.env` in the repo root (gitignored; never commit it) and set
   `GROQ_API_KEY` and/or `GEMINI_API_KEY`. A blank or whitespace-only value counts as **not
   set**, and surrounding quotes or whitespace are stripped.
2. Restart the backend. Keys are read once at startup and are never returned by the API,
   logged or shown in the UI. Their values, and anything shaped like a Groq or Google key,
   are redacted from logs, API errors and stored error messages.
3. In **Settings → API keys and provider status**, each model has three separate statuses:
   - **Key configured**: the environment variable is set. Nothing is called.
   - **Reachable**: "Check connection" lists the provider's models with the key. This is
     free and also shows whether each catalog model is offered to that key.
   - **Verified**: a real request of that model completed. "Verify" sends one minimal
     request, after a confirmation that describes the cost:
     - LLM: a one-word reply, `max_tokens` = 256 (reasoning models spend part of it on hidden reasoning);
     - embedding: one short query, with the embedding cache bypassed.

     Normal use (Playground, evaluation) also marks a model verified. Fake or test
     providers never do: a fake answer returns `verified: false`.
4. A failure is shown with its code. Codes include:
   - `provider_auth_error`, `model_not_found`;
   - `rate_limited`, `provider_quota_exhausted`;
   - `provider_not_configured`, `provider_request_too_large`.

   The model is **never replaced** by another one. To use a different model, edit
   `configs/models.yaml`.
5. Optional: `uv run pytest -m live` repeats the check and verification for every catalog
   model, on a temporary database, plus the grounded-answer and injection tests.

Endpoints: `GET /api/providers`, `POST /api/providers/{groq|gemini}/check`,
`POST /api/providers/{groq|gemini}/verify` with body `{"kind": "llm"|"embedding", "model": "..."}`.

## Phase 1 — completed work

**Backend foundation (`backend/app`)**
- `core/config.py` — env settings (`RAGBENCH_*`, plus `GEMINI_API_KEY` / `GROQ_API_KEY` as
  `SecretStr`) and YAML catalog loader (`configs/models.yaml`, `presets.yaml`, `pricing.yaml`).
  No model names in Python code.
- `core/logging.py` — structlog, request-id bound via contextvars, sensitive-key redaction.
- `core/errors.py` — `AppError` hierarchy + handlers; one error envelope
  `{"error": {code, message, details, request_id}}` for app, validation, HTTP and unhandled errors.
- `core/retry.py` — exponential backoff with jitter, honours `retry_after`, raises
  `ProviderError` / `RateLimitedError` after exhaustion (never swallows).
- `core/rate_limit.py` — thread-safe sliding-window RPM limiter (per provider).
- `core/hashing.py` — canonical-JSON config hashing for content-addressed config/index IDs.
- `db/` — SQLAlchemy 2 models for the full approved data model (15 tables), SQLite with
  FK enforcement + WAL, Alembic initial migration (`render_as_batch` for SQLite).
- `services/embeddings/base.py`, `services/generation/base.py` — provider interfaces.
- API: `GET /api/health` (DB + Chroma liveness, provider key *presence* only),
  `GET /api/config/models`, Swagger at `/docs`. CORS restricted to configured origins.

**Frontend shell (`frontend/`)** — React + JS, Vite, Tailwind v4 tokens (dark-first,
navy/charcoal, blue/violet accents, light-mode toggle persisted), sidebar with all 8 routes,
live backend-health indicator, Axios client normalising the error envelope, TanStack Query.
Settings page shows real health/provider/model-catalog data. Other pages state plainly
which phase implements them — no mock data.

**Tests** — backend 20 (pytest): hashing, config/YAML, secret masking, CSV env parsing,
retry/backoff/429/Retry-After, rate limiter, fake providers, health, error envelope,
OpenAPI, migrations-match-models drift check. Frontend 6 (vitest): error normalisation,
navigation, honest unreachable-backend state, pending-page labelling.
End-to-end smoke: uvicorn + Vite proxy → `/api/health` returns `ok`.

## Architectural decisions

1. **React (JS) + Vite SPA** (PRD §10), Recharts in-browser; Matplotlib only server-side for
   exported reports. PRD §9's Streamlit mention superseded (user decision).
2. **Shared, content-addressed Chroma collections**: one collection per
   (chunking config × embedding config × distance). Identical configs reuse the index; no
   re-embedding. Experiments reference an index; vectors from different embedding spaces
   never share a collection.
3. **Chunks persisted in SQLite and Chroma.** SQLite is the source of truth (Chunk Explorer,
   BM25); Chroma stores vectors. Chunk IDs deterministic: hash(doc, chunking config, index).
4. **Pages tracked per chunk** (`page_start`, `page_end`, `pages[]`) — citations and
   retrieval ground truth both depend on it.
5. **Background jobs: in-process executor + `jobs` table** (no Celery/Redis). Jobs interrupted
   by a restart are marked `interrupted`; evaluation results commit per question.
6. **Experiment vs run**: experiment = immutable config snapshot; run = one execution.
7. **Fake providers live only in `tests/fakes/`** — the running app never falls back to fake
   output, so the UI can never display fabricated answers or scores.
8. **Provider SDKs used directly** (`google-genai`, `groq`) behind our interfaces; LangChain
   used where the PRD requires it (splitters) and for RAGAS wrappers.
9. **Own semantic chunker instead of LangChain `SemanticChunker`** (PRD allows "an
   equivalent modular implementation"): `SemanticChunker` does not return character
   offsets, so multi-page page mapping would be approximate.
10. **Non-paginated formats** (DOCX/TXT/MD) are stored as a single section (page 1,
    `paginated=false`); the UI shows "no pages" instead of inventing page numbers.
11. **Pages joined with a single newline** so text flows across page boundaries; empty
    pages contribute no span (a chunk crossing a scanned page cites only pages with text).
12. **Chunk previews are not persisted**; storing chunks is explicit (and will happen as part
    of indexing in Phase 3). Reprocessing a document deletes its chunks.

## Phase 2 — completed work

**Ingestion (`services/ingestion/`)**
- `validation.py` — content-based validation, each rejection with a specific code:
  `unsupported_format`, `empty_file`, `file_too_large`, `content_mismatch` (bytes don't match
  the extension, e.g. ZIP named .pdf), `corrupted_file` (PyMuPDF/ZIP open fails, zip-bomb
  ratio), `encrypted_file`, `binary_content`. Filename sanitisation strips paths (both
  separators), control/unsafe chars, Windows reserved names; keeps Unicode letters.
- Storage: files saved as `uploads/<document_id><ext>`; user filenames never touch a path;
  resolved paths are checked to stay inside the upload dir. Duplicates: sha256, also within
  one batch and under concurrent uploads (unique constraint).
- Loaders: PDF page-by-page (PyMuPDF, reading order, per-page error isolation, image counts),
  DOCX paragraphs + tables in document order, TXT/MD with encoding detection
  (UTF-8/BOM, UTF-16, charset-normalizer fallback).
- `cleaning.py` (`CLEANING_VERSION = v1`): line-break normalisation → NFC + ligatures +
  exotic spaces → control/invisible chars → repeated header/footer removal → whitespace.
  Math/technical symbols and ZWJ/ZWNJ preserved (no NFKC). **Raw extracted text is stored
  separately from cleaned text** (`document_pages.raw_text`), and removed header/footer
  lines are recorded per page.
- Scanned/image-only handling: pages with images and no text are flagged `image_only`;
  any such page → status `processed_with_warnings` with a warning listing the pages; no text
  at all → `failed` with an explicit "scanned / OCR not supported" message. Blank pages are
  an info-level note only.
- Processing runs as a background job (`services/jobs/runner.py`: thread pool + `jobs` table,
  `inline` mode for tests). On startup, interrupted jobs are marked `interrupted` and
  unprocessed documents are re-processed (idempotent).

**Chunking (`services/chunking/`)**
- `source.py` — pages joined into one text with recorded `[start, end)` spans; every chunk
  carries exact `char_start/char_end`, and its `pages` are computed from span overlap.
  Invariant tested for all strategies: `chunk.text == source[char_start:char_end]`.
- Fixed and large: LangChain `RecursiveCharacterTextSplitter` + offset recovery bounded by
  the overlap (duplicate passages map to their own page).
- Semantic: own offset-preserving implementation against the `EmbeddingProvider`
  interface (sentence segmentation → windowed embeddings → cosine distance → percentile /
  std / IQR threshold → merge-small / split-large). Diagnostics (distances, threshold,
  breakpoints) are returned for inspection.
- Content-addressed chunking config IDs (strategy + params + cleaning version); token counts
  via tiktoken `cl100k_base` (reported with the tokenizer name; `None` if unavailable).
- `services/embeddings/registry.py` — providers resolved by name; none registered in
  Phase 2, so semantic chunking returns `503 embedding_provider_unavailable`.

**API** — `POST /api/documents/upload` (per-file outcomes), `GET /api/documents`,
`GET /api/documents/{id}`, `GET /api/documents/{id}/pages?include_raw=`,
`GET /api/documents/{id}/file`, `POST /api/documents/{id}/process`,
`DELETE /api/documents/{id}`, `GET /api/chunks/strategies`,
`POST /api/chunks/{id}/preview`, `POST /api/chunks/{id}` (store, reuses identical config),
`GET /api/chunks/{id}?chunking_config_id=`, `GET /api/jobs[/{id}]`, `GET /api/config/upload`.

**Frontend** — Documents (drag-and-drop multi-upload with progress, per-file outcomes,
library table with status/warnings, reprocess, delete with confirmation; polls while
processing), Document detail (warnings with page links, metadata, page viewer with
cleaned/raw toggle, removed header/footer lines, scanned-page notices, original file link),
Chunk Explorer (document selector, compare-all or single-strategy view, per-strategy
parameter forms from server defaults, stats tiles, shared-bin size histograms (Recharts,
palette validated with the dataviz validator in light + dark), chunk cards with page refs
and char/token counts, source preview highlighting the chunk's exact range and its overlap
with neighbours, full-document view with scanned-page placeholders).

**Tests** — backend 106 (pytest), frontend 17 (vitest). Edge cases covered: page boundaries
and multi-page chunks, duplicate passages, repeated headers/footers (incl. numbered footers,
minority lines, mid-page repeats, numbered body text, empty pages), empty/blank/scanned/
partially scanned PDFs, corrupted/encrypted/mismatched/binary files, Unicode (NFC,
ligatures, math, non-Latin scripts, UTF-16, cp1252), unsafe filenames, duplicate uploads
(same batch and across uploads), semantic chunking with fake and hand-crafted providers.
End-to-end smoke through the Vite proxy on a 6-page PDF with headers, footers and a
scanned page.

**Bugs found by the Phase 2 tests and fixed**
- Header/footer detection treated digits as wildcards for all lines and deleted numbered
  body text ("Clause 1.1 …" on every page). Now digit-insensitive only for ≤ 8-word lines,
  and a pattern repeated within one page's zone is treated as content.
- Control-char removal ran before line-break normalisation, merging `\r`-separated lines.
- Pages joined with `\n\n` (the splitter's top-level separator) prevented chunks from ever
  spanning large pages. Pages are now joined with `\n`.

## Phase 3 — completed work

**Embedding providers** (`app/services/embeddings/`), all behind `EmbeddingProvider`
(`spec`, `embed_documents`, `embed_query`, optional `warm`):

- `FastEmbedProvider` (ONNX, default `BAAI/bge-small-en-v1.5`, passage/query paths) and
  `SentenceTransformersProvider` (PyTorch, optional `query_prompt`/`document_prompt` params).
  Lazy, thread-safe model loading; models cached under `data/models/`. Device from
  `RAGBENCH_EMBEDDING_DEVICE` (`cpu` default). `cuda` when unavailable → `device_unavailable`
  error (no silent CPU fallback). FastEmbed is forced to the requested device (its own
  default is AUTO). Catalog dimension is verified against the real model before use.
- `GeminiEmbeddingProvider` (`google-genai`): batches of `RAGBENCH_GEMINI_EMBEDDING_BATCH_SIZE`,
  shared client-side RPM limiter (`presets.yaml → rate_limits.gemini`), retry with backoff
  on 429/408/5xx/timeouts/connection errors honouring `Retry-After`; 400/401/403/404 fail
  immediately with `provider_bad_request` / `provider_auth_error` / `model_not_found`.
  `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types; vectors L2-normalised (needed with
  `output_dimensionality`). Without `GEMINI_API_KEY` it is registered as *unavailable with
  a reason*.
- `validate_vectors` checks every provider's output: count, dimension, finite values, not
  all-zero → `invalid_provider_response` / `embedding_dimension_mismatch`.
- **Registry** resolves only `(provider, model)` pairs from `configs/models.yaml` with a
  declared dimension; unknown → `embedding_model_unknown`, unavailable → reason. It refuses a
  factory that returns a different model. **No substitution anywhere.**
- **Embedding cache** (`embedding_cache` table): key = sha256(embedding config id, kind,
  text); vectors stored as float32. The wrapper deduplicates within a call and sends only
  unseen texts to the provider; an all-cached call never loads the model. Different
  model/dimension/params or query-vs-document never share entries.

**Vector store** (`app/services/vectorstore/chroma.py`): one collection per index
(`rb_<index_id>`), created with `embedding_function=None` (Chroma never embeds) and the
requested HNSW space (cosine/l2/ip). Dimension stored in collection metadata and checked
*before* any write or query. Upserts batched to Chroma's max batch size.

**Indexing** (`app/services/indexing/service.py`, job type `index_document`):
`index_id = hash(chunking_config_id, embedding_config_id, distance)`. Same request → same
index. If the document is already indexed there **and** Chroma holds exactly
`chunk_count` vectors for it, the request returns 200 `reused=true` with no job and no
embedding. Otherwise a background job: reuse stored chunks (or chunk + store), embed in
`RAGBENCH_INDEX_BATCH_SIZE` batches, validate, upsert with page metadata, verify the
vector count. Any failure removes the document's vectors from that collection (no
half-indexed documents) and records error + code. Reprocessing or deleting a document purges
its vectors from every index; dropping an index keeps chunks and the cache. Jobs interrupted
by a restart are marked failed.

**Measurements** per (index, document): chunk/embed/store/model-load ms, batches, cache
hits/misses. Embedding speed (`embed_ms_per_chunk`) counts only chunks actually computed by
the model — model loading and cache hits excluded; a cache-only re-index keeps the previous
real measurement (`measurement_from_previous_run`).

**API**: `POST /api/documents/{id}/index`, `GET /api/documents/{id}/indexes`,
`GET /api/indexes` (comparison metrics incl. live Chroma vector counts), `GET/DELETE
/api/indexes/{id}`, `GET /api/embeddings/providers`.

**Frontend**: Document page → *Vector indexing* (model limited to available providers,
chunking strategy + params, distance, force; reuse message; per-index status/errors/timings
with polling). Documents page → *Vector indexes* comparison table + per-chunk speed chart
(single series, value labels, tooltip; table as accessible view; mismatched vector counts
flagged). Settings → *Embedding providers* (device, cache, availability + reasons). Chunk
Explorer's semantic strategy now offers only available models.

**Tests**: 156 backend (+3 opt-in), 20 frontend. Covered: Gemini 429 with Retry-After,
rate-limited after retries, 5xx/timeout/connection retries, non-retried 4xx with codes,
empty/short/wrong-dimension/NaN/null responses, batching, RPM limiter, missing key; local
providers (wrong dimension/count, prompts, CUDA unavailable, unsupported model, wrong
declared dimension, load failure); registry rules; cache dedupe/isolation/load skipping;
Chroma dimension guard/delete/query; index reuse without embedding, force re-index from
cache, isolated configs, mid-document failure rollback, dimension mismatch never stored,
unknown/unavailable models rejected, vector purge on delete/reprocess, conflicts, semantic
chunking through indexing. Opt-in `-m models` ran BGE small and MiniLM on CPU and passed.
End-to-end smoke through the Vite proxy with real FastEmbed + Sentence Transformers passed
(reuse, cache, distinct indexes, correct top hit with page metadata, purge on delete).

### Phase 3 decisions

- **Cache in SQLite, not Chroma**: an index can be dropped and rebuilt without re-embedding;
  the cache is independent of chunking.
- **Reuse requires the vectors to be present**, not just a DB row: if Chroma was cleared,
  the entry is re-indexed instead of falsely reported as reused.
- **Embed and store per batch, roll back on failure**: bounded memory and visible progress,
  and an index never contains a partial document.
- **CPU-only torch wheel** pinned via an explicit uv index (≈200 MB instead of ≈2.5 GB CUDA).
  Using CUDA later means switching that index to a CUDA wheel and setting
  `RAGBENCH_EMBEDDING_DEVICE=cuda`; FastEmbed needs `onnxruntime-gpu`.
- Tests disable all real providers (`enabled_embedding_providers=[]`) and use the hashing
  fake, so CI never downloads a model or calls an API.

### Phase 3 issues found and fixed

- First smoke run reported 22 s / 67 s "embedding time" — it included model download/load;
  a forced re-index from cache overwrote it with ~1 ms. Fixed as described in *Measurements*.
- Cache hit counter ignored duplicates within one batch.
- The `live` pytest marker was documented as deselected but wasn't; `addopts` now
  deselects `live` and `models`.
- `requirements.txt` lacked the PyTorch index for the `+cpu` wheel (`--emit-index-url`).

## Phase 4 — completed work

**Retrieval** (`app/services/retrieval/`), over one vector index (chunking × embedding ×
distance), optionally restricted to selected documents:

- *Dense*: query embedded with the index's own embedding model (query cache applies), Chroma
  search, cosine similarity recovered from the distance (`1-d` cosine/ip, `1-d/2` squared L2;
  all vectors are unit length).
- *BM25*: in-house Okapi BM25 (k1 1.2, b 0.75, Lucene IDF) over the index's chunks; tokens are
  lower-cased words, English stop words removed, light plural folding. Index built per
  (index, document set, indexed-at signature) and LRU-cached.
- *Hybrid*: weighted RRF `Σ wᵢ/(k + rankᵢ)`, deterministic tie-breaks. BM25-only candidates get
  their dense similarity computed from stored vectors so the threshold applies uniformly.
- Configurable per request (defaults in `presets.yaml`): method, top-K, candidates per
  retriever, similarity threshold (dense; not applicable to pure BM25 - reported as a note),
  RRF k, dense/BM25 weights, document filter. Selecting a document that is not indexed is an
  error (`documents_not_indexed`), never silently ignored.
- *Reranking*: Sentence Transformers `CrossEncoder` (model from the catalog, CPU default,
  `RAGBENCH_RERANKER_DEVICE`), candidate count and final count configurable, optional. Every
  candidate keeps dense / BM25 / RRF / rerank scores **and** ranks. Reranking enabled but
  unavailable → error (`reranker_provider_unavailable`), not skipped.

**Generation** (`app/services/generation/providers.py`): `GroqLLM` and `GeminiLLM` behind
`LLMProvider`; models only from `configs/models.yaml` (registry, no substitution); temperature
and token limit per request; SDK retries off, our retry on 429/408/409/5xx/timeouts/connection
errors honouring Retry-After; 401/403 → `provider_auth_error`, 404 → `model_not_found`,
400/422 → `provider_bad_request` (no retry); per-provider RPM limiter; empty completion is an
error. Latency measured around the successful request; token usage copied from the response
(`None` when not reported — never estimated). Gemini `thinking_budget` set via catalog params.

**Grounded answers** (`app/services/rag/`, prompt `grounded_answer_v1`):
- Context: retrieved chunks become numbered `<source id=n document=… pages=…>` blocks in the
  *user* message; page labels come from each chunk's real page mapping (`pp. 1–3` for chunks
  spanning pages; no page numbers invented for unpaginated formats). Character budget
  (`max_context_chars`) — chunks that would exceed it are skipped and reported.
- The model must return JSON `{answer, insufficient_context}`. Citations `[n]` are parsed and
  validated: numbers that match no supplied source are removed and reported; an answer with no
  valid citation is **withheld** (status `ungrounded`; raw output kept in the trace); explicit
  insufficiency → `insufficient_context`. If retrieval returns nothing, the LLM is not called.
- **Prompt injection**: retrieved text is declared untrusted in the system prompt, never placed
  in the system prompt, delimiter-like tags (`</source>`, `<sources>`, `</question>`) inside
  documents or the question are neutralised so content cannot leave its block, and
  instruction-like text is flagged per source (shown in the UI). An answer produced by
  obeying an injection carries no valid citation and is withheld.

**Conversational RAG**: chat sessions + messages (migration `db7dc669e811`). Follow-ups are
rewritten into standalone queries (`query_rewrite`: auto = only with history / always /
never; `query_rewrite_v1`); failures fall back to the original question visibly. The user
message stores the original question **and** the rewritten query; the assistant message stores
status, a retrieval snapshot (text + all scores at that moment) and the full trace. History
answers are passed without old `[n]` markers. A failed turn stores nothing.

**API**: `GET /api/rag/options`, `POST /api/retrieval/search` (retrieval only),
`POST /api/rag/answer` (single turn), `POST/GET/DELETE /api/chat/sessions[/{id}]`,
`POST /api/chat/sessions/{id}/messages`. Every answer returns the full trace: rewrite,
retrieval stages and candidates, context sources, generation (model, tokens, latency, finish
reason, raw output), citation validation, per-stage timings.

**Playground** (`/playground`): configuration (index = embedding model × chunking, document
filter, method, top-K, candidates, threshold, RRF k/weights, reranker toggle/model/candidates,
LLM, temperature, max tokens, rewrite mode — all defaults and availability from the server,
unavailable options disabled with the reason); conversation with `[n]` citation chips, status
badges (grounded / insufficient / withheld), rejected-citation and injection notices, latency
and token strip; *Pipeline inspector*: the six stages (question → rewriting → retrieval →
reranking → context → generation + citation validation) with their real measurements, a
per-stage latency breakdown, raw model output; *Retrieved chunks* with every score and rank;
*Sources* exactly as given to the model. "Retrieve only" works without any LLM key.

**Tests**: 212 backend (+5 opt-in), 26 frontend. New: hand-computed BM25 and RRF values, RRF
weights/k/ties/duplicates, config validation, dense/BM25/hybrid ranking through the API,
threshold, document filters, reranking with preserved scores, unavailable reranker/LLM,
grounded answers with exact page mapping (incl. a 3-page chunk), hallucinated citation
removal, withheld uncited answers, model-reported and retrieval-empty insufficiency (LLM not
called), non-JSON output, missing usage, prompt-injection isolation (system prompt untouched,
injected text only inside the source block, breakout neutralised, flagged, obeying model
withheld), question delimiter escape, follow-up rewriting with history and original/rewritten
storage, rewrite fallback, provider failure storing nothing, Groq/Gemini error mapping
(429+Retry-After, exhausted 429, 5xx/timeout/connection retry, 401/403/404/400 fail-fast,
empty completion, usage mapping, rate limiter). Frontend: request built from server defaults,
cited answer → source panel, pipeline stages, all scores, withheld/rejected display, no-LLM
retrieval-only flow, hybrid params + document filter, backend errors. Opt-in: real
cross-encoder (`-m models`, passed); real Groq/Gemini grounded + injection test (`-m live`,
**not run — no keys configured**). Real-stack smoke: FastEmbed index, dense/BM25/hybrid,
real cross-encoder reranking, 503 with reason when no LLM key.

### Phase 4 decisions

- Defaults follow the agreed preferences (hybrid, reranking on, Groq). These are defaults,
  not claims: the smoke run already shows BM25 returning nothing for a paraphrased question
  ("money back" vs "refund") where dense retrieval succeeds — Phase 5 compares configurations.
- Withhold uncited answers rather than display them with a warning: a grounded-QA system
  should not present unsupported text as an answer; the raw output remains inspectable.
- BM25 implemented in-house (≈60 lines) so every score is explainable in the UI; no extra
  dependency. In-memory per index/document set — fine for a single-user benchmark corpus.
- Query rewriting uses the selected answer LLM (no separate model setting yet).
- ESLint added to the frontend (it was missing); its react-hooks rules found setState-in-effect
  patterns in IndexPanel/ChunkExplorer/Playground and a render-time mutation in SourcePreview,
  all fixed by deriving state instead of syncing it.

## Phase 5 — completed work

Goal: show *which* configuration performs better, *why* (one controlled factor at a time) and
*where it fails* (per question), without inventing ground truth or results.

### Datasets (`app/services/evaluation/datasets.py`, `/api/datasets`)

- Questions carry: text, expected answer (optional), graded relevant **pages** per document
  (grade 1–3, optional per-page grades), optional chunk-level labels `{chunk_id: grade}`,
  difficulty (easy/medium/hard, optional), type (`answerable`, `out_of_scope`,
  `insufficient_evidence`, `conflicting`), category, external id.
- Ground truth is human-provided only. Nothing is generated by an LLM and nothing is filled
  in automatically; incomplete questions are kept and flagged (`missing_expected_answer`,
  `missing_relevance_labels`, `missing_difficulty`, `conflicting_needs_two_sources`).
- Import CSV / JSON / JSONL with a **mandatory dry-run preview** in the UI: invalid rows
  (row number, question, reason), duplicates (normalised text) and warnings are reported;
  only valid rows are imported. Export is round-trippable JSON.
- Documents may be referenced by id or filename; pages are validated against the document.
- Every edit bumps `version` and recomputes a content hash. Datasets/indexes used by an
  experiment cannot be deleted (409 `dataset_in_use` / `index_in_use`).

### Retrieval metrics (`retrieval_metrics.py`, `relevance.py`) — hand-verified in unit tests

- Ground truth is page-level, so it is valid across chunkings: a chunk's grade is the max
  grade of the labelled pages it overlaps. Chunk-level labels take precedence only when those
  chunk ids exist in the evaluated index; they are never translated to another chunking.
- R (number of relevant items) is counted over **all corpus-scope chunks**, not only the
  retrieved ones, so recall is not inflated.
- Hit@k; Precision@k (denominator k); Recall@k; MRR (reciprocal rank of the first relevant);
  MAP@k = AP normalised by min(R, k); NDCG@k with exponential gain (2^g − 1) and log2
  discount against the ideal ordering; *evidence recall*@k = share of labelled pages covered.
- Questions with R = 0 (out of scope, insufficient evidence, unlabelled) are **excluded,
  not scored 0**, and the exclusion count and reason are shown.
- Dense, BM25 and hybrid are evaluated independently, each with and without reranking
  ("Create retrieval matrix" creates those 6 experiments with all else equal).

### Answer metrics — LLM judge (`judge.py`, `answer_metrics.py`)

- The judge is configured separately from the generator (provider, model, temperature,
  max tokens). Using the same model as the generator requires explicit confirmation
  (`allow_same_model`) and is recorded in the snapshot (`judge.same_as_generator`).
- One call per metric (prompt version `judge_v1`). The judge returns **itemised verdicts**
  validated by pydantic schemas; the score is computed deterministically from them, and each
  verdict keeps the judge's explanation:
  - Faithfulness = supported claims / claims (vs. the retrieved context only).
  - Answer relevancy = (1–5 rating − 1) / 4.
  - Context precision = rank-aware average precision over per-source useful/not-useful verdicts
    (exactly one verdict per source, otherwise invalid).
  - Context recall = reference statements attributable to the context / statements.
  - Answer correctness = TP / (TP + 0.5·(FP + FN)) against the human reference answer.
  - Citation accuracy = cited sentences whose citation supports them / (cited items +
    citations to non-existent sources).
  - Conflict handling (conflicting questions only) = acknowledges the conflict.
- **Faithfulness ≠ correctness**: faithfulness is judged only against the retrieved context,
  correctness only against the reference answer; they are separate columns everywhere.
- Status per metric: `scored`, `not_applicable` (e.g. the system refused, no contexts for
  precision), `missing_ground_truth` (no reference answer), `not_evaluated` (no judge),
  `judge_invalid_response` (unparseable / schema violation, message kept),
  `judge_error` (provider failure). Unscored metrics are excluded from means, never zero.
  With no retrieved context, context recall is a deterministic 0.0 (nothing to attribute).

### Refusal behaviour

- A refusal is the model's "insufficient context" answer **or** the system withholding an
  uncited/ungrounded answer (both are what the user sees).
- Outcomes: answered / correct refusal / false refusal / missed refusal. `out_of_scope` and
  `insufficient_evidence` questions expect a refusal; a refused `conflicting` question counts
  as a false refusal (the evidence exists and should be reported with its conflict).
- Rates reported: answer rate, false-refusal rate, correct-refusal rate, missed-refusal rate,
  refusal precision, answers with unsupported claims, conflicts acknowledged. A rate whose
  group is empty is undefined (—), not 0.

### Experiments (`app/services/experiments/service.py`, `/api/experiments`, `/api/runs`)

- An experiment is an immutable snapshot: resolved retrieval/generation/judge settings,
  index identity (chunking, embedding, distance), corpus (document ids + SHA-256), frozen
  document set, k values, prompt versions and the frozen dataset snapshot (version + hash).
  `config_hash` covers configuration + dataset hash: an identical request returns the
  existing experiment (`reused`), any change creates a new one. Only name/notes are editable.
- Runs are background jobs; every question's result (metrics, verdicts, retrieval ranks,
  answer, citations, failure tags, compact trace, tokens, latency) is stored individually.
  Re-running adds a run and never overwrites earlier ones.
- Before a run the corpus is checked (409 `corpus_changed` if a document changed or was
  removed). A run aborts on fatal provider errors (auth, unknown model, unavailable) or after
  5 consecutive question failures; otherwise failures are recorded per question
  (`execution_error`). Runs interrupted by a restart are marked `interrupted` at startup.
- Cost is computed only from `configs/pricing.yaml` (empty → n/a).
- Two modes: retrieval only (no LLM calls) and end-to-end (generation + judge).

### Aggregation and comparison (`aggregate.py`, `compare.py`)

- Per metric: mean, n, and a 95 % bootstrap CI (2000 resamples, fixed seed 20261223 →
  reproducible). Breakdowns by difficulty and question type. Failure tags per question
  (`retrieval_miss`, `relevant_ranked_low`, `partial_evidence`, `relevant_dropped_for_budget`,
  `unfaithful_answer`, `incorrect_answer`, `invalid_citations`, `false_refusal`,
  `missed_refusal`, `conflict_not_acknowledged`, `judge_failed`, `execution_error`).
- Comparison (2–8 runs) is **paired**: means and deltas are computed on the questions scorable
  in every run; Δ has a paired bootstrap CI and win/tie/loss counts; a difference is
  highlighted only when its CI excludes 0.
- Guards against misleading comparisons: different dataset hash → 409 `not_comparable`
  (unless `allow_unpaired`); different corpus → error; different judges → judge metrics are
  not compared; the config diff is grouped into factors and more than one causal factor
  differing is flagged as **confounded**. The Analytics page offers "controlled comparison"
  shortcuts (runs on the same dataset differing in exactly one factor).

### Dashboard and reports (frontend `pages/Evaluation.jsx`, `Experiments.jsx`, `Analytics.jsx`)

- Evaluation: datasets, question table with issues, import preview, export.
- Experiments: form (retrieval / end-to-end, judge, metrics, k values), retrieval matrix,
  history with headline metrics, run status polling, frozen config view, compare selection.
- Analytics: single run (latency/tokens/cost, metrics with CI whiskers + table, refusal
  behaviour, breakdowns, failure analysis filtered by tag, all questions with per-question
  evidence, verdicts and judge explanations); comparison (what differs, paired metric charts
  + tables, question-by-question grid highlighting disagreements).
- Chart palette: 8 categorical slots validated with the dataviz validator for light and dark
  surfaces; values are labelled and every chart has a table view (light-mode contrast WARN
  obligation). Comparisons are capped at 8 runs (no generated 9th hue).
- Matplotlib (Agg) + Seaborn PNG reports (`/api/runs/{id}/report.png`,
  `/api/compare/report.png`) and question-level CSV export for offline statistics.

### Tests

- Backend **282 passed** (212 earlier + 70 new; 6 opt-in `models`/`live` deselected):
  hand-calculated metrics, relevance resolution, judge parsing/scoring/invalid/failing judge,
  aggregation and bootstrap reproducibility, dataset API (empty/invalid files, duplicates,
  missing ground truth, versioning), experiments API (immutability/reuse, end-to-end with
  fake generator + fake judge, refusals, provider failures and abort, corpus change,
  comparison incl. not-comparable/confounded, CSV/PNG reports).
- Frontend **41 passed** (26 earlier + 15 new): helpers, dataset page, experiments page,
  single-run analytics, comparison and not-comparable states, controlled comparisons.
- Deterministic fakes everywhere; live LLM evaluation remains opt-in (`-m live`).

### Browser inspection (real stack, headless Edge via Playwright)

- Playground: fixed the evidence table (chunk column wrapping one word per line, score
  columns hidden by horizontal scroll), wrapping latency labels, and truncated selects
  (tooltip added). A cut word in a source preview is the real 200-character chunk boundary.
- Evaluation UI, on a hand-written 8-question dataset over a 3-page store-policy PDF, with the
  real FastEmbed index and the real cross-encoder; the end-to-end run used a labelled **fake
  echo LLM and fake judge** (shown as "FAKE" in the UI), so its answer metrics are not
  results. Fixed: chart legend order not following run order, metric order differing between
  runs, collapsed table headers, buttons wrapping, the confounded warning appearing twice,
  and import errors lacking the question text.
- Observed retrieval (real models, 6 scorable questions, so far too small for conclusions):
  dense and hybrid hit@1 = 1.0; BM25 0.833 because it misses the paraphrase "Can I get my
  money back…" (no shared terms with "refund"). The paired CI [−0.5, 0] includes 0 —
  correctly reported as "no clear difference". Reranking changed nothing on this data.

### Phase 5 decisions

- Page-level ground truth as the primary label (chunking-independent, so chunking strategies
  can be compared on the same dataset); chunk labels are optional and index-specific.
- One judge call per metric with itemised verdicts rather than one holistic score: scores are
  explainable, and an invalid response fails one metric, not the question.
- Excluded ≠ zero: undefined metrics (no relevant items, refusals, missing reference, judge
  failure) are excluded and counted, so averages are not silently dragged down or inflated.
- Experiments are immutable and hashed; re-runs add runs. Comparisons are paired and refuse
  or flag unequal conditions rather than showing a number.

## Phase 6: completed work (Overview, Settings, UI polish)

### Settings: editable pipeline defaults over the YAML files
- `ConfigStore` (`app/services/settings_store.py`) keeps the base `AppConfig` loaded from
  `configs/*.yaml` and stores **per-section overrides** in SQLite (`setting_overrides`). The
  effective config is base + overrides. `app.dependency_overrides[get_app_config]` points at
  `store.effective`, so every existing route uses it with no other change (no second config
  system).
- Editable sections: `models` (llm, judge, reranker, embedding defaults), `retrieval`,
  `generation`, `conversation`, `evaluation` (new `evaluation:` block in `presets.yaml`:
  k_values, judge temperature and max tokens) and `chunking` (default strategy plus each
  strategy's parameters, except its embedding model).
- Every update is validated through the existing resolvers (`resolve_retrieval_config`,
  `resolve_generation_config`, chunking `resolve_params`, `validate_k_values`) and a catalog
  check for default models. Values equal to the file default are pruned, so an override
  holds only real differences. The UI resets a section to its file defaults.
- An override that becomes invalid (for example after a YAML edit) makes startup **fail
  loudly**; it is never silently dropped.
- Environment-only (read-only in the UI, with the variable name shown): device, batch
  sizes, enabled providers, timeouts and retries, and keys.
- Existing experiments are unaffected: their configuration is frozen when they are created.
  Only new requests and new experiments use the new defaults. Covered by a test.

### Provider status: three distinct statuses
1. **Key configured**: the env var is set. Only a boolean is returned, never the value.
2. **Reachable**: `POST /api/providers/{groq|gemini}/check` lists the provider's models.
   This is free and uses no tokens. Results are classified as reachable / not_configured /
   auth_error / rate_limited / timeout / unreachable / error and stored with `models_listed`.
3. **Verified**: a real request of that model completed. `ActivityRecorder` wraps **only
   the real provider instances** built by the setup factories, so fakes and test doubles can
   never mark a model verified. Successes are written at most every 10 s per key; failures
   are written immediately. Messages are redacted (key values removed, at most 300 chars).
   Recording failures never break the observed call.
- Table `provider_activity` (kind/provider/model, success and failure counts, last success,
  latency, last error code and message).

### Overview (`GET /api/overview`): real data only
- Totals: documents and their states, indexes, indexed and stored chunks, embedding model
  availability, datasets and questions, experiments by mode, runs by status, finished runs
  and finished runs with real providers.
- Recent runs, latest finished results, and a recent-problems list (failed or warning
  documents, failed or partial runs, failed indexing, provider errors not yet followed by a
  success).
- **Retrieval overview grouping**: runs are grouped by dataset hash plus the full
  configuration **minus** `retrieval.method` and `retrieval.rerank.enabled`. The group with
  the most variants is shown (ties go to the most recent), with one latest run per variant.
  Variant colours are fixed by variant, not by rank. Other groups are counted, not mixed in.
- **Provenance**: at run start, each component (embedding, reranker, generator, judge) is
  classified as real or fake by its implementation module, and the result is stored in
  `run.environment.provenance`. Runs created before Phase 6 are inferred from provider
  names (`inferred: true`, shown with "*"). Demo runs carry a "demo / fake providers"
  badge everywhere (Overview, Experiments, Analytics, run header), so fake judge scores are
  never presented as model results.

### Endpoints
- New: `GET /api/overview`, `GET /api/providers`, `POST /api/providers/{provider}/check`,
  `GET /api/settings`, `PUT /api/settings/{section}`, `DELETE /api/settings/{section}`.
- Modified:
  - `GET /api/evaluation/options`: adds `default_k_values` and `default_judge_settings`.
  - `GET /api/chunks/strategies`: adds `default_strategy`.
  - Run summaries: add `provenance`.
  - `ExperimentCreate` and `RetrievalMatrixCreate`: `k_values` and the judge
    temperature/max_tokens are optional and default from the evaluation settings.
    Backward-compatible.
- `GET /api/settings` reports, for secrets, only `configured` and `used_by`. Pricing status
  is local / configured / n/a / not_in_catalog; prices are never invented.
- Migration `43ffd4fc9de2` creates `setting_overrides` and `provider_activity`.

### Frontend
- Overview page: stat tiles that link to their pages, a retrieval-strategy grouped bar chart
  with a table view and source badges, application health, latest results, recent
  activity, and failures and warnings. It has loading, empty and error states.
- Settings page: keys and provider status, with a legend for the three statuses and a check
  button. It also has these cards:
  - LLM, evaluation judge (shows a badge and asks for confirmation when the judge equals the
    generator), embedding, retrieval, chunking;
  - requests and rate limits plus prompt versions;
  - pricing;
  - application health plus dependency versions.
  Each card shows per-field "changed from file default" hints, validation that disables
  Save, a reset confirmation dialog and toasts.
- Polish:
  - A toast system (live regions) used for saves and destructive actions.
  - The shared `StatTile`.
  - A 404 page with a link back; the unused `PendingPage` was removed.
  - A responsive layout: the sidebar becomes a drawer below `md`, with a Menu button, a
    backdrop and Escape to close, and it is hidden from the tab order when closed. Grids use
    `grid-cols-1` so wide tables scroll inside their card on phones instead of clipping it.
  - The experiment form and index panel take their defaults from the settings.

### Tests
- Backend **300 passed** (282 earlier + 18 new; 6 opt-in deselected): settings API (payload
  without secrets, persistence across restart, pruning and reset, 14 invalid updates,
  defaults frozen into experiments), providers (statuses without keys, classified and
  redacted checks, real calls verified while fakes are not, recorder throttling and
  isolation, provenance), and overview (empty state, matrix plus demo runs, problems).
- Frontend **56 passed** (41 earlier + 15 new, net of replaced tests): Overview and Settings
  pages, settings helpers, the navigation drawer, and regression tests for duplicate
  provider labels and the chart colour variables.
- `ruff check` and `ruff format --check` clean; ESLint 0 errors (5 known react-refresh
  warnings); `vite build` OK.

### Browser inspection (real stack, headless Edge via Playwright)
- Setup: the real backend runs on scratch data with local FastEmbed and the cross-encoder.
  Groq is given a placeholder key whose model listing is rejected locally, with no network
  call. LLMs are clearly named fakes.
- Checked:
  - No console errors on any route, including 404.
  - The connection check shows "key rejected".
  - Saving top_k = 6 reaches `/api/rag/options`, and reset restores 5.
  - An invalid k disables Save.
  - The placeholder key appears in none of `/api/settings`, `/api/providers`,
    `/api/health` or `/api/overview`.
  - Keyboard focus is visible.
  - The 404 page has a link back.
  - No horizontal overflow of `<main>` on a 390 px viewport, on every route.
  - The mobile drawer opens and closes.
  - New runs store non-inferred provenance: real for the retrieval run, demo for the fake
    end-to-end run, with the generator and judge flagged.
- Defects found and fixed:
  - **Light-theme chart series 4–8 rendered black**: Tailwind 4 prunes `@theme` variables
    that no utility class uses. Fixed by moving the variables to a plain `:root` block.
    This also affected Phase 5 analytics with more than 3 runs.
  - Legend text was drawn in series colours; it now uses the text colour.
  - The provider appeared twice in model labels.
  - Overview cards were clipped on phones.
  - There was no navigation on phones.

### Phase 6 decisions
- Overrides are stored in SQLite rather than written back to the YAML files. The YAML stays
  the reviewed baseline, and reset is exact.
- "Reachable" uses a free model listing rather than a tiny generation: it costs no tokens,
  but it proves only that the key works, not that a given model answers.
- Provenance is decided by implementation module, not by provider name, so a fake
  registered under a real name (as tests do) is still reported as fake.
- **Secrets incident (handled in this phase)**: `.env.example` had contained real-looking
  Gemini and Groq keys, which were included in the first local commit and printed in a
  tool output. There was no remote. The keys were moved to the gitignored `.env`,
  `.env.example` was blanked, and the commit was amended, followed by reflog expiry and gc.
  Neither `git log --all -p` nor the object store contains them now. **Rotate both keys** as
  a precaution. The backend now loads them from `.env` at startup (tests ignore `.env`).

## Phase 7: integration, hardening, provider verification (in progress)

### Integration audit (findings and fixes)
| # | Finding | Fix |
|---|---|---|
| A | A blank or whitespace key in `.env` (as during key rotation) was shown as "configured"; the provider was registered and then failed on first use | Blank means unset; whitespace and quotes are stripped |
| B | Logs redacted only fields with sensitive names; key *values* inside exception text, API errors, job, run, judge or indexing errors were not redacted | Central `app/core/secrets.py` (registered values plus Groq/Google key patterns), applied at the provider boundary, in the logging pipeline (after exception formatting), in the error envelope and wherever errors are stored |
| C | Client `x-request-id` was echoed and logged unchecked | Only `[A-Za-z0-9._-]{1,64}` is reused; anything else gets a fresh id |
| D | No security headers | `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer` |
| E | A `Retry-After` above 30 s was cut short and retried too early; daily-quota 429s were retried 5 times; waits given only in the message text ("try again in 7.66s", "retry in 41s") were ignored | Waits are parsed from headers and messages and honoured up to 120 s. Longer waits and daily quotas (TPD/RPD/PerDay) fail fast with `rate_limited` / `provider_quota_exhausted` and `retry_after_s` |
| F | Gemini thinking tokens were not counted (harmless with `thinking_budget: 0`) | Added to output tokens, which is how they are billed |
| G | Live tests read keys only from process environment variables, so they always skipped with keys in `.env` | Shared `tests/live/conftest.py` (environment first, then `.env`) |
| H | "Verified" needed a full RAG or evaluation run | Minimal `/verify` endpoint and a "Verify" button with confirmation |
| I | `document_ids` in retrieval overrides was unbounded | At most 1000 |
| J | Single 986 kB frontend bundle | Route-level code splitting: initial JS 367 kB; Recharts (417 kB) loads only on chart pages |

Reviewed and found sound:
- request validation: hostile top_k, thresholds, weights, methods, temperature, max_tokens,
  context budget, history turns, oversized questions and invalid JSON are all rejected with
  specific codes;
- upload validation (content sniffing, zip-bomb limits, filename sanitising);
- CORS (unknown origins refused);
- SQLite (foreign keys, WAL, busy timeout);
- recovery of interrupted jobs, indexing and runs at startup;
- per-provider client-side rate limiters;
- no model substitution anywhere in the registries;
- frontend timeouts long enough for LLM calls.

### Provider integration (tested with the real SDK error classes; not live)
- Groq:
  - 401/403 → `provider_auth_error`, 404 → `model_not_found`, 400/422 → `provider_bad_request`,
    413 → `provider_request_too_large`; none of these is retried;
  - 408/409/429/5xx, timeouts and connection errors are retried;
  - token usage comes from the response, `None` when absent (never estimated);
  - an empty completion is an error.
- Gemini: the same mapping, plus the system instruction, role mapping, `thinking_budget`, JSON
  mode, finish reason (`MAX_TOKENS` is flagged as truncated) and empty or blocked candidates.
- Gemini embeddings: batching, a shared limiter, response validation (count, dimension,
  finite values) and L2 normalisation.

### Live verification
**Not performed yet.** The previously exposed keys must be rotated first, and the old ones
must not be used. When the new keys are in `.env`, the procedure is:
1. Confirm the new keys differ from the exposed ones (fingerprint comparison; values are
   never printed).
2. Run `uv run pytest -m live`: the connection check and minimal verification of every
   catalog model, Gemini embeddings, and grounded answers with injection resistance on
   both providers.
3. Start the app, then use "Check connection" and "Verify" in Settings so the real database
   records reachable and verified per model.
4. Record the results, including any model that is not offered or fails, here. A failing
   model is reported, not swapped.

### Tests
- Backend **332 passed** at the part 1 commit (300 earlier + 32 new; 12 opt-in deselected; 333 after the Playground fix):
  - redaction in logs, job errors and the error envelope; blank and quoted keys (including
    the regression through `/api/providers` and `/api/settings`);
  - rate-limit hint parsing; waits honoured or failing fast; Groq daily quota; Gemini
    per-minute wait and unknown model; Gemini thinking tokens;
  - request ids and security headers;
  - the verify endpoint: success marks verified, failure is recorded and never substituted,
    fakes are never verified, unknown models and local providers are rejected, and
    embeddings bypass the cache.
- 6 new live tests, deselected by default.
- Frontend **58 passed** at the part 1 commit (61 after the Playground fix; 56 + 2: Verify only after confirmation; fake answers and failures
  never reported as verified).
- Lint and format clean (5 known react-refresh warnings); build OK.
- Browser, real stack with a local-only Groq client returning 401:
  - no console messages on any route; every lazy route renders;
  - security headers pass through the Vite proxy; an unsafe request id is replaced;
  - Verify asks for confirmation, then reports `provider_auth_error` and marks the model
    "last call failed", not "verified";
  - the placeholder key never appears in API responses.

### Fix: indexed documents missing from the RAG Playground
**Symptom.** A document was uploaded, extracted and chunked, but the Playground listed no
indexed documents.

**Root cause.** Mostly frontend and UX; backend, SQLite and Chroma were all verified correct.
- Indexing is a separate step (`POST /api/documents/{id}/index`), reached only at the bottom
  of the document page.
- Chunk Explorer previews are not stored, and nothing told the user that a processed
  document was not searchable. The affected document had no index entry and no indexing job.
- Real bug: the Playground fixed its selected index at first render. If the page was opened
  while indexing was still running, the index appeared in the list when it finished but was
  never selected.
- The document filter did not refresh when an index gained documents.

**Fix.**
- `GET /api/documents` now returns an `indexing` summary per document (`indexed`,
  `in_progress`, `failed` entries).
- Documents has a "Search index" column (searchable / indexing… / index failed / not indexed),
  with a link to the document's indexing section (`#indexing`).
- When nothing is indexed, the Playground lists the documents that still need indexing, with
  links.
- The Playground selection is derived from live index data. It offers only indexes with at
  least one indexed document, and moves to a usable index when one appears or the selected
  one disappears.
- Index and document lists refresh when indexing finishes and on window focus. The document
  filter refreshes when an index's document count changes.

**Verified.**
- Real stack with a snapshot of the real data, real FastEmbed embeddings and a 3-page PDF:
  - the Playground selects the index when indexing finishes, with no reload;
  - Chroma vector IDs match the SQLite chunk IDs;
  - a single-document filter returns only that document's chunks, and the answer chunk cites
    page 2;
  - selecting two documents removes the filter;
  - an unavailable embedding provider is rejected and leaves no selectable index;
  - no console errors and no failed requests on any page.
- Not verified: LLM generation and citations against the live models, which waits for the
  key rotation.

### Model catalog update (2026-12-23)
**What changed upstream.**
- Gemini returned HTTP 404 for `gemini-2.5-flash` ("no longer available to new users"), and
  named `gemini-3.5-flash-lite` as the replacement.
- With the rotated key, Groq's model list no longer contains `llama-3.3-70b-versatile` or
  `llama-3.1-8b-instant`; both return `model_not_found`.

**Groq models offered to the rotated key**, each probed with a real request:

| Model | Result |
|---|---|
| `openai/gpt-oss-120b` | works (reasoning model) |
| `openai/gpt-oss-20b` | works (reasoning model) |
| `qwen/qwen3.8-27b` | works |
| `allam-2-7b` | works; short context, not added |
| `whisper-large-v3`, `whisper-large-v3-turbo` | speech-to-text, not chat |
| Orpheus models | text-to-speech, not chat |
| Llama Prompt Guard models | safety classifiers, not chat |
| `openai/gpt-oss-safeguard-20b` | safety classifier, not chat |

**Changes.**
- Catalog: the Groq LLMs are now gpt-oss-120b (the default), gpt-oss-20b and qwen3.8-27b;
  the Gemini LLM and judge are now `gemini-3.5-flash-lite`.
- `GroqLLM` passes `reasoning_effort` and `reasoning_format` from a model's `params`:
  - `low` for gpt-oss, because reasoning tokens count against `max_tokens`;
  - `hidden` for qwen, so `<think>` text never enters the answer.
- Citations: gpt-oss sometimes writes `【1】`. It is now accepted and normalised to `[1]`.
- Verify: the limit went from 16 to 256 tokens. A reasoning model spent all 16 on hidden
  reasoning and returned an empty completion.

**Observed behaviour.**
- gpt-oss-20b often omits the `[n]` citations the prompt asks for. Those answers are correctly
  withheld as ungrounded and never shown as grounded.
- gpt-oss-120b and qwen3.8-27b cite correctly.
- Gemini 3.5 Flash-Lite is **not live-verified**: the Gemini key in `.env` is still the old
  exposed key, so no Gemini requests were made.

## Repository audit (2026-12-23)

Bugs fixed, each with a regression test:
- Sentence splitting re-scanned all earlier text at every sentence end (45 s for 4,000
  sentences). It is now linear, with identical output.
- Timestamps read from SQLite had no timezone, so browsers showed UTC as local time.
  `UTCDateTime` (`db/base.py`) attaches it for every column; the schema is unchanged.
- A dataset's `content_hash` changed after a reload when a question had page grades.
- `name: null` in a dataset or experiment update returned a 500; it is now a 422.
- Any Chroma failure was read as "collection missing"; now only that case is.
- Two identical indexing requests at the same moment: the second gets a 409, not a 500.
- Settings that cannot work (`RAGBENCH_MAX_RETRIES=0`, batch size 0) are refused at startup.
- Failed document deletes, chat deletes and conversation loads now show their error.

Uploads and dataset imports no longer block the event loop while they are processed.

Security: unknown `Host` headers are refused (`RAGBENCH_ALLOWED_HOSTS`, against DNS rebinding);
CSV exports neutralise cells that a spreadsheet would run as a formula; indexing errors in job
results are redacted; the rewrite prompt neutralises delimiters like the answer prompt.

Simplification: one error mapping for all API providers (`services/providers/errors.py`), one
copy of each duplicated helper, unused code removed, `tenacity` dropped (the app has its own
retry) and `pandas` declared (it was imported but only installed through seaborn).

Known advisories without a fixed release at that date (`pip-audit`): chromadb 1.5.9 (server
and authentication; this app uses the embedded client), orjson 3.13.0 and pillow 13.0.0.

## Pending work

- Run `uv run pytest -m live` once GROQ_API_KEY / GEMINI_API_KEY are in `.env`, then a live
  end-to-end experiment with a real generator and a real (different) judge.
- Build a larger, realistic evaluation dataset (dozens of questions over a real corpus) —
  required before drawing conclusions about configurations.
- Phase 7: live verification with the **rotated** keys (connection check, Verify per
  model, `pytest -m live`), then a small live end-to-end experiment with a real generator
  and a different real judge.
- Phase 8: Docker, compose, volumes, health checks, deployment docs.

## Known issues / notes

- `configs/models.yaml` model IDs (Groq Llama 3.x, Gemini 2.5 Flash, gemini-embedding-001)
  are defaults that must be verified against provider availability once keys are added;
  live checks come with the provider implementations (Phases 3–4).
- `configs/pricing.yaml` is intentionally empty — costs display "n/a" until the user enters
  current prices. Prices are never guessed.
- Docker is not installed on the development machine; Docker configuration (Phase 8) will
  need verification on a machine with Docker Desktop.
- VS Code may show "package not installed" hints until the interpreter is set to
  `backend/.venv/Scripts/python.exe`.
- No OCR: scanned pages are flagged and excluded (by decision). Header/footer detection is
  heuristic (top/bottom 3 lines, ≥ 60% of pages, ≥ 3 pages); unusual layouts may keep or
  drop a line incorrectly — removed lines are always visible on the Document page.
- Sentence segmentation for semantic chunking is rule-based (English-centric abbreviation
  list); adequate for boundary detection, not linguistic sentence analysis.
- Token counts use `cl100k_base` as a reference; model-specific tokenizers differ. tiktoken
  downloads its encoding on first use — offline first runs report tokens as `n/a`.
- DOCX has no page numbers (renderer-dependent), so DOCX citations will be document-level.
- Route-level code splitting (Phase 7): initial JS 367 kB; Recharts loads with the chart pages.
- Groq/Gemini generation and Gemini embeddings are tested against the real SDK error classes
  with fake clients, but not yet against the live APIs (no keys configured). Model IDs in
  `configs/models.yaml` must be verified when keys are added.
- Hugging Face warns that symlinks are unsupported on this Windows setup (no Developer
  Mode); model caching still works, using somewhat more disk.
- Embedding timings on tiny documents are dominated by per-call overhead; compare models
  on realistically sized corpora.
- Local models run in the API process (thread pool). Large indexing jobs compete with
  request handling for CPU; acceptable for a single-user benchmark tool.
- The Playground and the Phase 5 pages were inspected in a real browser (headless Edge);
  the Chunk Explorer and indexing UI are verified by component tests and API smoke tests only.
- Injection detection is heuristic (regex) and only flags; the protection is the prompt
  structure plus citation validation. A model can still be manipulated into a wrong but
  cited answer — live testing and Phase 5 evaluation should include adversarial documents.
- First reranker use downloads/loads the cross-encoder (~46 s measured, reported as
  `reranker_load`); later calls ~0.1 s for 3 candidates on CPU.
- Chat requests are synchronous (no streaming); a slow LLM call holds the request open.
- **Evaluation (Phase 5)**: the LLM judge and Groq/Gemini generation are tested with fakes,
  **not live-verified**; no live judge scores exist yet. Judge scores carry single-judge
  variance (one sample, temperature 0) and self-evaluation bias when the same model is
  allowed as generator and judge (opt-in, recorded). Judge prompts are English-only.
- Bootstrap CIs on small datasets are wide and unreliable below ~20 questions; the UI shows n
  next to every mean for that reason.
- Chunk-level relevance labels are tied to one index; they do not carry over to another
  chunking (page labels do).
- Comparing judge metrics across runs requires the same judge; runs with different judges
  only compare retrieval and refusal metrics.
- Evaluation runs execute questions sequentially in the API process; long end-to-end runs are
  bound by provider rate limits (handled by the providers' retry/backoff).
- The first Matplotlib use builds its font cache (several seconds; once per machine).
- A console 404 seen during inspection was the browser's automatic `/favicon.ico` request
  (none existed); an inline SVG icon was added to `index.html`.
- **Phase 6**: "Verified" and "Reachable" are recorded by the running server only; no live
  provider request has been made yet, so every API model shows "not verified". Provenance of
  runs created before Phase 6 is inferred from provider names (marked "*"). Provider
  activity is flushed every 10 s and at shutdown; a crash can lose up to 10 s of success
  counts (failures are written immediately).
- **Phase 7**: daily-quota detection reads the provider's message text (TPD, RPD, PerDay,
  daily). A wording change by a provider would fall back to normal retries, which is safe
  but slower. A wait the provider asks for is honoured up to 120 s, so a single interactive
  request can take a few minutes in the worst case. The frontend times out first (180 s),
  while the backend finishes and records the outcome.
