# RAGBench: verified audit, stack, structure and architecture

Checked against commit `a9dcee5` on 2026-12-23. The code is the source of truth. Where the
documentation disagrees with the code, this file follows the code.

**How each claim was checked**

| Check | Result |
|---|---|
| Backend tests, offline | 335 passed, 13 opt-in tests (real APIs or models) not run |
| Frontend tests | 61 passed |
| Real app on a scratch copy of the data, real BGE embeddings, no LLM | upload, preview, index, reuse and search all worked |
| Real database at audit time, opened read-only | 2 documents, 1 of them indexed, **0 datasets, 0 experiments, 0 evaluation runs** (a real benchmark was added afterwards, see section 2) |
| Live Groq or Gemini calls | **not made in this audit** |

Files read in full: the backend core, ingestion, chunking, embeddings, vector store, indexing,
retrieval, RAG, generation, metrics, judge and experiments; and the frontend entry point, API
client, hooks, Playground, Documents and index panels. Read in outline only so far: the
Overview, Analytics, Experiments, Evaluation, Settings and Chunk Explorer pages, the settings
store, the overview route and the test files. Those get a full read in their own modules.

---

## 1. Corrections: things you must not say in an interview

| Earlier belief | What the repository shows |
|---|---|
| "20 labelled questions; Fixed / Semantic / Large scored 100% / 100% / 83.3% Hit@5, with 54.5 / 58.9 / 59.9 recall and 81.5 / 85 / 87.75 faithfulness" | **No evidence.** The numbers are in no file and no commit, and the database had no dataset or run at audit time. See section 2. |
| "We use RAGAS" | Not installed and not imported. The judge metrics are custom code in `judge.py`. One scoring formula is commented "as in RAGAS". |
| "We use LangChain" | Only one class: `RecursiveCharacterTextSplitter`, from `langchain-text-splitters`. No chains, loaders, retrievers or `SemanticChunker`. |
| "Gemini creates the embeddings" | Implemented as an option. The default is local **BAAI/bge-small-en-v1.5** through FastEmbed, and that is what your real index uses. |
| "It runs in Docker" | There is no Dockerfile or Compose file. Docker is planned as Phase 8. |
| "The LLM is Llama 3.3 70B" | It was. Groq now returns `model_not_found` for it. The default is `openai/gpt-oss-120b`. |
| "BM25, hybrid and reranking are future work" | All three are **implemented**, and hybrid with reranking is the default. |
| "There is an original pipeline plus RAGBench" | This repository contains one implementation only. An older pipeline, if it exists, is somewhere else. |

`README.md` still says "Phase 1 of 8 complete". That is outdated: phases 1 to 6 are done and
phase 7 is in progress.

## 2. The benchmark table

An interviewer can catch a problem in that table without seeing the code. With 20 questions,
every Hit@5 score must be a multiple of 5% (1/20). **83.3% is impossible with n = 20.** It is
5/6, 10/12 or 15/18, so it must have been calculated over a subset.

What to do:

**Do not use the old table.** It is replaced by a real retrieval benchmark, 45 scored questions on
your 25-page PDF: see [the results](../benchmark/RESULTS.md). In short: reranking clearly helped,
and no chunking strategy clearly won. Faithfulness has **not** been measured.

Chunk shapes, also measured in this audit on your 25-page PDF with default
settings:

| Strategy | Chunks | Median size | Largest | Chunks spanning 2+ pages | Most BGE tokens | Chunks over 512 tokens |
|---|---|---|---|---|---|---|
| Fixed (800/120) | 93 | 671 chars | 799 | 24 | 230 | 0 |
| Large (2500/300) | 28 | 2,098 chars | 2,470 | 18 | 486 | 0 |
| Semantic (90th percentile) | 39 | 1,170 chars | 2,969 | 20 | 515 | 2 |

These describe chunk shape, not quality. The 512 column matters because BGE silently ignores
text after 512 tokens. I confirmed it: adding text past the limit changed the vector by exactly 0.

---

## 3. Technology stack (versions from `uv.lock` and `package.json`)

### Backend

| Technology | What we use it for | Where | Main alternative |
|---|---|---|---|
| Python 3.12 | Language | everywhere | none considered |
| FastAPI 0.168 | HTTP API, dependency injection, automatic `/docs` | `app/main.py`, `api/routes/` | Flask, Django |
| Uvicorn 0.58 | The server process that runs FastAPI | start command | Hypercorn |
| Pydantic 2.14 | Validates requests, configs and **judge output** | `schemas/`, `judge.py` | dataclasses, marshmallow |
| pydantic-settings | Reads `.env`; keys are `SecretStr` so they never print | `core/config.py` | python-dotenv alone |
| SQLAlchemy 2.1 + SQLite | Documents, pages, chunks, chats, experiments (18 tables) | `db/` | PostgreSQL |
| Alembic | Database migrations, applied at startup | `backend/alembic/` | manual SQL |
| ChromaDB 1.5.9 | Stores vectors and finds the nearest ones (HNSW index) | `vectorstore/chroma.py` | FAISS, Pinecone, pgvector |
| PyMuPDF | PDF text, page by page | `loaders/pdf.py` | pypdf, pdfplumber |
| python-docx, charset-normalizer | DOCX text; text-file encodings | `loaders/` | docx2txt, chardet |
| langchain-text-splitters | `RecursiveCharacterTextSplitter` only | `chunking/recursive.py`, `semantic.py` | own splitter |
| FastEmbed (ONNX) | Default embeddings: BGE small, 384 numbers per text | `embeddings/local.py` | Sentence Transformers |
| Sentence Transformers + PyTorch CPU | Optional MiniLM embeddings; the cross-encoder reranker | `embeddings/local.py`, `retrieval/rerank.py` | Cohere Rerank |
| groq SDK | Default LLM | `generation/providers.py` | OpenAI, Ollama |
| google-genai SDK | Optional LLM, embeddings; default judge | `generation/providers.py`, `embeddings/gemini.py` | same |
| NumPy | Cosine distances, percentiles, bootstrap | `semantic.py`, `aggregate.py` | none needed |
| tiktoken | Token counts for display only (`cl100k_base`) | `chunking/tokens.py` | model tokenizer |
| Matplotlib, Seaborn | PNG report export | `experiments/reports.py` | Plotly |
| structlog | Logs with a request id and secret redaction | `core/logging.py` | stdlib logging |
| pytest, ruff | Tests; lint and format | `backend/tests/` | unittest, flake8 |

`tenacity` is declared, but the retry logic is our own `call_with_retry` in `core/retry.py`.
BM25 and rank fusion are also our own code, not a library.

### Frontend

| Technology | What we use it for |
|---|---|
| React 19, JavaScript | UI components |
| Vite 8 | Dev server and build; forwards `/api` to port 8000 |
| Tailwind CSS 4 | Styling |
| React Router 7 | 9 pages plus a 404, loaded lazily |
| TanStack Query 5 | Server data: caching, polling, refreshing. **There is no Redux.** |
| Axios | One shared HTTP client in `api/client.js` |
| Recharts 3 | Bar charts |
| Vitest, Testing Library | Tests |

### Models (`configs/models.yaml`)

| Role | Default | Other options |
|---|---|---|
| Embedding | `BAAI/bge-small-en-v1.5` (384-d, local) | all-MiniLM-L6-v2 (384-d), gemini-embedding-001 (768-d) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` (local) | none |
| LLM | `openai/gpt-oss-120b` on Groq | gpt-oss-20b, qwen3.8-27b, gemini-3.5-flash-lite |
| Judge | `gemini-3.5-flash-lite` | any LLM in the catalog |

Live evidence in your database: four stored gpt-oss-120b answers (two grounded, two refusals). **No Gemini generation has
ever succeeded here**, so the default judge is unproven.

---

## 4. Folder structure

```
RAG/
├── .env                     your keys (ignored by git)
├── .env.example             template (tracked by git, must stay blank)
├── configs/                 behaviour without code changes
│   ├── models.yaml          which models may be used, and the defaults
│   ├── presets.yaml         chunk sizes, top_k, RRF, temperature, rate limits
│   └── pricing.yaml         empty, so cost shows "n/a"
├── DEVELOPMENT.md           detailed log: decisions, bugs, known issues
├── data/                    created at runtime, ignored by git
│   ├── uploads/             original files, saved as <document_id>.pdf
│   ├── chroma/              vectors
│   ├── models/              downloaded local models
│   └── ragbench.db          SQLite
├── sample_data/             empty
├── backend/
│   ├── pyproject.toml, uv.lock, requirements*.txt
│   ├── alembic/versions/    6 database migrations
│   ├── app/
│   │   ├── main.py          builds the app: startup, middleware, routers
│   │   ├── api/
│   │   │   ├── deps.py      hands shared objects to the routes
│   │   │   └── routes/      documents, chunks, indexes, rag, evaluation, jobs,
│   │   │                    config, health, overview, providers, settings
│   │   ├── core/
│   │   │   ├── config.py    environment settings and YAML loading
│   │   │   ├── errors.py    error classes and one JSON error format
│   │   │   ├── hashing.py   config_hash(): same config gives the same id
│   │   │   ├── retry.py     exponential backoff, respects Retry-After
│   │   │   ├── rate_limit.py  requests-per-minute limiter
│   │   │   ├── model_registry.py  only catalog models, never substituted
│   │   │   ├── secrets.py   removes keys from any outgoing text
│   │   │   └── logging.py
│   │   ├── db/              session, migration runner, models/ (tables)
│   │   ├── schemas/         request and response shapes
│   │   └── services/        the actual logic
│   │       ├── ingestion/   validation.py, loaders/, cleaning.py, service.py
│   │       ├── chunking/    source.py, recursive.py, semantic.py, sentences.py,
│   │       │                params.py, tokens.py, service.py
│   │       ├── embeddings/  base.py, local.py, gemini.py, cache.py, registry.py
│   │       ├── vectorstore/ chroma.py
│   │       ├── indexing/    service.py: chunk, embed, store, verify
│   │       ├── retrieval/   bm25.py, fusion.py, rerank.py, service.py
│   │       ├── rag/         prompts.py, context.py, citations.py, pipeline.py, chat.py
│   │       ├── generation/  base.py, providers.py (Groq, Gemini)
│   │       ├── evaluation/  datasets, relevance, retrieval_metrics, judge,
│   │       │                answer_metrics, aggregate
│   │       ├── experiments/ service.py (runs), compare.py, reports.py
│   │       ├── jobs/        runner.py: background threads
│   │       ├── providers/   connection checks, verification, real-or-fake tracking
│   │       └── settings_store.py  UI edits saved on top of the YAML
│   └── tests/               unit/, integration/, live/ (opt-in), fakes/
└── frontend/
    ├── vite.config.js       /api proxy
    └── src/
        ├── main.jsx, App.jsx     providers and routes
        ├── api/client.js         every backend call, one error shape
        ├── hooks/                TanStack Query hooks per feature
        ├── pages/                Overview, Documents, DocumentDetail, Playground,
        │                         ChunkExplorer, Evaluation, Experiments, Analytics, Settings
        ├── components/           grouped by feature
        └── lib/                  small pure helpers
```

**A pattern worth remembering:** `routes/` are thin (validate, call, return), `services/` hold
the logic, and `core/` holds shared tools. The logic can therefore be tested without HTTP.

---

## 5. Architecture diagrams

### 5.1 Whole system

```mermaid
flowchart LR
  U[User browser] --> FE[React app, port 5173]
  FE -->|"/api through the Vite proxy"| API[FastAPI, port 8000]
  API --> SVC[Services]
  SVC --> SQL[(SQLite: text, chunks, chats, results)]
  SVC --> CH[(ChromaDB: vectors)]
  SVC --> FS[(uploads folder)]
  SVC --> LOCAL[Local models: BGE and cross-encoder]
  SVC -->|internet| GROQ[Groq LLM]
  SVC -->|internet| GEM[Gemini: LLM, judge, embeddings]
```

Only generation, judging and optional Gemini embeddings leave the machine. SQLite is the source
of truth. Chroma can be rebuilt from it.

### 5.2 Frontend and backend

```mermaid
flowchart LR
  P[Page] --> H[Hook with TanStack Query] --> C[api/client.js with Axios]
  C -->|JSON| MW[Middleware: CORS, request id, security headers]
  MW --> R[Route] --> D[Injected session, registries, store]
  R --> S[Service]
  S -->|AppError| EH[Exception handler] -->|"{error: code, message}"| C
```

### 5.3 Ingestion

```mermaid
flowchart TD
  A[POST /api/documents/upload] --> V{validate_upload}
  V -->|bad type, empty, corrupt, encrypted, too large| X[rejected with a code]
  V --> H{Same SHA-256 already stored?}
  H -->|yes| DUP[duplicate]
  H -->|no| F[Save as document_id.pdf and add a Document row]
  F --> J[Background job: process_document]
  J --> E[PyMuPDF text, page by page]
  E --> CL[clean_pages: unicode, repeated headers and footers, whitespace]
  CL --> PG[(document_pages: raw and clean text)]
  PG --> ST[processed, processed_with_warnings or failed]
```

**The flow stops here.** Uploading does not chunk, embed or index anything.

### 5.4 Chunking

```mermaid
flowchart TD
  P[Clean pages] --> B[build_source_text: one string plus the position of every page]
  B --> Q{Strategy}
  Q -->|fixed 800/120 or large 2500/300| R[RecursiveCharacterTextSplitter, then locate_chunks]
  Q -->|semantic| S1[split_sentences] --> S2[Embed each sentence with its neighbours]
  S2 --> S3[Cosine distance between neighbours] --> S4[Cut where distance exceeds the 90th percentile]
  S4 --> S5[Merge under 200 chars, split over 3000]
  R --> M[make_drafts: text, offsets, page numbers]
  S5 --> M
```

### 5.5 Embedding and storage

```mermaid
flowchart TD
  I["POST /api/documents/{id}/index"] --> PL[plan_index: compute index_id by hashing the config]
  PL --> RE{Already indexed and vectors really present?}
  RE -->|yes| OK[200 reused, nothing recomputed]
  RE -->|no| JB[202 and a background job: run_index_job]
  JB --> CK[Load or create chunks] --> EM[Embed in batches of 64, through the cache]
  EM --> VA[validate_vectors] --> UP["Chroma upsert into rb_index_id"]
  UP --> CO{Vector count equals chunk count?}
  CO -->|yes| DN[indexed]
  CO -->|no or any error| RB[Delete this document's vectors, mark failed]
```

`index_id = hash(chunking config, embedding config, distance)`. One Chroma collection per
combination, so experiments can never mix vectors.

### 5.6 Query and retrieval (default settings)

```mermaid
flowchart TD
  Q[Question] --> RW{Is there chat history?}
  RW -->|yes| RQ[LLM rewrites it as a standalone query]
  RW -->|no| E
  RQ --> E[Same query goes to both searches]
  E --> D[Dense: embed the query, Chroma top 20]
  E --> B[BM25 keyword search, top 20]
  D --> F["RRF fusion: sum of 1/(60 + rank)"]
  B --> F
  F --> X[Cross-encoder scores the best 20] --> T[Top 5 chunks]
```

### 5.7 Generation

```mermaid
flowchart TD
  T[Top 5 chunks] --> Z{Any chunks?}
  Z -->|no| N[Refuse. The LLM is never called]
  Z -->|yes| C["build_context: numbered source blocks, 12,000 character limit"]
  C --> P[System rules, recent history, sources and question]
  P --> L[LLM returns JSON: answer and insufficient_context]
  L --> V{validate_citations}
  V -->|insufficient_context is true| I[insufficient_context]
  V -->|no valid citation| W[ungrounded: answer withheld]
  V -->|valid citation| G[grounded: answer with file and page]
```

### 5.8 Evaluation

```mermaid
flowchart TD
  DS[Dataset: questions, expected answers, relevant pages] --> EX[Experiment: frozen config and dataset copy]
  EX --> RUN[Background run, one question at a time]
  RUN --> RM[Retrieval metrics: Hit, Precision, Recall, MRR, MAP, NDCG, evidence recall]
  RUN --> JM[LLM judge: faithfulness, relevancy, correctness and more]
  RUN --> RF[Refusal: correct, false or missed]
  RM --> AG[aggregate: mean, n, 95% interval]
  JM --> AG
  RF --> AG
  AG --> CP[compare_runs: same questions, paired difference]
```

### 5.9 Deployment today

```mermaid
flowchart LR
  T1["Terminal 1: uvicorn app.main:app"] --- M[Your laptop]
  T2["Terminal 2: npm run dev"] --- M
  M -.->|planned, not built| K[Docker Compose, Phase 8]
```

---

## 6. Synchronous or background?

| Work | How it runs |
|---|---|
| Text extraction, indexing, evaluation runs | **Background**: `JobRunner`, a pool of 2 threads. Status is saved in the `jobs` table and the UI polls every 1.5 to 2 seconds |
| Asking a question | **Synchronous**: the request stays open until the answer is ready. No streaming |
| Most routes | Plain `def`, so FastAPI runs them in worker threads |
| Upload and dataset import | `async def`, for reading the file |

**A real weakness you can mention yourself:** `upload_documents` is `async def`, but after
reading the file it validates the PDF and writes to disk and SQLite with blocking calls. That
holds up the event loop, so other requests wait. The fix is `run_in_threadpool` or a plain `def`.

If the server restarts, half-finished documents are processed again. Interrupted indexing and
evaluation jobs are marked as failed or interrupted, not resumed.

---

## 7. API map (63 endpoints, all under `/api`)

| Group | Endpoints |
|---|---|
| Documents | `POST /documents/upload`, `GET /documents`, `GET` and `DELETE /documents/{id}`, `GET .../pages`, `GET .../file`, `POST .../process` |
| Chunks | `GET /chunks/strategies`, `POST /chunks/{id}/preview` (not saved), `POST` and `GET /chunks/{id}` |
| Indexes | `POST /documents/{id}/index`, `GET /documents/{id}/indexes`, `GET /indexes`, `GET` and `DELETE /indexes/{id}`, `GET /embeddings/providers` |
| RAG | `GET /rag/options`, `POST /retrieval/search` (no LLM), `POST /rag/answer` (not saved) |
| Chat | `POST` and `GET /chat/sessions`, `GET` and `DELETE /chat/sessions/{id}`, `POST .../messages` |
| Datasets | create, list, read, update, delete; questions; import; export (10 endpoints) |
| Experiments | create, list, read, rename, delete; `POST /experiments/retrieval-matrix`; `POST /experiments/{id}/runs` |
| Results | `GET /runs`, `/runs/{id}`, `.../results`, one result, CSV and PNG export, `POST /compare`, comparison PNG |
| System | `/health`, `/evaluation/options`, `/overview`, `/config/*`, `/jobs`, `/settings`, `/providers` |

There is **no login or API key on any endpoint**. The app is designed for one local user.

---

## 8. The "no indexed documents" bug, reproduced

| Problem | Root cause | How it was diagnosed | Solution | Verification in this audit |
|---|---|---|---|---|
| Uploaded documents did not appear in the Playground | Indexing is a separate step and the UI never said so. Chunk previews are not saved | Backend, SQLite and Chroma were checked and were correct | "Search index" column, `indexing` summary in the API, links to index | On a scratch copy: after upload and preview, 0 stored chunks and 0 indexes. After indexing, the document was searchable |
| An index that finished while the page was open was never selected | `Playground.jsx` picked its index once, when the page first rendered | Component test | The selected index is now calculated from live data on every render | The new tests **fail on the old code (2 failures)** and pass now |

**True in your data right now:** the 25-page PDF is indexed (large, 28 chunks, 28 vectors). The
3-page PDF is **not** indexed, so the Playground cannot search it. That is expected behaviour.

### New problems found during this audit (not fixed)

| Finding | Evidence |
|---|---|
| If Chroma loses its vectors, the UI still shows the document as searchable | With the vectors missing, dense search returned HTTP 500 `vector_store_error`. BM25 still worked, because it reads SQLite. From the code, indexing the document again rebuilds the vectors |
| Short pages can merge into one chunk, which makes citations vague | A 3-page test PDF became 1 chunk, so its citation would read "pp. 1–3" |
| Semantic chunks can exceed BGE's 512-token limit | 2 of 39 chunks on your PDF. The end of those chunks is not in the vector |
| `pandas` is imported in `reports.py` but not declared directly | It is installed only because Seaborn needs it |
