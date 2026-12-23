# API, functions and execution traces

The endpoint list comes from the app's own OpenAPI output (63 operations). To see it live, start the
backend and open `http://localhost:8000/docs`.

**Rules for every endpoint**
- Prefix `/api`. No login.
- Invalid input returns 422, a missing item 404.
- Errors look like `{"error": {"code": "...", "message": "...", "details": ..., "request_id": "..."}}`.
- Route files are in `backend/app/api/routes/`.

---

## 1. The endpoints to know well

Examples are shortened. Ids and values are illustrative.

### Upload: `POST /api/documents/upload`
- **Purpose:** save files and start text extraction.
- **Input:** `multipart/form-data`, field `files` (up to 20 files, 25 MB each).
- **Runs:** `upload_documents()` → `register_upload()` → `submit_processing()` → background `process_document()`.
- **Response 200:** one outcome per file, so one bad file doesn't stop the rest.
```json
{"results": [
   {"filename": "policy.pdf", "status": "created", "job_id": "9f…", "document": {"id": "c1…", "status": "…"}, "error": null},
   {"filename": "photo.png", "status": "rejected", "error": {"code": "…", "message": "…"}}],
 "created": 1, "duplicates": 0, "rejected": 1}
```
- **Errors:** `too_many_files` (422). Problems with one file appear inside its own result.
- **Remember:** it doesn't index. That is a separate request.

### List documents: `GET /api/documents?status=`
- **Runs:** `list_documents()` and `indexing_summaries()`.
- **Response:** an array. The last field is what tells the UI whether a document can be searched.
```json
[{"id": "c1…", "filename": "policy.pdf", "page_count": 12, "status": "processed",
  "warnings": [], "indexing": {"indexed": 1, "in_progress": 0, "failed": 0}}]
```

### Index: `POST /api/documents/{document_id}/index`
- **Input:**
```json
{"chunking": {"strategy": "fixed", "params": {"chunk_size": 800, "chunk_overlap": 120}},
 "embedding": {"provider": "fastembed", "model": "BAAI/bge-small-en-v1.5"},
 "distance_metric": "cosine", "force": false}
```
- **Runs:** `plan_index()` → `request_indexing()` → background `run_index_job()`.
- **Response:** **202** with `job_id`, or **200** with `"reused": true`.
- **Errors:** 409 if it's already being indexed; 422 for bad chunking parameters.

### Search without an LLM: `POST /api/retrieval/search`
- **Input:** `{"index_id": "09d7…", "query": "refund period", "retrieval": {"method": "hybrid", "top_k": 5}}`
- **Runs:** `resolve_retrieval_config()` → `retrieve()`.
- **Response:** `query`, `config`, `index`, `results`, `candidates`, `timings_ms`, `stages`, `notes`. Each result has its dense, BM25, fused and rerank ranks.
- **Errors:** `empty_query`, `index_empty`, `documents_not_indexed`.

### Ask a question
| | `POST /api/rag/answer` | `POST /api/chat/sessions/{id}/messages` |
|---|---|---|
| Stored? | No | Yes, only on success |
| Uses history? | No | Yes, up to 3 earlier turns |
| Used by | API users | The Playground |

- **Input:** `{"index_id": "…", "question": "How long do refunds take?", "retrieval": {…}, "generation": {"temperature": 0}}`. The last two are optional; what you leave out uses the defaults.
- **Validation:** question from 1 to 4,000 characters; `top_k` 1–50; `temperature` 0–2.
- **Runs:** `run_rag()`; the chat version goes through `send_message()`.
- **Response of `/rag/answer`:**
```json
{"status": "grounded", "answer": "Refunds take up to 30 days [1].",
 "retrieval_query": "How long do refunds take?",
 "citations": {"valid": [{"n": 1, "filename": "policy.pdf", "page_label": "p. 3"}], "invalid": []},
 "usage": {"input_tokens": 1450, "output_tokens": 40},
 "timings_ms": {"retrieval": 1400, "generation": 900, "total": 2310}}
```
- **Errors:** 503 when no key is set; 502 when the provider fails; 429 for rate limits.
- **Remember:** "I don't know" is a **200**. It's a valid outcome, not an error.

### Chat history
| Request | Purpose |
|---|---|
| `POST /api/chat/sessions` | Create (201) |
| `GET /api/chat/sessions` | List, newest first, with message counts |
| `GET /api/chat/sessions/{id}` | All messages, with their traces |
| `DELETE /api/chat/sessions/{id}` | Delete with messages (204) |

### Health: `GET /api/health`
```json
{"status": "ok", "version": "…", "environment": "development",
 "components": {"database": {"status": "ok", "latency_ms": 0.4}, "vector_store": {"status": "ok"}},
 "providers": {"gemini": {"configured": true}, "groq": {"configured": true}}}
```
`configured` means only that a key is set. It doesn't mean the provider works.

### Evaluation datasets
| Request | Purpose |
|---|---|
| `GET/POST /api/datasets` | List, create |
| `GET/PATCH/DELETE /api/datasets/{id}` | Read, rename, delete |
| `POST /api/datasets/{id}/questions` | Add a question |
| `PUT/DELETE /api/datasets/{id}/questions/{qid}` | Change or remove one |
| `POST /api/datasets/{id}/import?dry_run=true` | Check a file first, then import |
| `GET /api/datasets/{id}/export` | Download |

A question: `{"question": "…", "expected_answer": "…", "question_type": "answerable", "relevant": [{"document_id": "…", "pages": [3], "grade": 3}]}`

### Experiments and runs
| Request | Purpose |
|---|---|
| `POST /api/experiments` | Create (201), or return the identical one (200, `reused`) |
| `POST /api/experiments/retrieval-matrix` | One experiment for each method, with and without reranking |
| `GET/PATCH/DELETE /api/experiments/{id}` | Read, rename or add notes, delete |
| `POST /api/experiments/{id}/runs` | Start a run (202) |
| `GET /api/runs/{id}` | Progress and totals |
| `GET /api/runs/{id}/results` | Per-question results; filter by failure tag or type |
| `GET /api/runs/{id}/export.csv`, `/report.png` | Downloads |
| `POST /api/compare` | Compare 2 to 8 runs; 409 if the questions differ |

### Everything else
| Group | Endpoints |
|---|---|
| Documents | `GET/DELETE /documents/{id}`, `/pages`, `/file`, `POST /process`, `GET /documents/{id}/indexes` |
| Chunks | `GET /chunks/strategies`, `POST /chunks/{id}/preview` (not saved), `POST /chunks/{id}` (saved), `GET /chunks/{id}` |
| Indexes | `GET /indexes`, `GET/DELETE /indexes/{id}` (409 `index_in_use` if an experiment needs it) |
| Settings | `GET /settings`, `PUT/DELETE /settings/{section}` |
| Providers | `GET /providers`, `POST /providers/{p}/check` (reachable?), `POST /providers/{p}/verify` (one real call) |
| Other | `/overview`, `/jobs`, `/jobs/{id}`, `/config/upload`, `/config/models`, `/embeddings/providers`, `/rag/options`, `/evaluation/options`, `/compare/report.png` |

---

## 2. The 40 functions and classes that matter

Paths are under `backend/app/`.

### Start-up and shared tools
| Name | File | Input → output | Called by | Why it matters |
|---|---|---|---|---|
| `create_app` | `main.py` | settings → FastAPI app | Uvicorn | Connects everything |
| `Settings` | `core/config.py` | environment → typed settings | everywhere | Limits and secrets |
| `config_hash` | `core/hashing.py` | object → 16-character id | indexing, experiments | Reuse and reproducibility |
| `call_with_retry` | `core/retry.py` | function, policy → its result | LLM and embedding providers | Survives short outages |
| `RateLimiter` | `core/rate_limit.py` | waits when needed | providers | Stays under limits |
| `AppError` | `core/errors.py` | base error | all services | One error format |
| `JobRunner.submit` | `services/jobs/runner.py` | type, payload, function → job id | upload, index, runs | Background work |

### Ingestion and chunking (`services/…`)
| Name | File | Input → output | Called by | Why it matters |
|---|---|---|---|---|
| `register_upload` | `ingestion/service.py` | name, bytes → outcome | upload route | Validates, finds duplicates, saves |
| `process_document` | `ingestion/service.py` | document id → summary | job | Extract, clean, store |
| `load_pdf` | `ingestion/loaders/pdf.py` | bytes → pages | `process_document` | Reads PDFs |
| `clean_pages` | `ingestion/cleaning.py` | raw pages → clean pages | `process_document` | Removes noise |
| `remove_repeated_headers_footers` | `ingestion/cleaning.py` | pages → pages and removed lines | `clean_pages` | Keeps junk out of chunks |
| `build_source_text` | `chunking/source.py` | pages → `SourceText` | chunking | Page positions |
| `split_recursive` | `chunking/recursive.py` | text, size, overlap → chunks | fixed and large | Main splitter |
| `split_semantic` | `chunking/semantic.py` | text, params, model → chunks, diagnostics | semantic | Splits where topics change |
| `resolve_params` | `chunking/params.py` | strategy, overrides → checked params | preview, indexing | One place for defaults |

### Embedding and indexing
| Name | File | Input → output | Called by | Why it matters |
|---|---|---|---|---|
| `EmbeddingProvider` | `embeddings/base.py` | texts → vectors | indexing, retrieval | Interface for every model |
| `FastEmbedProvider` | `embeddings/local.py` | texts → 384 numbers each | registry | Default model |
| `EmbeddingCache` | `embeddings/cache.py` | keys → stored vectors | provider | Avoids repeat work |
| `VectorStore` | `vectorstore/chroma.py` | upsert, query, delete | indexing, retrieval | Only door to Chroma |
| `plan_index` | `indexing/service.py` | settings → `IndexPlan`, provider | index route | Calculates the index id |
| `request_indexing` | `indexing/service.py` | document, plan → reuse or queue | index route | Avoids duplicate work |
| `run_index_job` | `indexing/service.py` | plan, document → summary | job | Chunk, embed, store, check |
| `purge_document_vectors` | `indexing/service.py` | document → vectors removed | delete, reprocess | No stale vectors |

### Retrieval and answering
| Name | File | Input → output | Called by | Why it matters |
|---|---|---|---|---|
| `retrieve` | `retrieval/service.py` | query, config → ranked chunks | search, `run_rag`, evaluation | The whole search |
| `BM25Index.search` | `retrieval/bm25.py` | query, k → hits | `retrieve` | Keyword search |
| `rrf` | `retrieval/fusion.py` | ranked lists → one list | `retrieve` | Joins dense and BM25 |
| `CrossEncoderReranker.score` | `retrieval/rerank.py` | query, texts → scores | `retrieve` | Best measured improvement |
| `build_context` | `rag/context.py` | chunks, limit → source block | `run_rag` | What the LLM sees |
| `rewrite_query` | `rag/pipeline.py` | question, history → standalone question | `run_rag` | Follow-ups work |
| `run_rag` | `rag/pipeline.py` | question, configs → full trace | answer, chat, evaluation | The heart of the app |
| `parse_answer` | `rag/citations.py` | raw text → answer, flags | `run_rag` | Handles imperfect JSON |
| `validate_citations` | `rag/citations.py` | answer, n → checked answer | `run_rag` | Removes false citations |
| `send_message` | `rag/chat.py` | chat, question → two messages | chat route | Saves only on success |
| `GroqLLM.generate` | `generation/providers.py` | messages → `LLMResponse` | `run_rag`, judge | Calls the LLM |

### Evaluation (`services/…`)
| Name | File | Input → output | Called by | Why it matters |
|---|---|---|---|---|
| `create_experiment` | `experiments/service.py` | request → experiment, reused, warnings | route | Freezes the configuration |
| `execute_run` | `experiments/service.py` | run id → summary | job | Loops over the questions |
| `evaluate_question` | `experiments/service.py` | question → one result | `execute_run` | Uses the same code as real users |
| `Judge.evaluate` | `evaluation/judge.py` | metric, inputs → `Verdict` | `evaluate_answer` | LLM marking with failure states |
| `compare_runs` | `experiments/compare.py` | run ids → paired differences | compare route | Fair comparisons |

---

## 3. Execution traces

### Trace 1: uploading a PDF and making it searchable
```text
Browser: Documents page → useUploadDocuments → api/client.js
 POST /api/documents/upload
  upload_documents()                      routes/documents.py
   ├─ read at most 25 MB + 1 byte
   ├─ register_upload()                   validate → SHA-256 → duplicate? → save as <uuid>.pdf → row
   └─ submit_processing()                 job row + thread
 ← 200 {results: [...]}
 [thread] process_document()
   load_pdf() → clean_pages() → document_pages rows → status "processed"
 Browser polls GET /api/documents every 1.5 s, then stops

User presses "Index"                      ← nothing is searchable before this
 POST /api/documents/{id}/index
  plan_index() → index id = hash(chunking + embedding + distance)
  request_indexing() → reuse (200), or queue (202)
 [thread] run_index_job()
   stored chunks, or create them → delete old vectors
   batches of 64: embed_documents() → validate_vectors() → VectorStore.upsert()
   count check → status "indexed"
```

### Trace 2: asking a follow-up question
```text
Playground → useSendMessage → POST /api/chat/sessions/{id}/messages
 send()                                   routes/rag.py
  └─ send_message()                       rag/chat.py
     ├─ history_for()                     earlier turns
     ├─ run_rag()                         rag/pipeline.py
     │   1 llms.get()                     fails now if no key
     │   2 rewrite_query()                "Can I carry it over?" → standalone question
     │   3 retrieve()
     │       embed_query → Chroma top 20
     │       tokenize → BM25 top 20
     │       rrf() → cross-encoder on 20 → top 5
     │   4 build_context()                numbered blocks, at most 12,000 characters
     │   5 GroqLLM.generate()             limiter → call → retry if temporary
     │   6 parse_answer() → validate_citations()
     │   7 status: grounded / insufficient_context / ungrounded
     └─ save user and assistant rows together
 ← {user, assistant}
Playground: the answer with clickable [n]; the Inspector shows each stage
```

### Trace 3: running an experiment
```text
Experiments page → POST /api/experiments
  create_experiment(): fill in defaults → copy questions → hash → new, or the existing one
→ POST /api/experiments/{id}/runs
  preflight(): are the documents indexed, are the models available?
  start_run(): run row + job → 202
 [thread] execute_run()
   for each question:
     evaluate_question()
       retrieval mode:   retrieve() → page labels → hit, recall, MRR, NDCG
       end-to-end mode:  run_rag() → the same, plus refusal check and judge metrics
     commit                               ← finished questions survive a crash
   fatal error, or 5 failures in a row → aborted
   aggregate(): means, 95% intervals, failure tags
 Browser polls, then Analytics shows the run
→ POST /api/compare → compare_runs(): same questions only, paired differences
```

### Trace 4: an error travelling back
```text
Groq answers 401
 → GroqLLM: permanent, so no retry → ProviderError(code="provider_auth_error")
 → run_rag stops, and send_message saves nothing
 → handler in core/errors.py → 502 {"error": {"code": "provider_auth_error", ...}}
 → Axios interceptor → normalizeError() → ApiError
 → the Playground shows the message; the request id is in the backend log
```
