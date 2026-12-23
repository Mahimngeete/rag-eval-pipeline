# Module 2: Python and backend

**How to read every question bank from here on.** *Say* is your interview answer. *Detail* is the
technical background. *Example* is concrete. *Follow-up* is the likely next question and its answer.

---

## Learn it

### 2.A What a backend and an API are

**Simple.** The backend is the program that does the work. An **API** is the set of requests it
accepts. Your React page asks, FastAPI answers.

**Analogy.** A restaurant: the menu is the API, the waiter carries requests, the kitchen is the
service layer, and the store room is the database.

**Technical.** Requests travel over HTTP. Each has a *method* (GET reads, POST creates or triggers,
PUT replaces, PATCH changes part, DELETE removes), a URL, optional JSON, and gets a *status code*:
2xx success, 4xx the caller's mistake, 5xx the server's.

**Our project.** `backend/app/main.py` builds the app in `create_app()`. Routes are in
`app/api/routes/`, logic in `app/services/`.

```python
@router.get("/{document_id}", response_model=DocumentOut)
def get_document(document_id: str, session: Session = Depends(get_session)) -> DocumentOut:
    doc = docs.get_document_or_404(session, document_id)
    return DocumentOut.from_model(doc, indexing_summaries(session, [doc.id])[doc.id])
```

Read it in order: a GET route; the id comes from the URL; a database session is supplied by
`Depends`; a missing document becomes a 404; the result is shaped by the `DocumentOut` schema.

### 2.B Pydantic: checking data at the door

**Simple.** Pydantic compares incoming data with a class you wrote and rejects anything that does
not fit.

**Our project** (`services/retrieval/service.py`):

```python
class RetrievalConfig(BaseModel):
    method: Method = "hybrid"
    top_k: int = Field(5, ge=1, le=50)
    candidate_k: int = Field(20, ge=1, le=200)
    ...
    @model_validator(mode="after")
    def _check(self) -> RetrievalConfig:
        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be >= top_k")
```

`ge`/`le` limit one field. `model_validator` checks fields *against each other*.

**Misconception:** "Pydantic is only for API requests." Here it also validates the LLM judge's
output and the settings read from `.env`.

### 2.C Dependency injection

**Simple.** A function says what it needs, and the framework hands it over.

**Analogy.** A surgeon asks for a scalpel and does not go and find one. In a rehearsal, someone can
hand over a plastic one.

**Our project** (`api/deps.py`):

```python
def get_vector_store(request: Request) -> VectorStore:
    return request.app.state.vector_store
```

One `VectorStore` is made at startup and shared. In tests, fake models are registered instead, so
nothing calls Groq.

### 2.D Sync, async and threads

**Simple.** *Async* code can pause while waiting and let other work run. *Sync* code holds its
place until finished.

**Analogy.** One waiter (the event loop) serves many tables, as long as they never stand still in
the kitchen.

**Technical.** FastAPI runs `async def` routes on the event loop and plain `def` routes in a thread
pool. A blocking call inside `async def` freezes everybody.

**Our project.** Almost all routes are plain `def`, because SQLAlchemy here is synchronous and local
models use the CPU. Two are `async def`: document upload and dataset import. Upload then does
blocking work, which is a real weakness (see 2.8).

**Misconception:** "async is always faster." It helps when *waiting*, not when *computing*.

### 2.E Background jobs

Long work runs in `JobRunner` (`services/jobs/runner.py`): a `ThreadPoolExecutor` with 2 workers,
plus a `jobs` table so progress can be seen.

```python
def submit(self, job_type, payload, fn) -> str:
    with self._sf() as s:
        job = Job(type=job_type, payload=payload, status=JobStatus.QUEUED)
        s.add(job); s.commit()          # condensed
    ...
        self._futures[job_id] = self._pool.submit(self._run, job_id, fn)
    return job_id
```

The status is saved first, so the UI can always ask "how is job X?".

---

## Question bank

### 2.1 Why FastAPI and not Flask?
- **Say:** "My API has a lot of structured configuration, so I wanted automatic validation, typed dependencies and generated docs. FastAPI gives those out of the box. Flask would work, but I'd add those pieces myself."
- **Detail:** FastAPI builds the OpenAPI document from type hints; ours is at `/docs` with 63 operations. *The repository doesn't record a comparison with Flask, so present this as engineering reasoning, not as a documented decision.*
- **Example:** Sending `top_k: 500` is rejected with a 422 before any search runs.
- **Follow-up:** *"When would Flask be better?"* A very small app, or a team with many existing Flask extensions.

### 2.2 What is REST, and is your API RESTful?
- **Say:** "REST models things as resources with URLs and uses HTTP methods on them. Mine mostly follows it: documents, datasets, experiments and runs are resources. A few endpoints are actions, like `/retrieval/search`."
- **Detail:** `POST /documents/{id}/process` is an action on a resource. That is a practical exception.
- **Example:** `GET /api/runs/{id}/results` reads the results that belong to one run.
- **Follow-up:** *"Why is search a POST if it only reads?"* Its configuration is a nested JSON object, which doesn't fit well in a URL.

### 2.3 Which status codes do you use, and why?
- **Say:** "201 when something is created, 202 when work is accepted but not finished, 204 for deletes, 404 for missing, 409 for conflicts, 422 for invalid input, 429 for rate limits, 502 and 503 for provider problems."
- **Detail:** Each comes from an exception class in `core/errors.py`, for example `ConflictError.status_code = 409`.
- **Example:** Indexing returns 202 plus a `job_id`. If the same index already exists, it returns 200 with `reused: true`.
- **Follow-up:** *"Why 202 rather than 200?"* 200 would suggest the vectors are ready. They aren't yet.

### 2.4 How does Pydantic help you?
- **Say:** "It turns loose JSON into typed objects and explains exactly what is wrong. I use it at three borders: API requests, configuration and LLM judge output."
- **Detail:** `extra="forbid"` on experiment schemas rejects unknown fields, so a typo can't be silently ignored.
- **Example:** `chunk_overlap` 900 with `chunk_size` 800 fails: "chunk_overlap must be smaller than chunk_size".
- **Follow-up:** *"Why validate an LLM's output?"* A model can return the wrong shape. An invalid judge reply is marked `judge_invalid_response`; it doesn't become a score of 0.

### 2.5 Explain dependency injection in your project.
- **Say:** "Routes declare what they need with `Depends`: a session, the vector store, the model registries. FastAPI supplies them. It avoids global imports and makes testing easy."
- **Detail:** `get_session()` is a generator: it yields a session, rolls back on an exception and always closes.
- **Example:** Tests swap real models for `tests/fakes/providers.py`, so the offline tests need no network.
- **Follow-up:** *"Where do shared objects live?"* On `app.state`, created in `create_app()` or in the lifespan.

### 2.6 How do you handle errors?
- **Say:** "Services raise typed errors. Central handlers convert every one into the same JSON envelope, so the frontend handles one shape."
- **Detail:** The shape is `{"error": {"code", "message", "details", "request_id"}}`. Unexpected exceptions are logged in full, but the user sees only "An unexpected error occurred".
- **Example:** Asking an empty index returns code `index_empty`, with a readable message.
- **Follow-up:** *"Why have a code as well as a message?"* Code is for programs and stays stable. The message is for people and may be reworded.

### 2.7 How is a file upload made safe?
- **Say:** "I don't trust the name or the extension. I limit size and count, check the actual content, and store the file under a generated id."
- **Detail:** `f.read(settings.max_upload_bytes + 1)` reads one byte over the limit, enough to detect an oversized file without loading all of it. `resolve_storage_path()` refuses paths outside the upload folder.
- **Example:** A file named `../../evil.pdf` is saved as `<uuid>.pdf`. The original name is only display text.
- **Follow-up:** *"What about a corrupted or password-protected PDF?"* It is rejected with a specific code, and the other files in the batch continue.

### 2.8 Is your upload endpoint truly asynchronous?
- **Say:** "Not fully, and I'd fix it. It's `async def` and awaits the file read, but then runs validation, disk writes and SQLite calls that block the event loop."
- **Detail:** Fix it with `run_in_threadpool(docs.register_upload, ...)`, or by making the route a plain `def`.
- **Example:** While a 25 MB PDF is being validated, a health check sent at the same time has to wait.
- **Follow-up:** *"Why hasn't it hurt you?"* There is one local user, and the slow part, extraction, already runs in a background job.

### 2.9 Why background jobs instead of doing the work in the request?
- **Say:** "Extraction, embedding and evaluation can take minutes. A request held that long can time out and gives no progress. So I return quickly and let the UI poll."
- **Detail:** `JobRunner` stores `queued`, `running`, `succeeded`, `failed` or `interrupted`. The UI polls every 1.5 to 2 seconds, only while something is active.
- **Example:** My benchmark's ten runs were queued at once and executed two at a time.
- **Follow-up:** *"Why not Celery?"* It needs a broker such as Redis. For one local user, a thread pool plus a table is enough. DEVELOPMENT.md records that choice.

### 2.10 What happens to jobs if the server crashes?
- **Say:** "The threads are lost, but the status is in the database. On startup, unfinished jobs are marked interrupted. Unprocessed documents are processed again automatically."
- **Detail:** `mark_interrupted_jobs`, `mark_interrupted_indexing` and `mark_interrupted_runs` run in the lifespan. Reprocessing is safe because it replaces pages, so running it twice gives the same result (it is *idempotent*).
- **Example:** Stop the server during indexing: the entry becomes `failed` with "Interrupted by a restart; index again".
- **Follow-up:** *"Why not resume an evaluation?"* It isn't implemented. Finished questions are kept, because each is committed separately, but a new run starts from the beginning.

### 2.11 What is middleware, and what does yours do?
- **Say:** "Middleware wraps every request. Mine assigns a request id, adds security headers, and logs method, path, status and duration."
- **Detail:** A client's `x-request-id` is reused only if it matches `[A-Za-z0-9._-]{1,64}`. Otherwise someone could inject text into the logs.
- **Example:** An error shows a `request_id`. Searching the logs for it finds every line for that request.
- **Follow-up:** *"How does the id reach deep log lines?"* `structlog.contextvars` binds it to the current context.

### 2.12 What is CORS?
- **Say:** "Browsers stop a page on one origin from reading responses from another, unless the server allows it. CORS is that permission. I allow only the frontend's origin."
- **Detail:** `CORSMiddleware` uses `settings.cors_origins`, by default `http://localhost:5173`. In development, Vite also proxies `/api`, so the browser sees a single origin.
- **Example:** A page on another website can't read my API's responses.
- **Follow-up:** *"Does CORS protect the API?"* No. It is enforced by browsers. `curl` ignores it. Protection needs authentication, which this app doesn't have.

### 2.13 What is Uvicorn?
- **Say:** "FastAPI defines the app. Uvicorn is the server that listens on the port and passes requests to it, using the ASGI standard."
- **Detail:** ASGI is the interface between Python web servers and async applications.
- **Example:** `uvicorn app.main:app` means: load the object `app` from `app/main.py`.
- **Follow-up:** *"Could you run four workers?"* Not safely today. The job runner, rate limiter, settings and BM25 cache live in one process's memory. Embedded Chroma and startup recovery also assume a single process.

### 2.14 Why SQLite, and what are its limits?
- **Say:** "It needs no server and suits a local single-user tool. The limit is concurrent writing: one writer at a time."
- **Detail:** `db/session.py` turns on foreign keys, WAL mode (readers don't block the writer) and a 5-second busy timeout.
- **Example:** The UI can keep polling while a background job saves chunks.
- **Follow-up:** *"How hard is moving to PostgreSQL?"* SQLAlchemy and Alembic help, but the embedding cache uses a SQLite-specific insert, so some code must change.
