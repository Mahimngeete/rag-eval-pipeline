# Module 13: questions about your own code

Interviewers use these to check that you understand the project. Open each file while you study.
Reference: [endpoints, functions and traces](15_api_functions_traces.md).

---

### 13.1 Walk me through `run_rag()`.
- **Say:** "It validates the question, gets the LLM first so a missing key fails early, rewrites follow-ups, retrieves, builds the context, generates, checks citations, sets a status, and returns a full trace."
- **Detail:** `backend/app/services/rag/pipeline.py`. `llms.get(...)` has the comment "fail fast before retrieval".
- **Example:** Without a Groq key the user gets an error at once, not after 1.5 seconds of searching.
- **Follow-up:** *"What does it return?"* Status, answer, original and rewritten question, candidates, context, citations, token usage, timings and the configuration used.

### 13.2 Which function decides whether an answer is shown?
- **Say:** "`run_rag()`, using `validate_citations()`. Insufficient evidence is shown as such. No valid citation means the answer is withheld. Otherwise it's grounded."
- **Detail:**
  ```python
  if parsed.insufficient:   status = "insufficient_context"
  elif not check.valid:     status = "ungrounded"      # answer replaced
  else:                     status = "grounded"        # condensed
  ```
- **Example:** The model writes "30 days [7]" but there are 5 sources. `[7]` is removed, no citation is left, and the answer is withheld.
- **Follow-up:** *"What if one citation is valid and one isn't?"* The invalid one is removed, the answer is shown as grounded, and the UI says which citation was removed.

### 13.3 How does `validate_citations()` work?
- **Say:** "It finds every citation with a regular expression, checks that the number is between 1 and the number of sources, and rewrites or removes it."
- **Detail:** `rag/citations.py`. It also accepts `【1】`, a style GPT-OSS sometimes uses.
- **Example:** With 5 sources, `[2, 9]` keeps 2 and drops 9.
- **Follow-up:** *"Does it check the meaning?"* No. That is the judge metric `citation_accuracy`, and only during evaluation.

### 13.4 What does `config_hash()` do, and why is it so important?
- **Say:** "It turns a configuration into a short, stable id. The same settings always give the same id, so I can reuse indexes and recognise duplicate experiments."
- **Detail:** `core/hashing.py`: JSON with sorted keys, then SHA-256, then the first 16 characters.
- **Example:** `{"a":1,"b":2}` and `{"b":2,"a":1}` get the same id.
- **Follow-up:** *"Could two configurations collide?"* 16 hex characters is 64 bits, so it's practically impossible at this scale, though not mathematically impossible.

### 13.5 How does a chunk get its page number?
- **Say:** "By position. `build_source_text()` records where each page starts and ends in the joined text. The chunk's start and end are compared with those."
- **Detail:** `SourceText.pages_for()` in `chunking/source.py` returns every page that overlaps.
- **Example:** Page 1 covers 0–999 and page 2 covers 1000–2000. A chunk from 900 to 1200 belongs to pages 1 and 2.
- **Follow-up:** *"How do you get positions from LangChain's splitter?"* It returns text only, so `locate_chunks()` finds each piece in order, searching from just before the previous chunk's end.

### 13.6 What happens inside `request_indexing()`?
- **Say:** "It decides between reuse and rebuild. An active job gives a 409. An already indexed document is reused only if the vector store really holds the right number of vectors."
- **Detail:** `present == entry.chunk_count and present > 0`. Otherwise it logs `index_entry_inconsistent` and queues the job again.
- **Example:** If the Chroma folder was deleted, "Index" should rebuild instead of claiming it's already done.
- **Follow-up:** *"Why not trust SQLite's status?"* Two stores can disagree. Checking the count is cheap.

### 13.7 How does `run_index_job()` protect against partial data?
- **Say:** "It removes the document's old vectors, embeds and writes in batches, then compares the count. On any exception it deletes what it wrote and marks the entry failed."
- **Detail:** `indexing/service.py`. The batch size is 64.
- **Example:** The embedding API fails at 70%. The user sees "failed" with a reason, and no partial results are searchable.
- **Follow-up:** *"What is the weakness?"* During a forced re-index the old vectors are gone until the new ones are written, so the document can't be searched during that time.

### 13.8 Which design patterns can you point to?
- **Say:** "Strategy for interchangeable providers, a registry to look them up and create them when first needed, dependency injection in routes, and a facade over Chroma."
- **Detail:** `LLMProvider`, `EmbeddingProvider` and `Reranker` are interfaces. `VectorStore` is the facade.
- **Example:** `llms.get("groq", "openai/gpt-oss-120b")` returns an object whose `generate()` works like any other's.
- **Follow-up:** *"How would you add OpenAI?"* Write one class with `generate()`, register it, and add its models to `models.yaml` and a key to `Settings`.

### 13.9 How are chat messages stored, and when?
- **Say:** "`send_message()` runs the pipeline first and stores the question and answer together only if it succeeds. So a failed call never leaves a question without an answer."
- **Detail:** `rag/chat.py`. The assistant row also stores retrieved chunks and the full trace.
- **Example:** On a Groq timeout, the history is unchanged and the user can try again.
- **Follow-up:** *"What is the downside?"* If the user reloads after a failure, their question isn't there. Also, a full trace in each row makes the database grow.

### 13.10 Describe one real bug, from symptom to proof.
- **Say:** "Uploaded documents didn't appear in the Playground. Indexing was a separate, unexplained step, and the page chose its index only once at first render. The API now reports indexing status, the UI explains the next step, and the selection is calculated from live data."
- **Detail:** Commit `33b9095`. See `indexing_summaries()` in `routes/documents.py` and `cfg` in `Playground.jsx`.
- **Example:** Open the Playground, then finish indexing in another tab. It now updates.
- **Follow-up:** *"How do you know it's fixed?"* The new tests fail on the old component (2 failures) and pass on the current one.

### 13.11 Explain a metric function line by line.
- **Say:** "`hit_at_k` checks that relevant chunks exist, looks at the first K results, and returns 1 if any is relevant, otherwise 0."
- **Detail:** `evaluation/retrieval_metrics.py`. `grades` are the relevance of returned chunks in order, and `ideal` holds all relevant grades in the index.
- **Example:** `hit_at_k([0, 2, 0], [2, 1], 3)` is 1.0; with k = 1 it is 0.0.
- **Follow-up:** *"What if nothing relevant exists?"* It raises `UndefinedMetricError`, and the question is excluded from the average.

### 13.12 How does the database connect documents, chunks and vectors?
- **Say:** "A document has pages and chunks. An index combines a chunking and an embedding configuration. `index_documents` links a document to an index with a status. The chunk id is also the vector id in Chroma."
- **Detail:** The `db/models/` folder, with 18 application tables.
- **Example:** One PDF in three indexes has three `index_documents` rows and three sets of chunks.
- **Follow-up:** *"What happens to the chunks when an index is deleted?"* The vectors are removed. Stored chunks can stay, since another index with the same chunking may use them.

### 13.13 Which part of the code are you least happy with?
- **Say:** "Three things: upload blocks the event loop, SQLite and Chroma can get out of step, and `experiments/service.py` does too much in one file."
- **Detail:** Fixes: a thread pool for upload, a consistency check at startup, and splitting configuration, execution and queries into separate files.
- **Example:** When I moved the Chroma folder in a test copy, the UI still said "Searchable".
- **Follow-up:** *"Which first?"* The consistency check, because it can mislead users.

### 13.14 How is the code tested?
- **Say:** "335 backend tests and 61 frontend tests passed when last run. They use fake models, so they need no keys. Tests with real providers and real models are separate."
- **Detail:** Pytest markers `live` and `models` are excluded by default; 13 tests were left out of that run.
- **Example:** Metric tests compare against values worked out by hand.
- **Follow-up:** *"What do the tests not prove?"* That answers are good, or that Groq and Gemini work today.
