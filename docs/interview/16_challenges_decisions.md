# Challenges and design decisions

## Part A: real problems from this project

Most of these come from `DEVELOPMENT.md`, the project's own log. I ran the checks marked ✔ myself
while preparing this guide. **Tell only the stories you can explain in depth.** Three is enough.

| Problem | Root cause | How it was diagnosed | Solution | Verification |
|---|---|---|---|---|
| ✔ Uploaded documents were missing in the Playground | Indexing was a separate, unexplained step, and the page chose its index once at first render | Followed the document's state from upload to Playground | `indexing` summary in the API, clearer UI, selection derived from live data | New tests fail on the old code and pass on the new |
| Header removal deleted real text such as "Clause 1.1…" | Digits were treated as wildcards in every line, so numbered clauses looked repeated | Test on numbered body text | Wildcards only in lines of 8 words or fewer | Regression test |
| Chunks never crossed pages | Pages were joined with a blank line, the splitter's strongest separator | Page-range check on chunks | Join with a single newline | ✔ Many large chunks in the benchmark index cover more than one page |
| Embedding looked very slow (22 s, 67 s) | Model loading was counted as embedding time | Compared first and later calls | Load first, then start timing | Separate timings |
| Models stopped working | Groq and Google withdrew older models | `model_not_found` from the provider | Updated the catalog, handled reasoning models | Your database has four real GPT-OSS 120B answers |
| Model check returned an empty reply | Hidden reasoning used all 16 allowed tokens | Finish reason and token usage | Limit raised to 256 | As above |
| Valid citations were rejected | GPT-OSS sometimes writes `【1】`, not `[1]` | Read the raw model output | Accept and normalise both | Unit tests |
| Daily quota errors were retried five times | Every 429 was treated the same | Read the error text | Daily limits fail at once; waits up to 120 s respected | Unit tests with simulated errors |
| Slow first page load | One 986 kB JavaScript bundle | Build output | Lazy pages, charts loaded separately | Log records 367 kB for the first load |
| Real keys in `.env.example` | A template was used as the real file | Security review | Commit rewritten, template blanked, rotation advised | ✔ No commit contains a key, but an uncommitted leftover object in the local `.git` still holds the current Groq key. Replace it (see [release audit](RELEASE_AUDIT.md)) |

### Problems found while preparing this guide (not fixed)

| Problem | Evidence | Likely fix |
|---|---|---|
| Table facts are hard to find | 3 of the 6 fixed-chunk misses are rows of one table | Write table rows as sentences |
| The reranker sometimes removes the right chunk | Four cases in the saved traces | Combine fused and rerank ranks, or keep more chunks |
| Text beyond 512 tokens isn't embedded | 2 of 39 semantic chunks are over the limit | Limit by the model's own tokenizer |
| UI says "Searchable" when vectors are gone | Reproduced on a copy | Compare counts at startup |
| Upload blocks the server | `async def` calling sync work | Use a thread pool |

### Potential problems (not observed)
Slow search with very many chunks, memory use with very large PDFs, CPU overload with many users, and
conflicting document versions. Introduce these with "I would expect…", never "we had…".

### How to tell a bug story in one minute
**Symptom → what I checked → the real cause → the fix → how I proved it → what I learned.**

> "Documents were uploaded but didn't appear in the Playground. I checked their status and saw they were
> processed but not indexed. There was also a second cause: the page picked its index only once, when it
> opened. We showed indexing status in the UI and calculated the selection from live data. The new tests
> fail on the old code and pass on the new. I learned not to copy server data into component state."

---

## Part B: design decisions

**Source** tells you what you may claim. **Documented** means the reason is written in the project.
**Reasoning** means it's a sensible engineering explanation, but the project doesn't record why. Then
say "it suits this project because…", not "we compared them and chose…".

| Decision | Source | Why it suits | Other options | Advantages | Disadvantages | When the other is better |
|---|---|---|---|---|---|---|
| FastAPI | Reasoning | Typed config, validation, generated docs | Flask, Django | Less repeated code | Async mistakes are easy | Flask for tiny apps; Django for admin and accounts |
| React | Documented | Replaced Streamlit by user decision | Streamlit, Gradio | Full control of a rich UI | More code, a second language | A quick internal demo |
| Separate frontend and backend | Documented | API and SPA are developed and tested separately | One Streamlit app | Reusable API | CORS, two processes | One-person prototype |
| ChromaDB | Reasoning | Embedded, saved on disk, filters | FAISS, Pinecone, Weaviate | No server to run | One machine | FAISS for raw speed; Pinecone for managed scale; Weaviate for a self-hosted server with built-in hybrid search |
| Groq by default | Documented as a preference | Fast hosted open models | Gemini, OpenAI, local models | No GPU needed | Limits, models change, data leaves the machine | Local model for strict privacy |
| Embeddings separate from the LLM | Reasoning | They're different tasks | One provider for both | Change the LLM without re-indexing | Two kinds of model to manage | One vendor for simpler billing |
| BGE small | Reasoning | Small, local, 384 dimensions | MiniLM, Gemini, larger BGE | Free, private | English, 512 tokens | Multilingual or long text |
| PyMuPDF for PDFs | Reasoning | Fast, page by page | pypdf, pdfplumber, OCR services | Page numbers kept | Weak on tables; AGPL or commercial licence | pdfplumber for tables; OCR for scans |
| Three chunking strategies | Documented as the project's aim | Quality depends on the documents | One fixed setting | A decision based on data | More indexes | Once you know the winner |
| Own semantic chunker | Documented | Exact positions for page citations | LangChain `SemanticChunker` | Correct pages, diagnostics | Must be maintained | When pages don't matter |
| Own BM25 | Documented | Explainable scores, no dependency | `rank-bm25`, OpenSearch | About 60 lines, clear | Checks every chunk; English only | Large collections: OpenSearch |
| Hybrid and reranking on | Documented as a preference | Cover meaning and exact words | Dense only | Later measured: +20 points against dense | Over 1 s of CPU | When speed matters most |
| LLM judge | Reasoning, with documented rules | Marks meaning, not only words | Humans, ROUGE, BLEU | Scales | Cost, bias | Humans for final or high-risk checks |
| One collection per configuration | Documented | Prevents mixed vectors | One collection with labels | Reuse, fair tests | More storage | A product with only one configuration |
| SQLite holds the text | Documented | Chroma can be rebuilt | Only in Chroma | One source of truth | Two stores to keep in step | A database that does both, such as pgvector |
| Threads, not Celery | Documented | One local user | Celery, RQ | No broker | Lost on crash, one process | Several servers |
| Docker | **Not implemented** | Planned for Phase 8 | none | — | — | — |

**The licence point is worth knowing:** PyMuPDF is offered under AGPL or a commercial licence. For a
closed commercial product, check this before shipping.

### Two decisions to know deeply

**Withholding uncited answers.** *Gain:* fewer unsupported answers reach the user. *Cost:* a correct
answer without a citation is hidden. That happened with gpt-oss-20b, according to the log. It suits
policy or legal documents better than casual chat.

**One collection per configuration.** *Gain:* experiments can't mix data. *Cost:* the same document is
stored once for each configuration. My PDF now has three versions, which is what a benchmark needs and a
normal product doesn't.
