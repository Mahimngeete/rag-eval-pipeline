# Presenting the project, and its limits

Practise aloud. **Replace anything about your contribution with your own truth.** The pitches of 30
seconds and 2 minutes, and the non-technical one, are also in [Module 1](01_project_overview.md).

## Part A: 17 ready answers

### 1. 30 seconds
> "RAGBench answers questions from your documents with page citations, and measures how well each RAG
> setup works. It's built with FastAPI, React, ChromaDB and hosted LLMs. I compared chunking and retrieval
> on 45 questions. Reranking gave a clear improvement, while no chunking strategy was a clear winner."

### 2. One minute
> "Many RAG projects pick a chunk size and a search method by guessing. RAGBench lets you test them.
>
> You upload documents. The app extracts text, splits it in one of three ways, creates embeddings locally
> and stores them in ChromaDB. A question runs through meaning search and keyword search. The results are
> merged, reranked, and the best five go to the LLM. The answer must cite its sources, or it's withheld.
>
> For evaluation I have labelled questions, and every experiment saves its exact settings. On a 25-page
> paper, the answer was in the top five for 87% of 45 questions with the default setup, against 67% with
> meaning search only."

### 3. Two minutes
Say the one-minute version, then add:
> "Two design choices matter most. First, each configuration gets its own vector collection, named by a
> hash of its settings, so experiments can't mix data. Second, relevance labels are on pages, not chunks,
> so different chunk sizes can be judged with the same questions.
>
> I also learned where it fails. Facts inside tables are hard to find, and the reranker sometimes drops
> the correct chunk. The main limits are that it's a local, single-user tool without login, and that answer
> quality hasn't been measured with a real LLM judge yet. I would do that next."

### 4. Technical architecture
> "There are four layers. A React app calls a FastAPI REST API. Routes are thin and call services for
> ingestion, chunking, indexing, retrieval, generation and evaluation. SQLite holds text, chats and
> results. ChromaDB holds vectors. Embedding and reranking run locally on the CPU, and only the LLM is
> external. Long tasks run in background threads with their status in the database."

### 5. End-to-end workflow
> "Upload, extract, clean, chunk, embed, store. Then: question, rewrite if it's a follow-up, search in two
> ways, merge, rerank, build the context, generate, check citations, show."

### 6. For a non-technical person
> "Imagine an assistant who reads your company's documents. You ask a question, and it finds the right
> pages, writes a short answer and shows where it came from. If it can't find the answer, it's designed to
> say so. My project also gives that assistant exams, to find the best way of searching."

### 7. For an AI/ML interviewer
Focus on hybrid retrieval, the paired benchmark, confidence intervals, why Recall@5 can't be compared across
chunk sizes, and the case where reranking hurt.

### 8. For a backend interviewer
Focus on dependency injection, the error format, idempotent indexing, jobs that survive a restart, two
stores without a shared transaction, and why it can't run as several copies yet.

### 9. Your contribution
> "I built it with an AI coding assistant. I was responsible for **[what you really did: requirements,
> choices, testing, reviewing]**. For example, I decided **[one real decision]**. I can explain any part."

### 10. Challenges
Tell the Playground bug from [Part A](16_challenges_decisions.md), then the reranker finding.

### 11. Achievements you can prove
- The default pipeline had the answer text in the top five for **86.7%** of 45 questions, against **66.7%** for dense only.
- Reranking added **17.8 points** to dense search (95% interval 7 to 29).
- **335** backend tests and **61** frontend tests passed when last run.
- Always add: "on one 25-page document, retrieval only".

**Don't say:** "87% accuracy", "production-ready", "uses RAGAS", "deployed with Docker", or the old
54.5 / 58.9 / 59.9 table.

### 12. "Why did you build this?"
Your real reason belongs here. A possible one, if it's true:
> "I kept seeing advice such as 'use 500-token chunks' without evidence. I wanted to test it."

### 13. The most difficult part
> "Fair comparison. Larger chunks look better on page labels because each one covers more pages. So I also
> checked whether the retrieved text contains the answer, and compared strategies with a similar amount of text."

### 14. What would you improve?
> "First, table handling, since three misses were rows of one table. Second, the reranking step, because it
> sometimes drops the right chunk. Third, measure answers with a judge. Then login and Docker."

### 15. What did you learn?
> "Retrieval decides a lot of the quality. And a small benchmark can only support small claims. My chunking
> difference looked good until I calculated the interval."

### 16. "How is this different from ChatGPT?"
> "ChatGPT is a general assistant, and it can also read uploaded files. Mine controls every step: I can see
> which chunks were found and why, change one setting, and measure the effect. The value is transparency and
> testing, not a smarter model."

### 17. "How do you know it's good?"
> "For retrieval, I have measured results with intervals. For answer quality, I don't know yet. The metrics
> are built, but I haven't run them with a real judge. I also know specific failures, such as tables."

That last answer is strong *because* it's honest.

---

## Part B: limitations

| Area | Limitation | Effect |
|---|---|---|
| Retrieval | Tables and paraphrases missed; BM25 checks every chunk | Wrong or missing evidence; slow at scale |
| Embeddings | English only, 512 tokens, CPU | Poor for other languages; long chunks cut |
| Chunking | Sizes in characters; ignores headings and tables | Chunks without context |
| Latency | No streaming; retrieval took over 3 s in your real chats, the LLM 0.5 to 1.4 s | The user waits |
| API cost | No prices filled in, no budget limit | Cost can't be shown or capped |
| Context window | Limit in characters, not tokens | Not exact |
| Evaluation | One document, 45 scored questions, no judged answers (only four live chats), AI-drafted labels | Narrow claims only |
| Scalability | One process, SQLite, in-memory jobs and limiter | One machine |
| Security | No login, no user separation | Local use only |

## Part C: what to improve

### Already implemented
Hybrid search, RRF, reranking, follow-up rewriting, citation checks, refusals, embedding cache, retries and
rate limiting, duplicate detection, retrieval metrics with intervals, reproducible experiments.

### Partially implemented
| Item | What exists | What's missing |
|---|---|---|
| Answer evaluation | Seven judge metrics, tested with fakes | A real run, and a check against human marks |
| Prompt-injection defence | Isolation and warnings | Checks on whether the answer is supported |
| Metadata filter | By document | Date, type, owner |
| Monitoring | Logs, health check | Metrics, alerts |
| Cost tracking | Token counts | Prices, budgets |
| Gemini | Code and tests | A recorded successful generation |

### Not implemented
Docker, login, streaming, OCR, table extraction, parent-child retrieval, multi-query, compression, GraphRAG,
agents, document versions, CI.

### Recommended order

| # | Improvement | Why now | How to prove it worked |
|---|---|---|---|
| 1 | Review the 55 questions yourself | All results depend on them | You can defend each label |
| 2 | Table rows as sentences | Half of the fixed-chunk misses | Same questions, better answer-in-text |
| 3 | Better use of the reranker | It drops some correct chunks | Fewer "fused high, reranked low" cases |
| 4 | Judged answers on a few questions, then all | The biggest unknown | Faithfulness and correctness, with n |
| 5 | A second, different set of documents | Tests whether results hold | The same direction of effect |
| 6 | Startup check of vectors, and non-blocking upload | Known faults | Tests that reproduce them |
| 7 | Docker and CI | Easy for others to run | A clean machine starts it |
| 8 | Login and user separation | Needed before sharing it | Tests that user A can't read B's files |
| 9 | Streaming, then scaling | Only when there are users | Load test |
