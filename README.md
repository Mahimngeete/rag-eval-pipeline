<div align="center">

# RAGBench

### RAG Evaluation & Benchmarking Pipeline

**Build Retrieval-Augmented Generation pipelines, inspect every stage, and measure which configuration works better on your own documents.**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![React 19](https://img.shields.io/badge/React-19-20232A?logo=react&logoColor=61DAFB)
![ChromaDB](https://img.shields.io/badge/Vector_store-ChromaDB-5A67D8)
![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue)

[Preview](#preview) · [Results](#evaluation-and-benchmarking) · [Architecture](#system-architecture) · [Setup](#installation-and-setup) · [API](#api-documentation) · [Troubleshooting](#troubleshooting) · [Limitations](#limitations)

</div>

## Preview

![Playground with a cited answer and the pipeline inspector](screenshots/playground-answer.png)
<p align="center"><em>A real answer with a page citation. The inspector shows each stage, its scores and its time.</em></p>

| Compare configurations question by question | Compare chunking strategies side by side |
|---|---|
| ![Paired comparison of retrieval methods](screenshots/comparison.png) | ![Chunk Explorer](screenshots/chunk-explorer.png) |

All screenshots show the running application with the fictional documents in [`sample_data/`](sample_data/). More are in the [gallery](#screenshots).

## Overview

RAGBench is a local web application for people who build question-answering systems over documents. You upload files, choose how they are split, embedded and searched, ask questions, and then **measure** those choices on a labelled question set.

A RAG system has many settings, and most are chosen by habit. RAGBench treats each choice as an experiment: same questions, one change at a time, with sample sizes and confidence intervals. It is useful for engineers tuning a RAG system, and for students who want to see what happens between a question and an answer.

## Problem statement

| Challenge | What RAGBench does |
|---|---|
| The right passage is not retrieved | Combines meaning and keyword search, reranks, and shows every candidate's rank at each stage |
| Chunks cut a fact in half | Three chunking strategies, previewed side by side on the same document |
| Irrelevant context | Precision, NDCG and failure tags for each question |
| Hallucinated answers | Answers must cite retrieved sources; an answer without a valid citation is withheld |
| "It looked good in the demo" | Versioned datasets, repeatable experiments, paired comparisons |
| Choosing a chunking strategy | Page-level labels that stay valid for every strategy |

## Key features

**Documents and indexing**
- PDF, DOCX, TXT and Markdown upload, with content checks and duplicate detection
- Page-by-page extraction, text cleaning, and repeated header and footer removal
- Fixed-size, large and semantic chunking; every chunk keeps its exact position and pages
- Local embeddings, an embedding cache, and one vector collection per configuration

**Question answering**
- Dense, BM25 and hybrid retrieval (Reciprocal Rank Fusion) with cross-encoder reranking
- Follow-up questions, rewritten into standalone ones when needed
- Page citations checked in code, and explicit refusals when evidence is missing
- A full trace of every answer: candidates, scores, context, tokens and timings

**Evaluation**
- Datasets with expected answers, graded page labels and questions that should be refused
- Hit, precision, recall, evidence recall, MRR, MAP and NDCG at K, with bootstrap 95% intervals
- Immutable experiments, paired comparison of 2 to 8 runs, CSV and PNG export

**Status of LLM-dependent parts**

| Part | Status |
|---|---|
| Answers with Groq (`openai/gpt-oss-120b`) | Working; used for the screenshots |
| LLM-as-a-judge metrics (faithfulness, correctness and others) | Implemented and tested with fake models; **not yet validated with a real judge** |
| Gemini generation and embeddings | Implemented and tested with fake responses; **no confirmed live run** |

## Technology stack

| Category | Technology | Purpose |
|---|---|---|
| Backend | Python 3.12, FastAPI, Pydantic, Uvicorn | REST API and validation |
| Frontend | React 19, Vite, React Router, TanStack Query, Axios | Single-page application |
| Styling | Tailwind CSS 4 | Interface |
| Vector store | ChromaDB (embedded, on disk) | Vectors and similarity search |
| Database | SQLite, SQLAlchemy, Alembic | Text, chats, datasets, results |
| Embeddings | `BAAI/bge-small-en-v1.5` via FastEmbed (default); `all-MiniLM-L6-v2`; Gemini | Text to vectors |
| Keyword search | BM25, written for this project | Exact terms |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Second look at the candidates |
| LLM | Groq: GPT-OSS 120B (default), GPT-OSS 20B, Qwen3.8 27B; Google Gemini | Answers and judging |
| Documents | PyMuPDF, python-docx, LangChain text splitters | Extraction and recursive splitting |
| Charts | Recharts (browser), Matplotlib and Seaborn (PNG reports) | Visualization |
| Tests | pytest, Vitest, Testing Library | Automated tests |
| Tooling | uv, Ruff, ESLint | Dependencies and linting |

There is no Docker setup yet.

## System architecture

**The system**

```mermaid
flowchart LR
    U([User]) --> FE[React frontend] -->|REST| API[FastAPI backend]
    API --> ING[Ingestion and indexing]
    API --> RAG[RAG pipeline]
    API --> EV[Evaluation]
    EV -->|runs the same code| RAG
    ING --> SQL[(SQLite<br/>text, chats, results)]
    ING --> VDB[(ChromaDB<br/>vectors)]
    RAG --> SQL
    RAG --> VDB
    RAG --> LLM[[Groq or Gemini]]
    EV --> SQL
```

**From upload to searchable index** (background jobs)

```mermaid
flowchart LR
    A[Upload] --> B[Extract pages] --> C[Clean text] --> D[Chunk] --> E[Embed locally] --> F[(Store)]
```

**From question to checked answer**

```mermaid
flowchart LR
    Q[Question] --> W[Rewrite if follow-up]
    W --> D[Dense search]
    W --> K[BM25 search]
    D --> F[RRF fusion]
    K --> F
    F --> R[Cross-encoder rerank] --> C[Numbered sources] --> G[LLM] --> V{Valid citation?}
    V -->|yes| A[Answer with pages]
    V -->|no| N[Answer withheld]
    G -->|not enough evidence| I[Refusal]
```

**From dataset to comparison** (background jobs)

```mermaid
flowchart LR
    D[Labelled questions] --> S[Frozen experiment] --> R[Run each question] --> M[Metrics and 95% intervals] --> C[Paired comparison]
```

- **SQLite is the source of truth.** Chroma holds vectors that can be rebuilt from it.
- **Content-addressed indexes.** A collection's name is a hash of its chunking, embedding and distance settings, so experiments cannot mix vectors.
- **Evaluation uses the same retrieval and answering code** as the Playground.

The design decisions and their trade-offs are recorded in [DEVELOPMENT.md](DEVELOPMENT.md).

## How it works

1. **Upload.** Files are checked, hashed to detect duplicates, and stored under a generated name.
2. **Extract.** Text is read page by page. Scanned pages are flagged, because there is no OCR.
3. **Clean.** Unicode, spacing and repeated headers or footers are normalised.
4. **Chunk.** You choose a strategy when you index the document.
5. **Embed.** A local model turns each chunk into a 384-number vector.
6. **Store.** Vectors go to ChromaDB; text, pages and positions go to SQLite.
7. **Ask.** A follow-up is first rewritten so that it stands alone.
8. **Retrieve.** Dense and BM25 search return 20 candidates each. RRF merges them, and a cross-encoder picks the best five.
9. **Build context.** Chunks become numbered sources, marked as untrusted text.
10. **Generate.** The LLM answers from those sources only, and must cite them.
11. **Check and show.** Unknown citations are removed. With no valid citation, the answer is withheld.
12. **Evaluate.** Run a dataset through several configurations and compare them.

Uploading and indexing are separate steps: a document becomes searchable once it is indexed.

## Chunking strategies

| | Fixed-size | Large | Semantic |
|---|---|---|---|
| **How** | Recursive split at paragraphs, lines, sentences, then words; at most 800 characters, up to 120 overlap | The same method; at most 2,500 characters, up to 300 overlap | Embeds neighbouring sentences and cuts at the largest 10% of meaning changes; 200 to 3,000 characters |
| **Advantages** | Precise, cheap, little context per question | Keeps surrounding text together | Follows topics |
| **Disadvantages** | Can separate related sentences | More tokens, vaguer citations | Extra embedding work, uneven sizes |
| **Suits** | Short facts | Explanations that need context | Long text with clear topic changes |

This matters because a chunk is the unit that is found, sent to the model and cited. "Fixed" is a maximum size, not an exact one.

## Evaluation and benchmarking

### Method

- **Ground truth** is an expected answer plus the *pages* that contain it. Chunk ids change with the strategy; pages do not.
- **Hit@5** asks whether one of the top five chunks touches a labelled page.
- **Answer in top 5** is stricter: the retrieved text must contain the exact evidence quote. It is calculated by scripts outside the app.
- **Comparisons are paired.** Intervals come from 2,000 bootstrap samples. If an interval includes zero, there is no clear difference.
- **Questions without ground truth are excluded**, never counted as zero.

### Results on a 25-page research paper

45 answerable questions, BGE-small embeddings, top 5. The paper belongs to third parties, so it is **not included**, and you cannot reproduce this table from the repository.

| Retrieval (fixed chunks) | Hit@5 | MRR@5 | Answer in top 5 |
|---|--:|--:|--:|
| Dense | 77.8% | 0.589 | 66.7% |
| BM25 | 75.6% | 0.639 | 68.9% |
| Hybrid | 84.4% | 0.694 | 75.6% |
| BM25 + reranking | 88.9% | 0.787 | 82.2% |
| Dense + reranking | 86.7% | 0.743 | 84.4% |
| **Hybrid + reranking (default)** | **91.1%** | **0.806** | **86.7%** |

| Chunking (hybrid + reranking) | Hit@5 | MRR@5 | Answer in top 5 | Text retrieved |
|---|--:|--:|--:|--:|
| Fixed | 91.1% | 0.806 | 86.7% | 3,150 chars |
| Semantic | 93.3% | 0.862 | 91.1% | 8,923 chars |
| Large | 97.8% | 0.814 | 91.1% | 10,706 chars |

**What this shows**
- **Reranking clearly helped**: +17.8 points on dense search (95% interval 7 to 29).
- **No chunking strategy clearly won.** Large minus fixed is +4.4 points, with an interval from −7 to +16, while using 3.4 times more text.
- **Known failures:** facts in table rows, and a few cases where the reranker pushed out the correct chunk.

### Results on the included sample

[`sample_data/`](sample_data/) has three fictional PDFs (17 pages) and 47 questions, 41 of them scorable. [Reproduce it](#reproduce-the-sample-benchmark) with one command and no API key.

| Configuration | Hit@1 | Hit@5 | MRR@5 | Answer in top 5 |
|---|--:|--:|--:|--:|
| BM25 | 73.2% | 92.7% | 0.816 | 87.8% |
| BM25 + reranking | 87.8% | 97.6% | 0.919 | 92.7% |
| Hybrid | 80.5% | 100% | 0.872 | 97.6% |
| Dense | 87.8% | 100% | 0.939 | 100% |
| Dense + reranking | 90.2% | 100% | 0.943 | 100% |
| Fixed, hybrid + reranking | 90.2% | 100% | 0.943 | 100% |
| Semantic, hybrid + reranking | 85.4% | 100% | 0.911 | 100% |
| Large, hybrid + reranking | 92.7% | 100% | 0.957 | 100% |

**This sample is easy.** The fixed index has only 21 chunks, so top 5 covers almost a quarter of it. Use it to check your installation and learn the interface, not to choose a configuration.

Both question sets were drafted with an AI assistant, with evidence quotes checked by script. **Answer quality, including faithfulness, has not been benchmarked.**

## Installation and setup

**Requirements**
- [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 for you)
- [Node.js](https://nodejs.org/) 20.19+ or 22.12+
- About 2 GB of free disk space, and internet access for the first run, which downloads the local models

**1. Clone and configure**

```bash
git clone https://github.com/Mahimngeete/rag-eval-pipeline.git
cd rag-eval-pipeline
cp .env.example .env
```

On Windows PowerShell, `cp` works too. Add a `GROQ_API_KEY` to `.env` if you want generated answers. Everything else runs without a key.

**2. Start the backend**

```bash
cd backend
uv sync
uv run uvicorn app.main:app
```

Interactive API docs: <http://localhost:8000/docs>

**3. Start the frontend** in a second terminal

```bash
cd frontend
npm ci
npm run dev
```

Open <http://localhost:5173>.

**4. Try it**
1. **Documents:** upload the PDFs from `sample_data/`.
2. Open a document and press **Index**.
3. **RAG Playground:** ask "Can I get my money back if I change my mind?". Without an LLM key, use **Retrieve only**.

### Database

There is nothing to install or create. On first start the backend creates a SQLite file, `data/ragbench.db`, and applies the Alembic migrations; later starts apply only new ones. Vectors, uploads and model files are also kept in `data/`.

To run migrations yourself, set `RAGBENCH_AUTO_MIGRATE=false` and use:

```bash
cd backend
uv run alembic upgrade head
```

To back up your work, stop the backend and copy `data/`. To start again with an empty database, stop the backend and move `data/` away, or point `RAGBENCH_DATA_DIR` at another folder.

### Reproduce the sample benchmark

With the backend running:

```bash
cd backend
uv run python ../sample_data/run_benchmark.py
```

It uploads and indexes the sample, runs eight experiments and prints the table. It takes several minutes on a CPU. The runs then appear under **Experiments** and **Analytics**. Small differences in the last digit are normal.

### Tests

```bash
cd backend
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

```bash
cd frontend
npm test
npm run lint
npm run build
```

The default tests use fake models and make no paid calls. Two groups are opt-in: `uv run pytest -m models` downloads and runs the real local models, and `uv run pytest -m live` calls Groq and Gemini with your keys.

### Docker

Not available yet. It is on the [roadmap](#future-improvements).

## Environment variables

All variables are optional and are read once, when the backend starts. [`.env.example`](.env.example) lists them with comments.

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | blank | Generated answers. [Get a key](https://console.groq.com/keys) |
| `GEMINI_API_KEY` | blank | Default LLM judge, Gemini models. [Get a key](https://aistudio.google.com/apikey) |
| `RAGBENCH_DATA_DIR` | `./data` | Database, vectors, uploads and model files |
| `RAGBENCH_CORS_ORIGINS` | `http://localhost:5173` | Allowed browser origins |
| `RAGBENCH_ALLOWED_HOSTS` | `localhost,127.0.0.1` | Host names the API answers to |
| `RAGBENCH_AUTO_MIGRATE` | `true` | Apply database migrations at startup |
| `RAGBENCH_MAX_UPLOAD_MB` | `25` | Upload limit per file |
| `RAGBENCH_EMBEDDING_DEVICE`, `RAGBENCH_RERANKER_DEVICE` | `cpu` | `cpu` or `cuda` (needs a CUDA build of PyTorch) |
| `RAGBENCH_MAX_RETRIES`, `RAGBENCH_REQUEST_TIMEOUT_S` | `5`, `60` | Provider calls |
| `RAGBENCH_LOG_LEVEL`, `RAGBENCH_LOG_JSON` | `INFO`, `false` | Logging |

Keys stay on the server and are never sent to the browser.

**Pipeline configuration** is separate from the environment:

| File | Contents |
|---|---|
| [`configs/models.yaml`](configs/models.yaml) | Embedding, LLM and reranker models offered in the interface, and the defaults |
| [`configs/presets.yaml`](configs/presets.yaml) | Default chunking, retrieval, generation and evaluation settings |
| [`configs/pricing.yaml`](configs/pricing.yaml) | Optional token prices, used for cost estimates |

Changes made on the **Settings** page are stored in the database and override these files; **Reset** returns to the file values. If the backend runs on another address, set `VITE_BACKEND_URL` before `npm run dev` (default `http://localhost:8000`) and add its host name to `RAGBENCH_ALLOWED_HOSTS`.

## API documentation

Swagger UI is at <http://localhost:8000/docs> when the backend is running. All paths start with `/api`.

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/documents/upload` | Upload files; one result per file |
| `GET` | `/documents` | List documents with processing and indexing status |
| `POST` | `/documents/{id}/index` | Index with a chosen configuration |
| `POST` | `/chunks/{id}/preview` | Preview chunks without saving |
| `POST` | `/retrieval/search` | Search only, with every score |
| `POST` | `/rag/answer` | Answer one question, with citations and trace |
| `POST` | `/chat/sessions/{id}/messages` | Ask within a stored conversation |
| `POST` | `/datasets/{id}/import` | Import questions from CSV or JSON |
| `POST` | `/experiments` | Create an immutable experiment |
| `POST` | `/experiments/{id}/runs` | Start a run in the background |
| `POST` | `/compare` | Paired comparison of 2 to 8 runs |
| `GET` | `/health` | Database, vector store and key status |

<details>
<summary><strong>Example: ask a question</strong></summary>

```bash
curl -X POST http://localhost:8000/api/rag/answer \
  -H "Content-Type: application/json" \
  -d '{"index_id": "<index id from GET /api/indexes>", "question": "Who pays for sending it back?"}'
```

Shortened response:

```json
{
  "status": "grounded",
  "answer": "You pay for the return shipment unless the product was faulty ... [1]",
  "citations": {
    "valid": [{"n": 1, "filename": "support-warranty-policy.pdf", "page_label": "pp. 2–3"}],
    "invalid": []
  },
  "timings_ms": {"retrieval": 808, "generation": 297}
}
```

`status` is `grounded`, `insufficient_context` or `ungrounded`. Errors always look like `{"error": {"code", "message", "details", "request_id"}}`.

</details>

## Project structure

```text
├── backend/
│   ├── app/
│   │   ├── main.py           # App factory, startup, middleware
│   │   ├── api/routes/       # HTTP endpoints
│   │   ├── core/             # Settings, errors, retries, rate limits, logging
│   │   ├── db/               # SQLAlchemy models and sessions
│   │   ├── schemas/          # Request and response models
│   │   └── services/         # ingestion, chunking, embeddings, indexing, vectorstore,
│   │                         # retrieval, rag, generation, evaluation, experiments, jobs
│   ├── alembic/              # Database migrations
│   ├── tests/                # Unit and integration tests; opt-in live tests
│   └── pyproject.toml        # Dependencies, locked in uv.lock
├── frontend/
│   └── src/                  # api, components, context, hooks, lib, pages
├── configs/                  # models.yaml, presets.yaml, pricing.yaml
├── sample_data/              # Fictional PDFs, questions and benchmark script
├── screenshots/
├── DEVELOPMENT.md            # Decisions, history and known issues
├── .env.example
└── LICENSE
```

Runtime files go to `data/`, which Git ignores.

## Screenshots

<details open>
<summary><strong>Dashboard and documents</strong></summary>

| | |
|---|---|
| ![Overview](screenshots/overview.png)<br>**Overview:** latest results and system health | ![Documents](screenshots/documents.png)<br>**Documents:** upload, processing and index status |
| ![Document detail](screenshots/document-detail.png)<br>**Document detail:** extracted text, cleaned or raw | ![Settings](screenshots/settings.png)<br>**Settings:** whether each model is configured, reachable and verified |

</details>

<details open>
<summary><strong>Question answering</strong></summary>

| | |
|---|---|
| ![Retrieved sources](screenshots/playground-sources.png)<br>**Sources:** the exact text given to the model | ![Retrieved chunks](screenshots/playground-retrieved-chunks.png)<br>**Candidates:** scores and ranks from each retriever |
| ![Refusal](screenshots/playground-refusal.png)<br>**Refusal:** the documents contain no price, so it says so | |

</details>

<details open>
<summary><strong>Evaluation</strong></summary>

| | |
|---|---|
| ![Dataset](screenshots/evaluation-dataset.png)<br>**Dataset:** questions, expected answers and evidence pages | ![Experiments](screenshots/experiments.png)<br>**Experiments:** frozen configurations and their runs |
| ![Run analysis](screenshots/run-analysis.png)<br>**Run analysis:** metrics with intervals and sample sizes | |

</details>

## Troubleshooting

| Problem | What to do |
|---|---|
| The interface shows **offline** | Start the backend, and check that <http://localhost:8000/api/health> answers |
| `Invalid host header` (HTTP 400) | You opened the API under another name. Add it to `RAGBENCH_ALLOWED_HOSTS` and restart |
| The backend stops with a validation error | A value in `.env` is out of range; the message names the setting |
| A key in `.env` is ignored | `.env` must be in the repository root. Restart the backend after changing it |
| A document does not appear in the Playground | Uploading does not index. Open the document and press **Index** |
| A PDF has empty pages | The pages are scanned images. There is no OCR |
| The first indexing or question is slow | The local models are downloaded and loaded on first use |
| `cuda` is reported as unavailable | The locked PyTorch build is CPU-only. Set the device to `cpu` |

Each error message includes a request id that you can find in the backend log.

## Limitations

- **Local, single-user tool.** There is no login or user separation. Do not expose it to a network. The API refuses unknown host names, but another website open in your browser could still send it a simple request, such as an upload, without being able to read the reply.
- **Small benchmarks.** One paper and one small sample cannot show how a configuration does on your documents.
- **Answer quality is unmeasured.** The judge metrics have not been run with a real model.
- **Tables become plain text** and are harder to retrieve. There is no OCR.
- **English first.** The default embedding model, stop words and sentence splitter target English.
- **512-token limit.** The default embedding model ignores text beyond it, which can affect long semantic chunks.
- **CPU speed.** On the development laptop, retrieval with reranking took about 0.3 to 4 seconds per question, depending on chunk size and load.
- **One process.** Jobs, rate limits and caches live in memory, so several server copies are not supported.
- **External LLMs.** With Groq or Gemini, your question and the retrieved text leave your machine.

## Future improvements

Not implemented yet, roughly in priority order:

1. Validate the LLM judge against human ratings, then benchmark answers
2. Table-aware chunking
3. Larger and more varied evaluation datasets
4. Better use of reranking scores, which sometimes drop a correct chunk
5. Docker and continuous integration
6. Authentication and separate users
7. Multi-query and parent-child retrieval
8. OCR, streaming answers, metrics and monitoring
9. A server database and job queue for multi-user deployment

Hybrid retrieval and reranking are already implemented.

## Contributing

Issues and pull requests are welcome.

1. Fork the repository and create a branch.
2. Make a focused change, with tests.
3. Run the [tests](#tests).
4. Open a pull request that explains what changed and why.

Never commit API keys or private documents. If a change affects retrieval quality, include before and after results.

## License

Licensed under the [GNU Affero General Public License v3.0](LICENSE). It fits this project because it depends on [PyMuPDF](https://pymupdf.readthedocs.io/), which is available under the AGPL or a commercial license.

## Author

**[Mahimngeete](https://github.com/Mahimngeete)**

Developed with the help of an AI coding assistant (Claude Code).
