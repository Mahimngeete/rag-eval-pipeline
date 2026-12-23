# RAGBench interview guide

Everything here was written from the project's code. Where the code and an older description disagreed, the
code won.

| # | File | Questions |
|---|---|---|
| 0 | [Audit and architecture](00_audit_and_architecture.md): what is true, diagrams, corrections | |
| 1 | [Project overview](01_project_overview.md) | 9 |
| 2 | [Python and backend](02_python_backend.md) | 14 |
| 3 | [RAG fundamentals](03_rag_fundamentals.md) | 12 |
| 4 | [Documents and chunking](04_documents_chunking.md) | 13 |
| 5 | [Embeddings](05_embeddings.md) | 12 |
| 6 | [Vector databases](06_vector_databases.md) | 12 |
| 7 | [Retrieval and ranking](07_retrieval_ranking.md) | 14 |
| 8 | [LLM integration](08_llm_integration.md) | 13 |
| 9 | [Evaluation](09_evaluation.md) | 14 |
| 10 | [Frontend](10_frontend.md) | 13 |
| 11 | [Deployment and production](11_deployment_production.md) | 12 |
| 12 | [Advanced RAG](12_advanced_rag.md) | 13 |
| 13 | [Your own code](13_code_questions.md) | 14 |
| 14 | [Difficult cross-questions](14_cross_questions.md) | 16 |
| 15 | [API, functions, execution traces](15_api_functions_traces.md) | |
| 16 | [Challenges and design decisions](16_challenges_decisions.md) | |
| 17 | [Presentation and limitations](17_presentation_limitations.md) | |
| | **Total** | **181** |

The benchmark: [results](../benchmark/RESULTS.md).

## Suggested order
1. **Know the project:** 0, 1, 17 (Part A), 16 (Part A).
2. **Know the core:** 3, 4, 5, 6, 7, 9. This is where most RAG questions come from.
3. **Know the engineering:** 2, 8, 10, 11, 15.
4. **Practise under pressure:** 13, 14, 12.

If you have one day only: 1, 7, 9, 14 and the 17 ready answers.

## Ten facts to know by heart
1. Upload and indexing are **separate** steps.
2. "Fixed" chunking means a **maximum** of 800 characters, split recursively. Large is 2,500.
3. BGE small: **384** numbers per text, reads **512** tokens, runs locally.
4. Chroma stores vectors. **SQLite stores the text** and is the source of truth.
5. Retrieval: dense 20 + BM25 20 → RRF → rerank 20 → top 5.
6. No valid citation means the answer is **withheld**.
7. The default LLM is `openai/gpt-oss-120b` on Groq.
8. The metrics are the project's own, **not RAGAS**.
9. Default 86.7% against dense 66.7%, on **45 questions from one PDF**, retrieval only.
10. **No Docker, no login, no streaming, no judged answers** yet. Live chat with Groq does work (four stored answers).
