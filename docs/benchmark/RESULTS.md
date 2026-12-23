# Retrieval benchmark: results

Run on 2026-12-23 through the RAGBench API, using local models only. No LLM was called.
The dataset, experiments and runs are in the app (Evaluation, Experiments and Analytics pages).

## Setup

| Item | Value |
|---|---|
| Document | `Final_hagrid_gesture.pdf`, 25 pages, the only document searched |
| Questions | 55: **45 answerable (scored)**, 5 out of scope, 5 with insufficient evidence |
| Labels | 76 page labels, each backed by a quote checked against the page text |
| Embeddings | BAAI/bge-small-en-v1.5, cosine |
| Default retrieval | Dense + BM25, RRF (k = 60), cross-encoder reranking, top 5 |

The 10 unanswerable questions cannot be scored on retrieval. They are for testing refusals later.
Questions and labels were fixed before the first run.

## Two ways to score

- **Page Hit@5** (the app's metric): one of the top 5 chunks *touches* a labelled page.
- **Answer-in-text@5** (stricter, `score_runs.py`): one of the top 5 chunks *contains the quote that
  answers the question*. Large chunks touch more pages, so the first metric favours them.

## 1. Chunking strategies (hybrid + reranking, top 5)

| Strategy | Text retrieved | Page Hit@1 | Page Hit@5 | MRR@5 | Evidence recall@5 | **Answer-in-text@5** | 95% interval |
|---|---|---|---|---|---|---|---|
| Fixed (800/120) | 3,150 chars | 71.1% | 91.1% | 0.806 | 84.3% | **86.7%** (39/45) | 76–96% |
| Semantic (90th percentile) | 8,923 chars | 82.2% | 93.3% | 0.862 | 90.1% | **91.1%** (41/45) | 82–98% |
| Large (2500/300) | 10,706 chars | 71.1% | 97.8% | 0.814 | 95.1% | **91.1%** (41/45) | 82–98% |

**No strategy clearly wins at finding the answer.** Paired differences in answer-in-text:

| Comparison | Difference | 95% interval | Questions won / lost |
|---|---|---|---|
| Semantic minus fixed | +4.4 points | −4 to +13 | 3 / 1 |
| Large minus fixed | +4.4 points | −7 to +16 | 4 / 2 |
| Semantic minus large | 0.0 points | −13 to +11 | 4 / 4 |

Large does have clearly higher evidence recall than fixed (+10.9 points, 3 to 20), but it also
retrieves 3.4 times more text.

**With a similar amount of text**, the gap shrinks: fixed at top 16 (9,457 chars) finds 88.9%,
semantic at top 5 (8,923) 91.1%, large at top 5 (10,706) 91.1%. A planned semantic top-7 run
is not a fair match: the reranker preferred long chunks, so it returned 12,403 characters.

Do not compare Recall@5 across strategies (27% / 51% / 60%). It divides by the number of relevant
*chunks*, and small chunks create many more of them.

## 2. Retrieval methods (fixed chunks, top 5)

| Method | Page Hit@5 | MRR@5 | **Answer-in-text@5** | Against the default |
|---|---|---|---|---|
| Dense only | 77.8% | 0.589 | **66.7%** | −20.0 points (−33 to −9), clear |
| BM25 only | 75.6% | 0.639 | **68.9%** | −17.8 points (−31 to −7), clear |
| Hybrid | 84.4% | 0.694 | **75.6%** | −11.1 points (−22 to 0), borderline |
| BM25 + reranking | 88.9% | 0.787 | **82.2%** | −4.4 points (−16 to +7), not clear |
| Dense + reranking | 86.7% | 0.743 | **84.4%** | −2.2 points (−11 to +7), not clear |
| **Hybrid + reranking (default)** | 91.1% | 0.806 | **86.7%** | baseline |

**Reranking is the clearest improvement.** It added 17.8 points to dense (7 to 29; 8 questions won, 0 lost) and
13.3 to BM25 (4 to 24; 6 won, 0 lost). Once reranking is on, hybrid is not clearly better than
dense alone.

## 3. What failed

The saved trace shows where each answer was lost. "Fused" is the rank after RRF, "reranked" the rank
after the cross-encoder. Only the top 5 are kept.

| Strategy | Question | What happened to the answer chunk |
|---|---|---|
| Fixed | Epochs; validation images augmented?; future plans; model for weak devices | Never among the 20 candidates |
| Fixed | Batch size | Fused 19, reranked 19 |
| Fixed | **Hardware** | **Fused 1, reranked 6: the reranker removed it** |
| Semantic | Future plans | Never among the candidates |
| Semantic | Batch size; epochs | Fused 20 and 19, reranked 8 and 12 |
| Semantic | **Stages of the framework** | **Fused 5, reranked 13** |
| Large | **Hardware; weaknesses of the study** | **Fused 2 and 5, both reranked 6** |
| Large | Weak devices; benefits of pretrained weights | Fused 18 and 9, reranked 11 and 12 |

So there are two different problems:

1. **First-stage misses**, 4 of 6 for fixed chunks. Reranking cannot help here.
2. **Reranker mistakes.** In four cases it pushed out an answer that fusion had in the top 5. It still
   helped more than it hurt overall.

Batch size, epochs and hardware are all rows in one table (page 15), so writing table rows as
sentences is a sensible next experiment.

## Limits: say these if asked

1. **One 25-page paper and 45 questions.** This does not show how the system does on other documents.
2. **An AI assistant wrote the questions and labels.** The quotes were checked by script, but a
   person should review them. Until you have, say so.
3. **Retrieval only.** Nothing here measures faithfulness, answer correctness or refusals.
4. Several comparisons were made without correcting for that, so treat borderline ones as unproven.
5. Two runs executed at a time, so recorded latencies are rough. With fixed chunks, median retrieval
   was about 1.3 to 1.4 s with reranking and 6 to 18 ms without.

## Repeat it

`build_dataset.py` rebuilds and checks `questions.json`. `score_runs.py` prints these tables from
the app database.

```powershell
backend/.venv/Scripts/python.exe docs/benchmark/score_runs.py
```
