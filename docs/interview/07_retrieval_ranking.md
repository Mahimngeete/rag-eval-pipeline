# Module 7: retrieval and ranking

## Learn it

### 7.A Two ways to search

- **Dense:** compares meanings, using vectors.
- **Sparse:** compares words. Ours is **BM25**.

**Analogy.** Dense is a helpful librarian who understands what you mean. BM25 is the index at the back
of a book: it needs the exact word, but then it is precise.

| Query | Dense | BM25 |
|---|---|---|
| "Can I get my money back?" (document says "refund") | finds it, 0.70 | finds nothing |
| Error code "E-4471" | may confuse it with similar codes | exact match |

### 7.B BM25 without fear

A chunk scores higher when:
1. it contains the query words (**term frequency**, with less benefit from each repeat),
2. those words are **rare** in the collection (**inverse document frequency**),
3. it isn't long just because it contains everything (**length normalisation**).

```python
norm = self.k1 * (1 - self.b + self.b * self._len[i] / (self.avgdl or 1))
...
score += self._idf[t] * f * (self.k1 + 1) / (f + norm)
```

`k1 = 1.2` controls how quickly repeats stop helping. `b = 0.75` controls how much long chunks are
penalised.

Real output: the query "refund within 30 days" became `['refund', 'within', '30', 'day']` ("days" was
reduced to "day"). The best sentence scored 2.24, and a sentence matching three of the four words scored 1.32.

### 7.C RRF: joining two lists

Dense scores run up to 1. BM25 scores can be any positive number. Adding them is meaningless. So
**Reciprocal Rank Fusion** uses only *positions*: each list gives `1 / (60 + rank)`.

Dense order A, B, C. BM25 order C, A, D. Real output of our `rrf()`:

| Chunk | Dense | BM25 | Calculation | Score |
|---|---|---|---|---|
| A | 1 | 2 | 1/61 + 1/62 | **0.03252** |
| C | 3 | 1 | 1/63 + 1/61 | 0.03227 |
| B | 2 | none | 1/62 | 0.01613 |
| D | none | 3 | 1/63 | 0.01587 |

Chunks found by *both* rise to the top.

### 7.D Reranking, with a real case from your benchmark

Question q08: "How big is the complete HaGRID dataset?" (fixed chunks)

| Chunk (page 6) | Dense rank | BM25 rank | Fused rank | After reranking |
|---|---|---|---|---|
| "The availability of large-scale benchmark datasets…", with the answer, 550,000 images | 6 | 10 | **7** | **1** |
| "2.5 HaGRID Dataset Studies", just a heading | 1 | 3 | **1** | 2 |

With top K = 5 and no reranking, the chunk with the answer is left out. The heading matched the words
of the question well but contains no answer. The cross-encoder read the question and the text together
and corrected the order. **This is your best interview example. Learn it.**

It also shows a weakness in page-level Hit@K: the heading is on the labelled page, so Hit@5 says 1.0
without reranking, even though the answer wasn't retrieved.

### 7.E Precision and recall

- **Precision:** of what I returned, how much was relevant?
- **Recall:** of everything relevant, how much did I return?

Raising K usually raises recall and lowers precision.

---

### 7.F Your own live example

These four answers are stored in your database (GPT-OSS 120B, hybrid search with the default settings):

| Question | Result | Retrieval | LLM |
|---|---|---|---|
| "b" | refused | 16.9 s | 0.8 s |
| "What is literature review" | grounded, pp. 4–5 and 3–4 | 25.8 s | 1.4 s |
| "what is positional encoding?" | refused | 3.5 s | 0.5 s |
| "what is transformer architecture?" | grounded, pp. 5–6 and 12–14 | 3.2 s | 0.5 s |

- **Retrieval, not the LLM, is the slow part.** The two slow ones probably include loading the models for
  the first time; I inferred that from the times.
- The last question also used **query rewriting** (0.6 s), because the chat already had history.
- Four questions show that the pipeline *works*. They don't show how *good* it is.

---

## Question bank

### 7.1 Describe your retrieval pipeline.
- **Say:** "The question goes to dense and BM25 search, 20 candidates each. RRF merges them by rank. A cross-encoder rescores the best 20, and the top five go to the LLM."
- **Detail:** All in `retrieve()` in `retrieval/service.py`. The settings are in `RetrievalConfig`, with defaults in `configs/presets.yaml`.
- **Example:** In the Inspector, each chunk shows its dense, BM25, fused and rerank positions.
- **Follow-up:** *"Why 20 and then 5?"* 20 is wide enough to catch the right chunk while staying cheap to rerank. Five keeps the prompt focused. They are starting values, not tuned ones.

### 7.2 How do you choose top K?
- **Say:** "It balances evidence against noise, cost and the context limit. I start with 5 and measure."
- **Detail:** K also interacts with chunk size: five large chunks hold over three times more text than five fixed chunks here.
- **Example:** Raising fixed from top 5 to top 16 increased answer-in-text only from 86.7% to 88.9%.
- **Follow-up:** *"What does that tell you?"* More chunks hardly help there. For 4 of the 6 questions fixed chunking missed, the answer chunk wasn't among the 20 candidates at all.

### 7.3 What is a similarity threshold?
- **Say:** "A minimum score for dense results. It can remove irrelevant chunks so the system refuses earlier. Mine is available but off by default."
- **Detail:** It applies to cosine similarity in dense and hybrid mode. BM25-only search ignores it.
- **Example:** The unrelated sentence in my test still scored 0.49, so a threshold of 0.3 would remove nothing.
- **Follow-up:** *"How would you set it?"* Compare score distributions for answerable and unanswerable questions, and choose a point that balances wrong refusals and wrong answers.

### 7.4 Explain BM25.
- **Say:** "It ranks text by query words, giving more weight to rare words, less to repeated ones, and correcting for length."
- **Detail:** I use the Lucene-style IDF, which is always positive, with k1 1.2 and b 0.75. Stop words are removed and simple plurals are reduced.
- **Example:** In my paper "Swin" says more than "model", because it appears in fewer chunks.
- **Follow-up:** *"Why write it yourself?"* It is about 60 lines, adds no dependency, and every score can be explained in the UI. DEVELOPMENT.md records that reason.

### 7.5 Dense or sparse: which is better?
- **Say:** "Neither always. Dense handles paraphrases; sparse handles exact terms. In my benchmark they were about equal alone, 66.7% and 68.9%, but failed on different questions."
- **Detail:** Compared question by question, BM25 won 7 and dense won 6.
- **Example:** Only dense handles "money back" for "refund".
- **Follow-up:** *"What does failing differently mean?"* Combining them can help. Hybrid reached 75.6%, although that gain wasn't statistically clear with 45 questions.

### 7.6 Why RRF and not a weighted sum of scores?
- **Say:** "Dense and BM25 scores have different scales, so adding them needs normalisation, which is sensitive to extreme values. RRF uses only ranks."
- **Detail:** k = 60 is the value from the original paper by Cormack and others. It softens the advantage of rank 1. We also support a weight for each list.
- **Example:** BM25 scores of 3.4 and 2.5 matter to RRF only as positions.
- **Follow-up:** *"What do you lose?"* The margin. A huge lead and a tiny lead count the same.

### 7.7 What is a reranker, and did it help?
- **Say:** "It's a cross-encoder that reads the question and a chunk together and gives a relevance score. It was the clearest improvement I measured."
- **Detail:** It added 17.8 points to dense (interval 7 to 29) and 13.3 to BM25 (4 to 24), with no question made worse in either case.
- **Example:** For the dataset-size question it moved the answer chunk from 7th to 1st.
- **Follow-up:** *"What about hybrid?"* It added 11 points, but the interval reached zero, so I call it likely, not proven.

### 7.8 What does reranking cost?
- **Say:** "Extra time, because the model runs on every candidate. On my CPU it is the slowest part of retrieval."
- **Detail:** With fixed chunks, median retrieval was about 1.3 to 1.4 seconds with reranking and 6 to 18 milliseconds without. Larger chunks took about 3.4 seconds. Two runs were executing at once, so treat these as rough.
- **Example:** 20 candidates means 20 question-chunk pairs.
- **Follow-up:** *"How would you speed it up?"* Fewer candidates, a GPU, an ONNX or quantised model, or skipping it when the first result is clearly ahead.

### 7.9 Can a reranker rescue a chunk that retrieval missed?
- **Say:** "No. It only reorders candidates. If the right chunk isn't in the first 20, it is lost."
- **Detail:** That is why recall matters in the first stage and precision in the second.
- **Example:** With fixed chunks, 4 of 6 misses never had the answer chunk among the candidates. "What do the authors plan next?" is one.
- **Follow-up:** *"How would you find out which stage failed?"* Look for the chunk in the trace's candidate list. If it's there, ranking failed. If not, first-stage retrieval failed.

### 7.9b Can a reranker make things worse?
- **Say:** "Yes, and I have a case. For 'What hardware were the experiments run on?', the correct table chunk was first after fusion, and the reranker moved it to sixth, just outside the top five."
- **Detail:** The model was trained on web passages (MS MARCO). Prose seems to suit it better than a dense table of numbers; that explanation is my guess, the rank change is measured. With large chunks, all four misses had the answer among the candidates but reranked below fifth.
- **Example:** Overall the reranker still gained more than it lost. On hybrid search it won 6 questions and lost 1.
- **Follow-up:** *"What would you try?"* Combine the rerank and fused ranks and don't let the reranker decide alone, keep 6 or 7 chunks, rewrite table rows as sentences, or test a stronger reranker.

### 7.10 What are precision@K and recall@K?
- **Say:** "Precision@5 is the share of my five results that are relevant. Recall@5 is the share of all relevant chunks that are in those five."
- **Detail:** The denominators differ: K for precision, and R, all relevant chunks, for recall.
- **Example:** 10 relevant chunks exist and 4 are in the top 5: precision 0.8, recall 0.4.
- **Follow-up:** *"Can recall@5 be 1 there?"* No. With 10 relevant chunks the maximum is 0.5. That is why mine looks low for small chunks.

### 7.11 What are MRR and NDCG?
- **Say:** "MRR looks at how high the first relevant result is. NDCG looks at the whole order and allows degrees of relevance."
- **Detail:** First relevant at rank 1, 2 or 4 gives 1, 0.5 or 0.25; MRR is the average. NDCG divides by the best possible order, so 1.0 is perfect.
- **Example:** My default setup had MRR@5 of 0.806.
- **Follow-up:** *"Which matters for RAG?"* Hit and recall first, since the model reads all five chunks. Order matters more when the context is short or chunks are dropped.

### 7.12 What is context relevance?
- **Say:** "Whether the retrieved text is useful for this question. I measure it in two ways: with page labels, and with an LLM judge's context precision and recall."
- **Detail:** Labels are repeatable and free. The judge sees meaning but costs calls and can be wrong.
- **Example:** The heading "HaGRID Dataset Studies" is on the right page but doesn't help.
- **Follow-up:** *"Have you run the judge?"* Not with a real model. It is tested only with fakes.

### 7.13 How would you improve retrieval next?
- **Say:** "Start from the failures, stage by stage. Where the answer never became a candidate, improve chunks and queries. Where the reranker pushed it out, improve reranking. Table rows appear in both groups, so I'd turn those into sentences first."
- **Detail:** Change one thing at a time and re-run the same 45 questions, so each effect is visible.
- **Example:** "Batch Size 32 32" becomes "Hyperparameters: ResNet-50 batch size 32; Swin batch size 32".
- **Follow-up:** *"Isn't there a danger of tuning to those 45 questions?"* Yes. I'd keep a separate test set that I don't look at while tuning.
