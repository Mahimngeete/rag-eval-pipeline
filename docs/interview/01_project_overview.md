# Module 1: understanding and presenting the project

By the end you should be able to explain what RAGBench does, why it exists and what happens when
someone uses it, and answer the first ten minutes of an interview honestly.

---

## 1. The ideas, from zero

### 1.1 What an LLM is, and why it makes things up

**Simple version.** A Large Language Model (LLM) is a program that predicts the next small piece
of text, called a *token*, again and again. ChatGPT, Llama and Gemini are built on LLMs.

**Analogy.** Think of a well-read student in a closed-book exam who is never allowed to leave a
blank. Usually the answer is right. When the student does not know, they write something that
*sounds* right.

**Technically.** Training adjusts billions of numbers so that likely text gets a high
probability. Nothing in that process checks facts. The model has no built-in step that says "I
never saw this". A confident, false answer is called a **hallucination**.

A plain LLM has three limits that matter here:

1. It never saw your private documents.
2. Its knowledge stops at its training date.
3. It cannot reliably show where an answer came from.

**Common misconception:** "Temperature 0 stops hallucination." It only makes the output more
repeatable. The model can repeat the same wrong answer every time.

### 1.2 What RAG is

**RAG** means Retrieval-Augmented Generation: *find the relevant text first, then let the LLM
answer using that text.*

**Analogy.** The exam becomes open-book. Better still, a librarian hands the student the five
most relevant paragraphs, and the student must write the paragraph number after every claim.

**The two phases:**

- **Preparation, once per document:** extract the text, cut it into pieces (*chunks*), turn each
  piece into a list of numbers that represents its meaning (an *embedding*), and store them.
- **Question time, every question:** find the best chunks, put them in the prompt, and generate.

**In our code**, question time is one function, `run_rag()` in
`backend/app/services/rag/pipeline.py`. Its own first line describes it:

```python
"""The RAG pipeline: rewrite -> retrieve -> (rerank) -> context -> generate -> validate.
```

These are the rules we give the model, from `rag/prompts.py`:

```text
1. Use only facts stated in the sources. Do not use outside knowledge and do not guess.
2. Support every factual statement with citations of the source numbers in square brackets
3. If the sources do not contain enough information to answer the question, set
   "insufficient_context" to true ...
```

A prompt is only a request, so the code also **checks** the result:

```python
elif not check.valid:
    status = "ungrounded"
```

If the answer cites no real source, the user does not see it. They see a refusal instead.

**Common misconception:** "RAG removes hallucination." It reduces it. The model can still
misread a source, or cite a real source that does not support the sentence. That is why
evaluation exists.

### 1.3 The problem RAGBench solves

Building a RAG demo is easy. Knowing whether it is *good* is hard, because every stage has
choices:

- chunk size 800 or 2,500 characters?
- meaning search, keyword search, or both?
- rerank or not? Which embedding model? Which LLM?

Most people pick by trying three questions and trusting their feeling. **RAGBench replaces the
feeling with measurement**: same questions, same documents, change one setting, compare.

**Analogy.** A normal RAG app is a car. RAGBench is the test track with a stopwatch.

### 1.4 Five things people mix up

Example: a company has a 25-page HR policy PDF.

| System | What it does | Example |
|---|---|---|
| Normal chatbot | Answers from training only | "Most companies give about 20 days of leave." Generic, maybe wrong for you |
| Document chatbot | Puts the document text in the prompt | Works for one short file; costly or impossible for hundreds |
| RAG application | Finds relevant chunks, then answers | "24 days [1]", with the file and page |
| RAG evaluation pipeline | Scores one RAG setup against known answers | "The right page was in the top 5 for 18 of 20 questions" |
| RAG benchmarking platform | Runs many setups on the same test and compares them fairly | "Hybrid beats keyword-only by this much, and here is the uncertainty" |

RAGBench covers the last three. (The numbers in this table are invented examples, not results.)

---

## 2. What a user actually does

| Step | On screen | In the code |
|---|---|---|
| 1. Open the app | Overview: totals, health, recent runs | `GET /api/overview` |
| 2. Upload a file | PDF, DOCX, TXT or MD; up to 25 MB each, 20 at a time | `upload_documents()` then `register_upload()` |
| 3. Processing | Status goes from processing to processed | `process_document()` in a background thread |
| 4. Preview chunks (optional) | Chunk Explorer compares three strategies side by side | `POST /api/chunks/{id}/preview`; **nothing is saved** |
| 5. **Index the document** | Choose chunking, embedding model and distance; click *Index document* | `index_document()` then `run_index_job()` |
| 6. Ask | Playground: question, answer, citations, every score | `send_message()` then `run_rag()` |
| 7. Create a dataset | Write questions, expected answers and relevant pages, or import CSV/JSON | `datasets.py` |
| 8. Create and run an experiment | Settings are frozen; progress is shown | `create_experiment()`, `execute_run()` |
| 9. Compare runs | Charts, differences and failing questions | `compare_runs()` |
| 10. Decide | Pick the setup that suits your needs | a human decision |

**Two corrections to the workflow you described:**

- Chunking and indexing are **not automatic** after upload. Step 5 is a deliberate choice,
  because the whole point is to index the same document in different ways. This is also what
  caused the "no indexed documents" confusion.
- The app does **not** write the test questions. A person provides them, so the ground truth is
  not invented by an LLM.

**What does the user receive?** From the Playground: an answer with file and page citations, or
an honest refusal. From an evaluation: metrics with sample size and uncertainty, a list of
failures by cause, and CSV or PNG exports.

**How would an organisation use it before launch?** Collect real questions from the support
team, label the correct pages, add questions the system *should refuse*, run the candidate
setups, then check accuracy, wrong refusals, latency and token use.

---

## 3. Your presentation

### 30 seconds

> "RAGBench is a platform for building and testing Retrieval-Augmented Generation pipelines. You
> upload documents, index them with different chunking and embedding settings, and ask questions
> that are answered with page-level citations. The main part is evaluation: it runs the same
> labelled questions through different configurations and compares retrieval quality,
> faithfulness and refusals. So you choose a RAG setup using evidence instead of guessing. It
> uses FastAPI, ChromaDB, SQLite and React, with Groq for generation."

### 2 minutes

> "Teams can build a RAG demo in a day, but they often can't say whether it's good, or whether
> changing the chunk size made it better. RAGBench is built for that.
>
> There are three parts. First, ingestion: a PDF is validated, extracted page by page and cleaned,
> and every chunk remembers which pages it came from. You can chunk it three ways: fixed-size,
> large, or semantic, which cuts where the meaning changes.
>
> Second, the RAG pipeline. By default it combines meaning-based search with BM25 keyword search
> using reciprocal rank fusion, then a cross-encoder reranks the candidates, and the top five
> go to the LLM. The answer must cite its sources. The code validates the citations, and if none
> is valid, the answer is withheld.
>
> Third, evaluation. You create a dataset with questions, expected answers and the relevant
> pages. I label pages, not chunks, because chunks change with each strategy and pages don't, so
> the comparison is fair. It calculates metrics like Hit@K, recall and MRR, and an LLM judge
> scores things like faithfulness. Comparisons use the same questions, show a confidence interval,
> and warn you if more than one setting changed.
>
> It has about 400 automated tests. In a 45-question retrieval benchmark on one paper,
> the default pipeline found the answer text in the top five for 87% of questions, against 67% for
> dense search alone. The honest limits: it's a single-user local app, that is one document, and I
> haven't measured answer quality yet."

### For a non-technical interviewer

> "Imagine asking questions to your company's documents and getting answers with the page number.
> There are many ways to build that, and some give wrong answers. My project is like a test lab:
> it gives every version the same exam and shows which one scores better, and where it fails."

### Your contribution: be honest

You told me the project was built with my help, and every commit carries a
`Co-Authored-By: Claude` line. An interviewer can see that on GitHub, so do not say "I wrote all of
this alone". Fill in the brackets only with things that are true:

> "I built it with an AI coding assistant. I set the goals and the requirements, [made or
> approved decisions such as ___], and tested it. I found the bug where uploaded documents did
> not appear in the Playground by [using it myself]. I then studied the code so that I can
> explain and change it. Ask me about any part."

This is a strong answer **only if the last sentence is true**. That is what the next modules
are for.

---

## 4. Interview questions

### Q1. What problem does your project solve?

**Answer.** "It helps you choose a RAG configuration using measurements. RAG has many settings,
and they interact. RAGBench runs the same labelled questions through each setup and compares them."

**Technical detail.** An experiment stores the full configuration, the document hashes and a copy
of the questions, then hashes everything (`create_experiment` in `experiments/service.py`). The
same setup returns the existing experiment. Any change creates a new one.

**Example.** Create two indexes of one PDF, fixed and large. Run the same dataset on both. Only
chunking changes, so a difference can be attributed to chunking.

**Follow-up: "What if two settings change at once?"** "The comparison is marked *confounded*.
`config_diff()` groups the differences into factors, and warns when more than one affects the system."

### Q2. How is this different from ChatGPT?

**Answer.** "ChatGPT is a general assistant. RAGBench answers only from the documents you index,
shows the page, refuses when evidence is missing, and measures how well a setup performs."

**Technical detail.** If retrieval finds nothing, the LLM is not called at all. If the answer has
no valid citation, its status is `ungrounded` and it is withheld.

**Example.** Ask an HR-policy index "Who won the World Cup?". The expected result is
`insufficient_context`.

**Follow-up: "ChatGPT can read uploaded files too."** "Yes, and for reading one file it's simpler.
But you can't choose its chunking or retrieval, see its retrieval scores, or run a repeatable
benchmark on it."

### Q3. What happens when a user uploads a PDF?

**Answer.** "The API validates the content, checks for duplicates by hash, saves the file and
returns quickly. A background job extracts and cleans the text page by page. Indexing is a
separate step."

**Technical detail.** `upload_documents` → `validate_upload` (checks the actual bytes, not just
the extension) → SHA-256 → saved as `<uuid>.pdf` → `JobRunner.submit` → `process_document` →
`load_pdf` → `clean_pages` → rows in `document_pages`.

**Example.** A ZIP renamed to `report.pdf` is rejected with `content_mismatch`. A scanned PDF with
no text ends as `failed`, with a message that OCR is not supported.

**Follow-up: "Why not index straight away?"** "Because the user must choose the chunking and
embedding settings, and one document can be in several indexes."

### Q4. Why is RAG useful if LLMs already know so much?

**Answer.** "They don't know private or recent documents and can't show reliable sources. RAG
supplies the evidence at question time, and updating knowledge means re-indexing a file, not
retraining a model."

**Technical detail.** Retrieved chunks go into numbered `<source>` blocks in the user message, up to
12,000 characters by default.

**Example.** If a policy changes, upload the new file, index it and delete the old one.

**Follow-up: "Why not fine-tune?"** "Fine-tuning is better for teaching style or a task format. For
facts it's costly to update and gives no citation."

### Q5. How do you know your RAG system is good?

**Answer.** "I separate three questions. Did we retrieve the right pages? Is the answer supported by
them? Does it refuse when it should? Each has its own metrics. So far I've benchmarked retrieval:
45 questions on one 25-page paper. The default pipeline had the answer in its top five chunks for
86.7% of them, against 66.7% for dense search alone. I haven't measured faithfulness yet."

**Technical detail.** `retrieval_metrics.py`, `judge.py` and `classify_refusal()` in
`answer_metrics.py`. Questions that cannot be scored are excluded and counted, never treated as 0.

**Example.** Retrieval can be perfect while the LLM adds a number that is not in the source. Hit@5
is 1.0, but faithfulness drops.

**Follow-up: "How far do you trust those numbers?"** "The 20-point gap over dense search is clear: its
95% interval is 9 to 33 points. But it's one document, and the questions were drafted with an AI
assistant, so I wouldn't generalise it." *(Source: [benchmark results](../benchmark/RESULTS.md).)*

### Q6. Which chunking strategy is best?

**Answer.** "It depends on the documents and questions, which is why the tool exists. Small chunks
are precise but can lose context. Large chunks keep context but add noise and tokens. Semantic
chunks follow the topic but need embeddings just to do the cutting. In my benchmark none clearly
won: the answer was in the top five for 87% with fixed, 91% with semantic and 91% with large, and
the differences were within the uncertainty."

**Technical detail.** On one 25-page PDF the defaults gave 93 fixed, 28 large and 39 semantic
chunks. BGE reads at most 512 tokens, and 2 semantic chunks were longer, so their ends were not embedded.

**Example.** "How many days for a refund?" suits a small chunk. "Summarise the refund process"
suits a larger one.

**Follow-up: "Isn't Recall@5 unfair between small and large chunks?"** "Yes. One page may be 4 small
chunks or 1 large one. So we also calculate *evidence recall*: the share of labelled **pages** found.
Large chunks still get an advantage because five of them cover more text, so I would also compare
at an equal token budget."

### Q7. What makes this project different from a typical RAG tutorial?

**Answer.** "Three things. Citations are checked by code. Evaluation includes refusals and
uncertainty. And configurations are content-addressed, so results can be traced to an exact setup."

**Technical detail.** `validate_citations()`, `bootstrap_ci()`, and `config_hash()`, which produces
collection names such as `rb_7ee37db82990da61`.

**Example.** Indexing the same document twice with the same settings returns `reused: true` and
embeds nothing. I verified this in the audit.

**Follow-up: "Does a valid citation prove the answer is correct?"** "No. It proves the source number
exists. Whether the source supports the sentence is a separate judge metric, `citation_accuracy`."

### Q8. What was the most difficult part?

**Answer.** "A useful one was a bug where everything looked fine but the Playground showed no
documents. The backend was correct. The UI never explained that indexing is a separate step, and
the page chose its index only once, when it first loaded."

**Technical detail.** The index id was stored in React state at the first render. Now it is calculated
from the live index list with `useMemo`, so there is no old copy to go wrong.

**Example.** Open the Playground during indexing. Before, it stayed empty after indexing finished.
Now it selects the index automatically.

**Follow-up: "How do you know it's fixed?"** "There are regression tests. They fail on the old
version of the page and pass on the new one."

### Q9. What would you improve?

**Answer.** "First, extend the benchmark to more documents and to answer quality. That needs the live
judge, which has only been tested with fakes. Second, handle tables better, because table rows caused
several retrieval misses. Third, Docker. Then login and PostgreSQL if more than one person uses it."

**Technical detail.** There is no authentication on any endpoint, answers are not streamed, BM25 is
in memory, and evaluation runs one question at a time.

**Example.** If the vector files are lost, the UI still says "searchable" and dense search returns a
500 error. A consistency check at startup would catch it.

**Follow-up: "Why wasn't that done first?"** "The project targets one local user, so correct
measurement came before scaling."

---

## 5. Remember these

1. RAG = find first, then answer. RAGBench = *measure* how well that works.
2. Upload → process → **index** → ask → evaluate → compare.
3. Default path: dense + BM25 → RRF → cross-encoder → top 5 → cited answer or refusal.
4. Ground truth is labelled by **page**, so chunking strategies can be compared.
5. Faithful means supported by the sources. Correct means it matches the reference. They differ.
6. Do not quote benchmark scores that you cannot open and show.

## 6. Practice question

Answer in your own words, without looking up, as if I were the interviewer:

> **"I upload a PDF to your system and then go straight to the Playground to ask a question. What
> happens, and why did you design it that way?"**
