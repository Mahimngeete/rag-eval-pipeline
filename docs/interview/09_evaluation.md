# Module 9: evaluation

This is the heart of the project, so know it best.

## Learn it

### 9.A Why evaluate

**Simple.** Three good answers in a demo prove little. Evaluation is an exam: fixed questions, known
answers, a score.

**Ground truth** is the known correct information. Ours is the expected answer and the *pages* that
contain it. People provide it; the app never generates it.

### 9.B Retrieval metrics, worked by hand

The top 5 results are: relevant, not, relevant, not, not. In the whole index, 4 chunks are relevant.

| Metric | Calculation | Value |
|---|---|---|
| Hit@5 | at least one relevant | 1.0 |
| Precision@5 | 2 / 5 | 0.4 |
| Recall@5 | 2 / 4 | 0.5 |
| Reciprocal rank | first relevant is at 1 | 1.0 |
| AP@5 | (1/1 + 2/3) / min(4, 5) | 0.417 |

The code matches (`evaluation/retrieval_metrics.py`):

```python
def recall_at_k(grades, ideal, k):
    r = _check(ideal, k)
    return min(1.0, sum(_rel(grades, k)) / r)
```

If nothing relevant exists, `_check` raises an error and the question is *excluded*, not given 0.

### 9.C Why labels are on pages, not chunks

A chunk id exists only for one chunking strategy. Pages exist for all of them, so the same labels can
judge fixed, large and semantic fairly.

**The weakness we found:** a chunk counts as relevant if it *touches* a labelled page. Large chunks
touch more pages. So the benchmark also checks whether the retrieved text *contains the answer quote*.

### 9.D LLM-as-a-judge

**Simple.** Another LLM marks the answers, like a teaching assistant with a marking guide.

Our judge doesn't give a vague score out of 10. It lists items, and *Python calculates the score*:

```python
sup = sum(c.supported for c in out.claims)
return sup / len(out.claims), {...}
```

| Metric | Question | Score |
|---|---|---|
| `faithfulness` | Is each claim supported by the sources? | supported / all claims |
| `answer_relevancy` | Does it address the question? | (rating 1–5 − 1) / 4 |
| `context_precision` | Are useful sources ranked first? | average precision over sources |
| `context_recall` | Do the sources cover the reference answer? | covered / all statements |
| `answer_correctness` | Does it match the reference? | tp / (tp + 0.5 × (fp + fn)) |
| `citation_accuracy` | Do cited sources support the sentence? | supported / all cited |
| `conflict_handling` | Does it admit that sources disagree? | 1 or 0 |

### 9.E Faithful is not the same as correct

| Source says | Answer says | Truth (reference) | Faithful? | Correct? |
|---|---|---|---|---|
| 30 days | 30 days | 30 days | yes | yes |
| 14 days (old policy) | 14 days | 30 days | **yes** | **no** |
| nothing about days | 30 days | 30 days | **no** | **yes** |

### 9.F Uncertainty

45 questions are a sample. A **95% confidence interval** shows the plausible range. **Bootstrap** draws
45 questions at random from the results *with repetition*, 2,000 times, and sees how much the average moves.

**Paired** comparison means looking at the difference on *each question*, which removes the effect of
some questions being harder. If the interval includes 0, there is no clear difference.

---

## Question bank

### 9.1 How do you evaluate your RAG system?
- **Say:** "In three parts: did it retrieve the right evidence, is the answer supported and correct, and does it refuse when it should? Every score comes with a sample size and an interval."
- **Detail:** `evaluate_question()` runs one question, `aggregate()` summarises, `compare_runs()` compares.
- **Example:** Retrieval has been measured on 45 questions. Answer quality has not yet.
- **Follow-up:** *"Why separate them?"* So I know what to fix. Bad retrieval and bad generation need different changes.

### 9.2 What are your benchmark results?
- **Say:** "On 45 questions over a 25-page paper, the default pipeline had the answer text in the top five for 86.7%. Dense alone had 66.7%. Reranking helped clearly. No chunking strategy won clearly."
- **Detail:** Fixed 86.7%, semantic 91.1%, large 91.1%. The full tables are in [the results](../benchmark/RESULTS.md).
- **Example:** 86.7% is 39 of 45 questions.
- **Follow-up:** *"What are the limits?"* One document, retrieval only, and the questions were drafted by an AI assistant with quotes checked by a script.

### 9.3 Do you use RAGAS?
- **Say:** "No. I wrote the metrics so I could see every claim and verdict and handle failures openly. The ideas, such as faithfulness and context precision, are similar."
- **Detail:** RAGAS is a Python library for RAG evaluation. One formula in `judge.py` has the comment "as in RAGAS", for rank-aware context precision.
- **Example:** My relevancy is a 1–5 rating. RAGAS uses a different method, so scores are **not** comparable.
- **Follow-up:** *"Why not just use the library?"* It would be quicker and widely known. The cost of mine is maintenance and less outside validation. Comparing the two on the same answers would be a good check.

### 9.4 Define Hit@K.
- **Say:** "The share of questions with at least one relevant chunk in the top K."
- **Detail:** For one question it is 0 or 1. The reported score is the average.
- **Example:** Relevant evidence for 44 of 45 questions gives 97.8%, my large-chunk score.
- **Follow-up:** *"What does it hide?"* Position, and how much evidence was found. It can also count a chunk on the right page that doesn't contain the answer.

### 9.5 Define Recall@K. Why is yours only 27%?
- **Say:** "It is the relevant chunks found divided by all relevant chunks. Small chunks create many relevant ones per question, so five results can't cover them. It isn't a failure rate."
- **Detail:** It was 27% for fixed, 51% for semantic and 60% for large, but the denominators differ, so I don't compare them across strategies.
- **Example:** If 14 chunks touch the labelled pages, Recall@5 can't pass 36%.
- **Follow-up:** *"What do you use across strategies?"* Evidence recall, which counts labelled pages found, and the answer-in-text check.

### 9.6 What is faithfulness, and how do you calculate it?
- **Say:** "The share of claims in the answer that the retrieved sources support. The judge lists the claims and marks each one. Python calculates the ratio."
- **Detail:** An answer with no claims raises an invalid-output error. Refusals are "not applicable".
- **Example:** Four claims, three supported: 0.75.
- **Follow-up:** *"Is high faithfulness enough?"* No. An answer can be faithful to an old or wrong document.

### 9.7 What are the risks of an LLM judge?
- **Say:** "It can be wrong, prefer longer answers or its own style, and vary between runs. I use a separate judge by default, temperature 0 and itemised verdicts, and I'd check a sample by hand."
- **Detail:** Using the generator as its own judge is blocked unless `allow_same_model` is set, and the UI then shows "self-judged".
- **Example:** If I disagree with a score, I can read the exact claim it rejected.
- **Follow-up:** *"How would you validate the judge?"* Mark about 50 answers myself and measure agreement, for example with Cohen's kappa.

### 9.8 What happens if the judge returns nonsense?
- **Say:** "That metric is marked `judge_invalid_response` with no score. It isn't counted as 0, and the other metrics continue."
- **Detail:** Pydantic checks the shape. Then the code checks the content, for example exactly one verdict per source.
- **Example:** Five sources but four verdicts: rejected.
- **Follow-up:** *"Doesn't excluding failures bias the average?"* It can, so the number excluded is reported. Counting them as 0 would mix judge problems with system quality.

### 9.9 How did you build the evaluation dataset?
- **Say:** "45 answerable questions from the PDF, 5 out of scope and 5 where the paper lacks the answer. Every answerable question lists its pages, with a quote checked by a script."
- **Detail:** It was fixed before the first run. The script fails if a quote isn't on its page, and lists other pages with the same quote.
- **Example:** "What learning rate…?" is page 15, "Learning Rate 0.0001 0.0001".
- **Follow-up:** *"Who wrote them?"* An AI assistant drafted them. Be honest here, and review them yourself first.

### 9.10 How do you make a fair comparison?
- **Say:** "Same questions, same documents, one change at a time, paired per question, with an interval. The app refuses to compare different datasets."
- **Detail:** `compare_runs()` returns 409 for different datasets, and marks a comparison *confounded* if more than one factor changed.
- **Example:** Fixed and large with the same retrieval settings: only chunking differs.
- **Follow-up:** *"Is top 5 against top 5 fair?"* Not entirely, because large chunks give more text. So I also ran fixed at top 16, for about the same amount. The gap shrank to 2.2 points.

### 9.11 How do you know a difference is real?
- **Say:** "I look at the 95% interval of the paired difference. If it includes zero, I say there's no clear difference."
- **Detail:** 2,000 bootstrap samples with a fixed seed, so the same data gives the same interval.
- **Example:** Large minus fixed: +4.4 points, from −7 to +16. Not clear. Default minus dense: +20, from 9 to 33. Clear.
- **Follow-up:** *"What if you compare many pairs?"* Some will look clear by chance. I didn't correct for that, so I trust the large, consistent effects.

### 9.12 Why isn't one metric enough?
- **Say:** "Each hides something. Good retrieval can still lead to an invented answer, and a system that always refuses never hallucinates but is useless."
- **Detail:** So I look at retrieval, faithfulness, correctness, refusals, latency and tokens together.
- **Example:** Large chunks had the best Hit@5 but used 3.4 times more text than fixed.
- **Follow-up:** *"If you had to choose one?"* Answer correctness on real questions, with refusals reported beside it, because it is closest to what users need.

### 9.13 How do you evaluate refusals?
- **Say:** "Each question type says whether the system should refuse. There are four outcomes: answered, correct refusal, false refusal and missed refusal."
- **Detail:** `classify_refusal()` needs no judge. It also records whether the model refused or the system withheld the answer.
- **Example:** Answering "What was the inference latency?" is a missed refusal, because the paper says latency wasn't measured.
- **Follow-up:** *"Which mistake is worse?"* It depends. In medicine or law, a missed refusal. In a shopping assistant, too many false refusals may do more harm.

### 9.14 What makes an experiment reproducible?
- **Say:** "It saves the full configuration, document hashes and a copy of the questions, and hashes them. Running again adds a new run and never overwrites."
- **Detail:** Package versions and prompt versions are saved too. Changing anything creates a new experiment.
- **Example:** Editing a question later doesn't change past experiments, because they keep their own copy.
- **Follow-up:** *"Will results be identical?"* Local retrieval should be. Hosted LLM output can vary, and providers can change a model.
