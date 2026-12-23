# Module 5: embeddings

## Learn it

### 5.A What an embedding is

**Simple.** A list of numbers that represents the meaning of a text. Similar meanings get similar
lists.

**Analogy.** Map coordinates. Two cafés on the same street have close coordinates even if their names
share no letters. An embedding is a map of meaning with 384 directions rather than 2.

**Real numbers from our model.** "Can I get my money back?" becomes 384 numbers, starting:

```
[-0.0534, -0.0657, 0.0341, 0.0078, -0.0206, ...]
```

No single number means anything on its own. Only the comparison between vectors does.

### 5.B Similarity, with real scores

The question compared with three sentences, using BGE small:

| Sentence | Cosine similarity | L2 distance |
|---|---|---|
| Customers can return a product within 30 days for a refund. | **0.7031** | 0.7706 |
| Our refund team answers emails within two days. | 0.6731 | 0.8086 |
| The office is closed on public holidays. | 0.4869 | 1.0130 |

The best match shares no important word with the question. BM25 returned **nothing** for it.

Notice that the unrelated sentence still scores 0.49. Similarity is not a percentage of correctness.

### 5.C The three measures

- **Cosine:** the angle between vectors. Length is ignored.
- **Dot product:** angle and length together.
- **Euclidean (L2):** straight-line distance. Smaller is better.

A tiny example you can do on a whiteboard, with a = (1, 0) and b = (0.6, 0.8):

- dot = 1×0.6 + 0×0.8 = **0.6**
- both lengths are 1, so cosine = **0.6**
- L2 = √((1−0.6)² + (0−0.8)²) = √0.8 = **0.894**

When every vector has length 1, all three give the **same ranking**, because L2² = 2 − 2×cosine. Check:
2 − 1.2 = 0.8. Our vectors are normalised to length 1, so the metric choice doesn't change exact rankings.

### 5.D Our implementation

`embeddings/local.py`, class `FastEmbedProvider`:

```python
def embed_documents(self, texts):
    raw = list(self._get_model().passage_embed(texts, batch_size=self.batch_size))
    return self._finish(raw, len(texts))      # condensed

def embed_query(self, text):
    raw = list(self._get_model().query_embed([text]))
```

- Documents and queries have separate methods, because some models expect different prefixes.
- `_finish()` checks the count, dimension and finite values, then normalises to length 1.
- The model loads on first use, protected by a lock.

**Misconception:** "The LLM creates the embeddings." They are separate models. You can change the LLM
without re-indexing. Changing the embedding model means re-indexing everything.

---

## Question bank

### 5.1 What is an embedding?
- **Say:** "A fixed-length list of numbers representing meaning, made so that similar texts are close together."
- **Detail:** A transformer encoder reads the tokens and combines them into one vector. Ours has 384 values.
- **Example:** "money back" and "refund" are close, although they share no words.
- **Follow-up:** *"What does dimension 17 mean?"* Nothing readable. Meaning is spread over all dimensions.

### 5.2 Why BGE small?
- **Say:** "It is a small English retrieval model with 384 dimensions that runs on a CPU without an API. That means no cost, no rate limit and documents stay local during indexing."
- **Detail:** The model is `BAAI/bge-small-en-v1.5`, run through FastEmbed and ONNX. *The repository doesn't record why it was chosen over others, so present this as reasoning.*
- **Example:** Indexing the paper into 28 chunks took about 6.5 seconds on this laptop.
- **Follow-up:** *"Did you compare it?"* Not yet on my dataset. The app can index with MiniLM or Gemini embeddings and compare them on the same questions.

### 5.3 What is the difference between FastEmbed and Sentence Transformers?
- **Say:** "Both run embedding models locally. FastEmbed uses ONNX Runtime and is lighter. Sentence Transformers uses PyTorch and supports many more models."
- **Detail:** I use FastEmbed for BGE, and Sentence Transformers for MiniLM and for the cross-encoder.
- **Example:** Without the reranker and MiniLM, the app could drop PyTorch altogether.
- **Follow-up:** *"Is Hugging Face an embedding model?"* No. It is where the models are published and downloaded from.

### 5.4 Cosine, dot product or Euclidean?
- **Say:** "Cosine compares direction, which suits text. My vectors have length 1, so all three rank the same. I use cosine because the score is easy to read."
- **Detail:** `_similarity()` converts Chroma's distance back: `1 - d` for cosine and inner product, `1 - d/2` for squared L2.
- **Example:** Cosine distance 0.297 means similarity 0.703.
- **Follow-up:** *"When does it matter?"* When vectors aren't normalised and length carries information, or when a model was trained for the dot product.

### 5.5 Do more dimensions mean better results?
- **Say:** "Not necessarily. More can hold more detail but costs memory and time. Training quality matters more."
- **Detail:** At 4 bytes per number, one million vectors take about 1.5 GB at 384 dimensions and 3.1 GB at 768, before index overhead.
- **Example:** Our options are 384 (BGE, MiniLM) and 768 (Gemini).
- **Follow-up:** *"Can you shorten vectors?"* Only with models trained for it. Gemini's has an output-size setting, which we set to 768.

### 5.6 Why embed queries and documents with the same model?
- **Say:** "Each model has its own space. Comparing vectors from two models is like comparing coordinates from two different maps."
- **Detail:** Each index stores its embedding configuration, and `retrieve()` always loads that model for the query.
- **Example:** BGE and MiniLM both have 384 dimensions, so mixing them gives no error, only bad results.
- **Follow-up:** *"How do you prevent that?"* The provider and model are part of the hash that names the collection, so their vectors are never stored together.

### 5.7 What is semantic search?
- **Say:** "Searching by meaning, not exact words. The question is embedded, and the nearest chunk vectors are returned."
- **Detail:** Here it is called *dense* retrieval. It is one half of the hybrid search.
- **Example:** "Can I get my money back?" finds the refund sentence at 0.70.
- **Follow-up:** *"Where is it weak?"* Exact codes, names and rare terms, and it always returns something. Dense alone was the weakest method on answer text in my benchmark (66.7%).

### 5.8 What happens to text longer than the model's limit?
- **Say:** "The extra text is cut off without an error. I tested it: adding text beyond 512 tokens didn't change the BGE vector at all."
- **Detail:** On my PDF, fixed and large chunks stayed under the limit, but 2 of 39 semantic chunks went over, up to 515 tokens.
- **Example:** The end of such a chunk can't be found by dense search. BM25 still sees it, because it reads the full text.
- **Follow-up:** *"How would you fix it?"* Cap chunk size using the model's own tokenizer, or show a warning when indexing.

### 5.9 Why cache embeddings?
- **Say:** "The same text and model always give the same vector, so computing it twice is waste, and money if it's an API."
- **Detail:** The key is SHA-256 of the embedding configuration, the kind (query or document) and the text. It lives in SQLite, so deleting an index doesn't delete the cache.
- **Example:** Delete an index and rebuild it: chunks come back from the cache.
- **Follow-up:** *"Could the cache return a wrong vector?"* Not across models, because the configuration is part of the key. It never expires, so it does grow.

### 5.10 Bi-encoder or cross-encoder?
- **Say:** "A bi-encoder embeds the question and the text separately, so documents can be prepared in advance. A cross-encoder reads both together. It is more accurate but must run for each pair."
- **Detail:** BGE is the bi-encoder that finds candidates. The MS MARCO MiniLM cross-encoder reorders the best 20.
- **Example:** For 10,000 chunks: one query embedding plus a fast search, against 10,000 model runs.
- **Follow-up:** *"So use both?"* Yes. Quick and wide first, then careful and narrow.

### 5.11 How would you select an embedding model?
- **Say:** "Shortlist by language, licence, input length, size and cost. Then test on my own labelled questions, changing only the model."
- **Detail:** Public leaderboards such as MTEB help with the shortlist, but your documents may behave differently.
- **Example:** Index the PDF with BGE and MiniLM, run the same 45 questions, and compare paired results.
- **Follow-up:** *"What about Hindi documents?"* BGE small *en* is an English model. I would choose a multilingual one and also revisit the BM25 stop words, which are English.

### 5.12 How do you check that embeddings are valid?
- **Say:** "Every batch is checked for the number of vectors, the dimension and finite values. If it fails, the indexing job fails and its vectors are removed."
- **Detail:** `validate_vectors()` runs in the provider and again in the indexing job. The vector store checks dimensions before writing.
- **Example:** If an API returned 99 vectors for 100 chunks, silently matching them up would shift every chunk by one.
- **Follow-up:** *"What if the model can't load?"* An error, `model_load_failed`. It never silently switches to another model, because that would spoil an experiment.
