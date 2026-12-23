# Module 6: vector databases

## Learn it

### 6.A What a vector database does

**Simple.** It stores vectors and quickly answers: "which ones are nearest to this one?"

**Analogy.** A library arranged by meaning. You don't walk past every shelf; you go straight to the
right area and look around.

**Why not ordinary SQL?** A normal index helps with "equals" or "greater than". "Nearest in 384
directions" needs a different kind of index.

### 6.B HNSW: the index Chroma uses

**HNSW** stands for Hierarchical Navigable Small World. It is a network of vectors in layers.

**Analogy.** Travelling: motorway first, then main roads, then side streets. The top layer has few
points and long jumps; the bottom has every point.

**Technical.** Search starts at the top, moves to whichever neighbour is closer to the query, and
drops down a layer when it can't improve. It is *approximate*: very fast, but it may miss a true
nearest neighbour.

| Setting | Meaning | Higher value |
|---|---|---|
| `M` | links per point | better recall, more memory |
| `ef_construction` | effort while building | better index, slower to build |
| `ef_search` | effort while searching | better recall, slower search |

**Our project sets only the distance** (`"hnsw": {"space": spec.distance}`). The rest are Chroma's
defaults. With 28 to 93 chunks, tuning them would achieve nothing.

### 6.C One collection for each configuration

A *collection* is a named group of vectors, like a table. Ours are named `rb_<index_id>`:

```python
def index_id_for(chunking_cfg_id, embedding_cfg_id, distance):
    return config_hash(
        {"chunking": chunking_cfg_id, "embedding": embedding_cfg_id, "distance": distance})
```

**Content-addressed** means the name is calculated from the settings. Same settings, same collection.
Any change gives a new one. So experiments can't mix vectors, and nothing is embedded twice.

Many documents share a collection; the `document_id` metadata separates them.

### 6.D Two stores, one truth

| | SQLite | Chroma |
|---|---|---|
| Holds | Documents, pages, chunk text, status, chats, results | Vectors, plus copies of text and metadata |
| Used for | BM25, citations, the UI | Dense search |
| If lost | Data is gone | Can be rebuilt from SQLite |

**Misconception:** "Everything in RAG lives in the vector database." Ours could be deleted and rebuilt.

---

## Question bank

### 6.1 Why ChromaDB?
- **Say:** "It runs inside my Python process, saves to disk, supports metadata filters and needs no server or account. That suits a local, single-user tool."
- **Detail:** We use `PersistentClient`. *The repository doesn't record a comparison with other databases, so call this reasoning.*
- **Example:** Setup is only a folder: `data/chroma`.
- **Follow-up:** *"When would you leave it?"* With several API servers, high traffic or a very large collection: then pgvector, Qdrant or a managed service.

### 6.2 FAISS or ChromaDB?
- **Say:** "FAISS is a very fast search library. Chroma is a small database: it adds storage, ids, metadata and filtering. With FAISS I'd write those parts myself."
- **Detail:** FAISS offers more index types, compression and GPU search.
- **Example:** Deleting one document is a single `where={"document_id": ...}` in Chroma. In FAISS I'd have to manage the id mapping.
- **Follow-up:** *"When is FAISS better?"* Huge, mostly fixed collections where you want full control over memory and speed.

### 6.3 Pinecone or ChromaDB?
- **Say:** "Pinecone is a managed cloud service: scaling and uptime are handled for you, but it costs money and your vectors leave your machine. Chroma is local and free to run."
- **Detail:** Moving means rewriting one class. Everything goes through `VectorStore` in `vectorstore/chroma.py`.
- **Example:** Private HR documents on a laptop: Chroma. A public product with millions of vectors and no operations team: Pinecone.
- **Follow-up:** *"Is that class a full abstraction?"* Partly. There is one implementation and no abstract base class, so a second would need a little refactoring.

### 6.4 What is a collection, and how do you name them?
- **Say:** "A named set of vectors that share a dimension and distance. The name is a hash of chunking, embedding and distance settings."
- **Detail:** The dimension is stored in the collection's metadata and checked before every write.
- **Example:** My large-chunk index is `rb_7ee37db82990da61`.
- **Follow-up:** *"Why not one collection with a 'strategy' label?"* Different models need different spaces, and one forgotten filter would mix experiments.

### 6.5 How does HNSW work?
- **Say:** "It is a layered graph. Search starts with long jumps in a sparse top layer and refines towards the nearest neighbours lower down."
- **Detail:** Search time grows roughly with the logarithm of the collection size, not linearly.
- **Example:** Motorway, main road, side street.
- **Follow-up:** *"What is the trade-off?"* Memory for the links, slower building, and approximate results.

### 6.6 Exact or approximate search?
- **Say:** "Exact compares with every vector and is always right. Approximate checks a small part and is nearly always right. For a few hundred vectors either is fine."
- **Detail:** Approximate search is judged by its recall against exact search. This project doesn't measure that.
- **Example:** 93 chunks: exact would take almost no time. 10 million: exact is expensive per query.
- **Follow-up:** *"So is HNSW useful to you now?"* Not for speed at this size. It simply comes with Chroma.

### 6.7 How do you delete or update a document?
- **Say:** "Delete removes its vectors from every index, then its rows and file. There's no in-place update: upload the new version, index it, delete the old one."
- **Detail:** `purge_document_vectors()` runs before the database delete and refuses while indexing is active. Reprocessing also removes vectors, because the text may have changed.
- **Example:** Deleting the PDF clears its vectors from the fixed, large and semantic indexes.
- **Follow-up:** *"What if it fails halfway?"* Chroma and SQLite don't share a transaction, so a crash between the two can leave them out of step.

### 6.8 What if Chroma loses its data?
- **Say:** "I tested it on a copy. Dense search returned a 500 `vector_store_error`, BM25 still worked, and the UI still showed the document as searchable. The text is safe in SQLite, so vectors can be rebuilt."
- **Detail:** `request_indexing()` compares the vector count with the chunk count, so indexing again should rebuild, not reuse. I read that path in the code; I didn't run it in that test.
- **Example:** The index list showed 28 chunks indexed but 0 vectors in the store.
- **Follow-up:** *"How would you improve it?"* Compare counts at startup, mark damaged indexes, and return a clear "please re-index" error.

### 6.9 How do you prevent a half-indexed document?
- **Say:** "If any batch fails, the job deletes that document's vectors and marks the entry failed. At the end it checks that the number of vectors equals the number of chunks."
- **Detail:** See `run_index_job()`: `if present != total: raise RuntimeError(...)`.
- **Example:** Batch 3 of 5 fails. Batches 1 and 2 are removed, so search never sees part of a document.
- **Follow-up:** *"And if the process is killed?"* No clean-up runs then. At startup the entry is marked failed, and only documents with status `indexed` count as searchable. Leftover vectors are removed when it is indexed again.

### 6.10 How does metadata filtering work?
- **Say:** "Each vector has metadata, and Chroma can limit the search with a condition. I use it to search only selected documents."
- **Detail:** `where = {"document_id": {"$in": doc_ids}}`. If a requested document isn't in the index, the API returns an error. It never silently searches something else.
- **Example:** Choose one PDF in the Playground's filter.
- **Follow-up:** *"Could you use it for user permissions?"* Yes, by adding a tenant id and always applying it on the server. That isn't built.

### 6.11 Why does Chroma have `embedding_function=None`?
- **Say:** "Otherwise Chroma could embed text with its own default model. I always supply the vectors, so I know exactly which model made them."
- **Detail:** The code comment calls it silently using a different model, which would invalidate a benchmark.
- **Example:** Indexing with BGE but searching with a default MiniLM would run without an error and give poor results.
- **Follow-up:** *"Any other guard?"* Yes, dimension checks on collection, write and query.

### 6.12 Why is the chunk text in both stores?
- **Say:** "SQLite is the source of truth and feeds BM25 and citations. Chroma's copy keeps each vector record understandable on its own."
- **Detail:** `retrieve()` takes ids and distances from Chroma, then loads the text from SQLite.
- **Example:** If the two ever differed, the answer would use SQLite's text.
- **Follow-up:** *"Isn't that wasteful?"* A little. The Chroma copy could be removed to save space.
