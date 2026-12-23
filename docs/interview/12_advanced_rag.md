# Module 12: advanced RAG and GenAI

## Learn it: what we have and what we don't

| Technique | In this project? | One-line meaning |
|---|---|---|
| Hybrid search | **Yes** | Meaning search plus keyword search |
| Reranking | **Yes** | A careful second look at the candidates |
| Query rewriting | **Yes**, for follow-ups | Make the question stand alone |
| Multi-query | No | Search with several versions of the question |
| Contextual compression | No | Keep only the useful sentences |
| Parent-child | No | Search small, send big |
| Multi-hop | No | Search, learn something, search again |
| Self-RAG / Corrective RAG | No (our refusal check is only loosely related) | The system judges its own evidence |
| GraphRAG | No | Search a network of entities and relations |
| Multimodal RAG | No | Also use images and charts |
| Agentic RAG | No | The model chooses the steps |

**Say "not implemented" plainly.** Then explain how you would add it. That is stronger than pretending.

**How to answer any "have you tried X?" question:** what X is → what problem it solves → whether my
failures show that problem → where it would go in my code → how I'd measure it.

---

## Question bank

### 12.1 What is agentic RAG?
- **Say:** "The model decides what to do: search or not, which tool to use, whether the evidence is enough, and whether to search again. My pipeline has fixed steps, so it isn't agentic."
- **Detail:** It needs a loop, tools, and strict limits on steps, time and cost.
- **Example:** "Compare our 2024 and 2025 leave policies" needs two searches and a comparison.
- **Follow-up:** *"Why not make yours agentic?"* It would be slower, cost more and be harder to reproduce, and I'm building a benchmark. I'd add it as another configuration to compare.

### 12.2 What is multi-query retrieval?
- **Say:** "An LLM writes several versions of the question, each is searched, and the results are merged. It helps when the user's words differ from the document's."
- **Detail:** My `rrf()` accepts any number of ranked lists, so the merging part already exists.
- **Example:** "What do the authors plan next?" could also search "future research directions". That question was missed by fixed and semantic chunking.
- **Follow-up:** *"What is the cost?"* An LLM call plus several searches, and more noise. I'd use it only when the first search looks weak.

### 12.3 What is query decomposition, and how does it differ?
- **Say:** "Multi-query gives different wordings of the *same* question. Decomposition splits a complex question into *different* smaller ones."
- **Detail:** The smaller answers must then be combined.
- **Example:** "Which model is better and why did it converge faster?" becomes two searches.
- **Follow-up:** *"How would you test it?"* Add questions that need several pages and measure evidence recall.

### 12.4 What is contextual compression?
- **Say:** "After retrieval, remove the parts of each chunk that don't help answer the question. It saves tokens and reduces distraction."
- **Detail:** It could go between `retrieve()` and `build_context()`. Sentence scoring with the existing reranker needs no new model.
- **Example:** Reduce a 2,400-character chunk to the three sentences about refunds.
- **Follow-up:** *"What is the danger?"* Removing an exception such as "except for sale items". Citation offsets must also be kept correct.

### 12.5 What is GraphRAG?
- **Say:** "It extracts entities and relationships into a graph and retrieves from that, which helps with questions about connections or whole-collection themes."
- **Detail:** Building the graph usually needs many LLM calls, and mistakes in extraction stay in the graph.
- **Example:** "Which suppliers are connected to projects that were delayed?"
- **Follow-up:** *"Would it help your paper?"* Hardly. My questions are mostly facts found in one place.

### 12.6 What is a knowledge graph?
- **Say:** "Facts stored as connected things: ResNet-50, *trained on*, HaGRID. It makes relationships explicit so they can be followed step by step."
- **Detail:** Often stored as triples of subject, relation and object, or in a graph database such as Neo4j.
- **Example:** Employee → manager → department.
- **Follow-up:** *"Vector database or graph?"* Vectors for "similar meaning", graphs for "how are these connected?". They can be combined.

### 12.7 What is multimodal RAG?
- **Say:** "RAG over images, charts and tables as well as text. Mine reads text only, so the charts in my PDF are invisible to it."
- **Detail:** Options: describe each image with a vision model and index the description, or use embeddings that cover both images and text.
- **Example:** "At which epoch does validation accuracy flatten in Figure 2?" can't be answered today.
- **Follow-up:** *"What would you do first?"* Tables, because my benchmark shows those failures. Then image descriptions.

### 12.8 What is multi-hop retrieval?
- **Say:** "Answering needs several facts in sequence, where the first result tells you what to search next."
- **Detail:** A single search with the original question often misses the second fact, because its key word isn't in the question.
- **Example:** "Which journal published the source of the 97.60% result?" First find the method and reference [8] on page 21, then look up reference 8 on page 25.
- **Follow-up:** *"What does your system do there?"* One search only. It may succeed by luck if both chunks are retrieved.

### 12.9 What is Self-RAG?
- **Say:** "A model trained to decide when to retrieve and to criticise its own output with special tokens. I don't use it."
- **Detail:** It comes from a research paper and involves training the model, not only prompting.
- **Example:** It could skip searching for "Hello", but search for "What is the notice period?".
- **Follow-up:** *"Isn't your `insufficient_context` flag the same?"* No. It's one self-reported yes or no from a general model.

### 12.10 What is Corrective RAG?
- **Say:** "It grades the retrieved documents first. If they look weak, it takes another action, such as rewriting the query or searching elsewhere, before answering."
- **Detail:** In my code a check would follow `retrieve()`, with one retry allowed.
- **Example:** A low top rerank score triggers a multi-query search.
- **Follow-up:** *"How would you choose the threshold?"* From labelled data: compare scores for answerable and unanswerable questions. Reranker scores are raw model outputs, so no fixed number can be assumed.

### 12.11 Will long-context models replace RAG?
- **Say:** "Not for large or changing collections. They reduce the need for small chunks and suit whole-document tasks. Cost, speed, access control and citations still favour retrieval."
- **Detail:** Prompt caching, offered by some providers, makes repeated long context cheaper.
- **Example:** My 25-page paper is about 50,000 characters, so it would fit in many models today. For this one document, long context would be a fair baseline to test.
- **Follow-up:** *"So was RAG unnecessary?"* For one short PDF, arguably yes. The design is for collections, and the benchmark should grow to match.

### 12.12 What is HyDE?
- **Say:** "Hypothetical Document Embeddings. The LLM writes an imaginary answer, and I search with its embedding, since an answer looks more like a document than a question does."
- **Detail:** The invented answer is used only for searching and never shown.
- **Example:** For the batch-size question it might write "The models were trained with a batch size of 32", which is close to the table row.
- **Follow-up:** *"When does it fail?"* When the model knows nothing about the topic and invents misleading terms.

### 12.13 Which technique would you add first, and why?
- **Say:** "Table-aware chunks. Three questions missed by my fixed-chunk baseline were rows of one table. It's cheap, needs no extra LLM calls, and I can measure it on the same questions."
- **Detail:** Then better reranking, because the traces show it sometimes drops a correct chunk, and then multi-query for the paraphrases.
- **Example:** Success would mean finding batch size, epochs and hardware without losing other questions.
- **Follow-up:** *"Why not GraphRAG or agents?"* They don't address the failures I saw. I choose from evidence, not fashion.
