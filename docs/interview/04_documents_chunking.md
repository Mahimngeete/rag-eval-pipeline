# Module 4: document processing and chunking

## Learn it

### 4.A Ingestion: getting text out

**Simple.** A PDF stores *where letters are drawn*, not paragraphs. Extraction rebuilds reading
order from positions.

**Analogy.** Reading a page through a grid of cut-out letters: you can recover the words, but tables
and columns are easily jumbled.

**Our project.** `loaders/pdf.py` uses PyMuPDF, `page.get_text("text", sort=True)`, one page at a
time. If one page fails, the others continue. DOCX, TXT and Markdown are supported too, but have no
real page numbers, so the app doesn't invent any.

**Not supported:** OCR. A scanned page is an image, so it is flagged `image_only`.

### 4.B Cleaning: careful, not clever

`ingestion/cleaning.py` normalises Unicode, turns ligatures such as "ﬁ" into "fi", and removes lines
repeated in the top or bottom three lines of at least 60% of pages. It deliberately does **not** use
NFKC normalisation, which would turn x² into x2.

**A gap you can point to:** words split across lines ("recog-\nnition") are not rejoined. The first
page of your PDF has many of them, and that can hurt keyword search.

### 4.C Why chunk at all?

1. Embedding models have an input limit. BGE small reads 512 tokens.
2. One vector for 25 pages is an average of everything, so it matches nothing well.
3. Smaller context costs less and is easier to cite.

**Analogy.** Index cards rather than a whole book. Too small and a card makes no sense alone. Too
big and you are searching books again.

### 4.D The three strategies on the same paragraph

Real output from this project's code. The input is 320 characters:

> Employees receive 24 days of paid leave each year. Unused leave can be carried over until 31 March.
> Leave requests must be approved by a manager. The office kitchen is cleaned every evening. Please
> label your food in the fridge. Laptops are replaced every four years. Lost laptops must be reported
> to IT within 24 hours.

*(Sizes are reduced so a short paragraph splits. The real defaults are 800/120 and 2500/300.)*

**Fixed, size 150, overlap 30: 3 chunks**
1. Employees receive… approved by a manager.
2. The office kitchen… Laptops are replaced every four years.
3. Lost laptops must be reported to IT within 24 hours.

**Large, size 300, overlap 30: 2 chunks**
1. Everything up to "every four years."
2. Lost laptops must be reported to IT within 24 hours.

**Semantic: 2 chunks**
1. The three leave sentences **and** "The office kitchen is cleaned every evening."
2. Please label your food… laptops… 24 hours.

Notice three things:
- Fixed split the two *laptop* sentences because it only sees size.
- The overlap was not used here: the splitter overlaps whole pieces, and no sentence fitted in 30 characters.
- Semantic isn't perfect. Each sentence is embedded *with its neighbours* (`buffer_size` 1), which
  blurs the exact boundary, so the kitchen sentence joined the leave group.

### 4.E How semantic chunking decides

Distances between neighbouring sentence windows, from that run:

```
[0.0186, 0.1412, 0.1421, 0.1753, 0.1724, 0.102]     threshold 0.1572
```

Two values are above the threshold, so it cuts after sentences 4 and 5. The middle piece was then
too short, so it was merged forward.

```python
dist = _cosine_distances(vectors)
thr = _threshold(dist, params.breakpoint_threshold_type, params.breakpoint_threshold_amount)
breakpoints = [i for i, d in enumerate(dist) if d > thr]
```

**Parameters:** `breakpoint_threshold_amount` 90 (cut at the largest 10% of jumps), `buffer_size` 1,
`min_chunk_chars` 200, `max_chunk_chars` 3000.

**Misconception:** "Semantic chunking uses an LLM." Ours uses embeddings and a percentile. It costs an
embedding per sentence, not a generated answer.

### 4.F Offsets: how a citation knows its page

Pages are joined into one string while each page's start and end positions are recorded. A chunk
knows its own start and end, so its pages come from simple overlap (`chunking/source.py`):

```python
def pages_for(self, start: int, end: int) -> list[int]:
    return [s.page_number for s in self.spans if s.start < end and start < s.end]
```

---

## Question bank

### 4.1 How do you parse PDFs?
- **Say:** "With PyMuPDF, one page at a time, keeping page numbers. Each page's raw and cleaned text are stored separately."
- **Detail:** `load_pdf()` isolates page errors and counts images, so scanned pages can be detected.
- **Example:** A 10-page PDF with 2 scanned pages ends as `processed_with_warnings`, and the warning lists the pages.
- **Follow-up:** *"Why keep the raw text?"* To check what cleaning removed, and to fix mistakes without a new upload.

### 4.2 What does your cleaning step do?
- **Say:** "It normalises Unicode, line breaks and spaces, removes control characters, and removes repeated headers and footers. It avoids rewriting content."
- **Detail:** A line must repeat on at least 60% of non-empty pages, and at least 3 pages. Digits are treated as wildcards only in lines of 8 words or fewer.
- **Example:** "Page 3 of 10" and "Page 4 of 10" are recognised as one footer.
- **Follow-up:** *"Has that ever gone wrong?"* Yes. An early version treated digits as wildcards everywhere and deleted numbered body text such as "Clause 1.1". Tests caught it, and the 8-word limit was the fix.

### 4.3 How do you choose a chunk size?
- **Say:** "I consider the embedding model's limit, how long answers usually are, and the context budget. Then I measure on labelled questions."
- **Detail:** Our sizes are in characters: 800 for fixed is around 200 tokens, and 2,500 for large is roughly 600 by the four-characters rule. On my PDF the largest was 486 BGE tokens.
- **Example:** On the 25-page paper the default settings made 93 fixed, 39 semantic and 28 large chunks.
- **Follow-up:** *"Which won?"* No clear winner. The answer text was in the top five for 86.7%, 91.1% and 91.1%, within the uncertainty.

### 4.4 What is chunk overlap for?
- **Say:** "It repeats a little text between neighbours, so a fact at a boundary is complete in at least one chunk."
- **Detail:** We use 120 of 800 and 300 of 2,500 characters. More overlap means more vectors, more storage and more near-duplicates in the results.
- **Example:** "Refunds take 30 days. This excludes sale items." Overlap can keep both sentences together.
- **Follow-up:** *"Is it always applied?"* It is a maximum. The splitter only repeats whole pieces that fit, so it can be zero.

### 4.5 How does recursive splitting work?
- **Say:** "It tries the most natural separator first: paragraphs, then lines, then sentences, then words, then characters. It moves to a finer one only if a piece is still too long."
- **Detail:** Our list is `["\n\n", "\n", ". ", " ", ""]`, with `keep_separator="end"`, so a full stop stays with its sentence.
- **Example:** A 600-character paragraph stays whole at size 800. A 2,000-character one is divided at line or sentence ends.
- **Follow-up:** *"So is 'fixed' really fixed?"* No. It has a fixed *maximum* size and splits recursively. That is worth saying before an interviewer does.

### 4.6 Fixed or semantic chunking?
- **Say:** "Fixed is quick, predictable and cheap. Semantic follows topic changes but needs embeddings just to split, and sizes vary. I would choose with data."
- **Detail:** On my PDF, the recorded chunking step took 1.5 seconds for semantic and 0.4 for fixed. Two semantic chunks passed BGE's 512-token limit.
- **Example:** Long reports with clear topic changes suit semantic. Short FAQ entries barely benefit.
- **Follow-up:** *"What did you measure?"* Semantic minus fixed was +4.4 points, with a 95% interval from −4 to +13. That isn't a proven gain.

### 4.7 Why write your own semantic chunker?
- **Say:** "I needed exact character positions to map chunks to pages. LangChain's `SemanticChunker` returns text without offsets."
- **Detail:** This reason is documented in DEVELOPMENT.md. Every chunk keeps the rule `chunk.text == source[char_start:char_end]`, which tests check.
- **Example:** If the same sentence is on pages 2 and 9, searching for the text could cite the wrong page. Offsets can't.
- **Follow-up:** *"What is the cost?"* More code to maintain, and a simple rule-based sentence splitter designed for English.

### 4.8 Characters or tokens for chunk size?
- **Say:** "I use characters because they are fast and independent of the model. Tokens match model limits exactly, so they are safer near the limit."
- **Detail:** `length_function=len` counts characters. Token counts use `cl100k_base`, which isn't BGE's tokenizer, so they are only a guide.
- **Example:** Text with many numbers, symbols or non-English words uses more tokens per character, so 2,500 characters could pass 512 tokens.
- **Follow-up:** *"How would you fix it?"* Measure with BGE's own tokenizer and cap every chunk at 512.

### 4.9 What metadata do you store?
- **Say:** "Document id, filename, chunk position, page list and chunking configuration. It supports filtering, citations and evaluation."
- **Detail:** Chroma holds a copy of it. SQLite's `chunks` table is the source of truth and also has the token count.
- **Example:** The Playground filters to one document with `{"document_id": {"$in": [...]}}`.
- **Follow-up:** *"Can users filter by date or department?"* Not now. Only by document. It would need new metadata fields and UI.

### 4.10 How are document and chunk ids made?
- **Say:** "A document gets a random UUID. A chunk id is a hash of the document, the chunking configuration and its position, so the same input always gives the same id."
- **Detail:** Separately, a SHA-256 of the file's bytes detects duplicate uploads, backed by a unique constraint.
- **Example:** Re-indexing replaces the same chunk ids rather than adding copies.
- **Follow-up:** *"What if two people upload the same file at once?"* The unique constraint rejects the second insert, and the code returns it as a duplicate.

### 4.11 What happens when a chunk spans pages?
- **Say:** "It lists every page it overlaps, and the citation shows a range such as 'pp. 3–4'."
- **Detail:** Pages are joined with one newline. They were first joined with a blank line, which is the splitter's strongest separator, so chunks could never cross large pages. Tests found that.
- **Example:** On my PDF, 18 of the 28 large chunks cover more than one page.
- **Follow-up:** *"Isn't that vague?"* Yes, for large chunks. Finding the cited sentence inside the chunk would allow a precise page.

### 4.12 What is parent-child retrieval? Do you use it?
- **Say:** "You search small chunks for precision, then give the model the larger section around them. It isn't implemented here, but it suits what I measured."
- **Detail:** It needs a parent id on each child, and removal of duplicate parents before building the context.
- **Example:** Match the 300-character refund sentence, and send the whole refund section.
- **Follow-up:** *"What would you change in this code?"* Add a parent reference to `Chunk`, and expand the results between `retrieve()` and `build_context()`.

### 4.13 How does your system handle tables?
- **Say:** "Poorly, and my benchmark shows it. Tables become plain lines of text, so a row loses its meaning."
- **Detail:** "Batch Size 32 32" doesn't say that the two numbers are for ResNet-50 and Swin. With fixed chunks, the questions about batch size, epochs and hardware were all missed.
- **Example:** Better: turn each row into a sentence, such as "ResNet-50 used a batch size of 32".
- **Follow-up:** *"How would you do that?"* PyMuPDF has table detection. I would write rows as text with their headers, then measure the same 45 questions again.
