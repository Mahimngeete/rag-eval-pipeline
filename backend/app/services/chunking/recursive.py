"""Fixed-size and large-chunk strategies (LangChain RecursiveCharacterTextSplitter).

The splitter returns strings; we recover each chunk's exact offset in the source
text so page mapping is precise. Because overlap is bounded by ``chunk_overlap``,
the next chunk always starts at or after ``prev_end - chunk_overlap``, which keeps
the search from matching an earlier duplicate passage.
"""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.services.chunking.source import ChunkDraft, SourceText, make_drafts


def locate_chunks(text: str, chunks: list[str], chunk_overlap: int) -> list[tuple[int, int]]:
    offsets: list[tuple[int, int]] = []
    prev_start, prev_end = -1, 0
    for chunk in chunks:
        lower = max(prev_start + 1, prev_end - chunk_overlap, 0)
        idx = text.find(chunk, lower)
        if idx == -1:  # defensive: should not happen with keep_separator / strip semantics
            idx = text.find(chunk, prev_start + 1)
        if idx == -1:
            raise RuntimeError("could not locate chunk in source text")
        offsets.append((idx, idx + len(chunk)))
        prev_start, prev_end = idx, idx + len(chunk)
    return offsets


def split_recursive(
    source: SourceText, *, chunk_size: int, chunk_overlap: int, separators: list[str]
) -> list[ChunkDraft]:
    if not source.text:
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
        keep_separator="end",  # sentence punctuation stays with the sentence it ends
        strip_whitespace=True,
        length_function=len,
    )
    chunks = [c for c in splitter.split_text(source.text) if c.strip()]
    return make_drafts(source, locate_chunks(source.text, chunks, chunk_overlap))
