"""Embedding-based semantic chunking, provider-independent.

Algorithm (same idea as LangChain's SemanticChunker, but offset-preserving so
page mapping stays exact):

1. Segment the source text into sentences with character offsets.
2. Embed each sentence together with ``buffer_size`` neighbours on each side.
3. Cosine distance between consecutive windows.
4. Threshold = percentile / mean+k·std / mean+k·IQR of the distances.
5. Split after sentence *i* where distance_i > threshold.
6. Merge chunks shorter than ``min_chunk_chars``; split chunks longer than
   ``max_chunk_chars`` with the recursive splitter (still offset-exact).

Works with any :class:`EmbeddingProvider` - Gemini, FastEmbed, Sentence-Transformers
or the deterministic fake used in tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.services.chunking.params import SemanticParams
from app.services.chunking.recursive import locate_chunks
from app.services.chunking.sentences import split_sentences
from app.services.chunking.source import ChunkDraft, SourceText, make_drafts
from app.services.embeddings.base import EmbeddingProvider


@dataclass
class SemanticDiagnostics:
    """Exposed to the Chunk Explorer so users can see *why* boundaries were placed."""

    sentence_count: int
    distances: list[float]
    threshold: float | None
    breakpoints: list[int]  # sentence indices after which a chunk ends


def _threshold(d: np.ndarray, kind: str, amount: float) -> float:
    if kind == "percentile":
        return float(np.percentile(d, amount))
    if kind == "standard_deviation":
        return float(d.mean() + amount * d.std())
    if kind == "interquartile":
        q1, q3 = np.percentile(d, [25, 75])
        return float(d.mean() + amount * (q3 - q1))
    raise ValueError(f"unknown threshold type {kind!r}")


def _cosine_distances(vectors: list[list[float]]) -> np.ndarray:
    m = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    m = m / norms
    sims = np.einsum("ij,ij->i", m[:-1], m[1:])
    return 1.0 - np.clip(sims, -1.0, 1.0)


def _merge_small(groups: list[tuple[int, int]], min_chars: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    pending: tuple[int, int] | None = None
    for g in groups:
        if pending is not None:
            g = (pending[0], g[1])
            pending = None
        if g[1] - g[0] < min_chars:
            pending = g
        else:
            out.append(g)
    if pending is not None:  # trailing small group joins the previous one
        if out:
            out[-1] = (out[-1][0], pending[1])
        else:
            out.append(pending)
    return out


def _split_large(text: str, groups: list[tuple[int, int]], max_chars: int) -> list[tuple[int, int]]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chars, chunk_overlap=0, keep_separator="end", strip_whitespace=True
    )
    out: list[tuple[int, int]] = []
    for start, end in groups:
        if end - start <= max_chars:
            out.append((start, end))
            continue
        sub = text[start:end]
        parts = [p for p in splitter.split_text(sub) if p.strip()]
        out.extend((start + a, start + b) for a, b in locate_chunks(sub, parts, 0))
    return out


def split_semantic(
    source: SourceText, params: SemanticParams, provider: EmbeddingProvider
) -> tuple[list[ChunkDraft], SemanticDiagnostics]:
    text = source.text
    sentences = split_sentences(text)
    if not sentences:
        return [], SemanticDiagnostics(0, [], None, [])

    if len(sentences) == 1:
        groups = [sentences[0]]
        diag = SemanticDiagnostics(1, [], None, [])
    else:
        b = params.buffer_size
        windows = [
            text[sentences[max(0, i - b)][0] : sentences[min(len(sentences) - 1, i + b)][1]]
            for i in range(len(sentences))
        ]
        vectors = provider.embed_documents(windows)
        if len(vectors) != len(windows):
            raise RuntimeError("embedding provider returned a different number of vectors")
        dist = _cosine_distances(vectors)
        thr = _threshold(dist, params.breakpoint_threshold_type, params.breakpoint_threshold_amount)
        breakpoints = [i for i, d in enumerate(dist) if d > thr]

        groups, start_idx = [], 0
        for bp in [*breakpoints, len(sentences) - 1]:
            groups.append((sentences[start_idx][0], sentences[bp][1]))
            start_idx = bp + 1
        groups = [g for g in groups if g[1] > g[0]]
        diag = SemanticDiagnostics(
            len(sentences), [round(float(x), 4) for x in dist], round(thr, 4), breakpoints
        )

    groups = _merge_small(groups, params.min_chunk_chars)
    groups = _split_large(text, groups, params.max_chunk_chars)
    return make_drafts(source, groups), diag
