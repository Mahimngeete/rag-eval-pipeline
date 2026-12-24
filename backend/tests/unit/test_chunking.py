from __future__ import annotations

import time

import pytest

from app.services.chunking.params import FixedParams, SemanticParams, resolve_params
from app.services.chunking.recursive import locate_chunks, split_recursive
from app.services.chunking.semantic import split_semantic
from app.services.chunking.sentences import split_sentences
from app.services.chunking.service import chunking_config_id
from app.services.chunking.source import PAGE_SEPARATOR, build_source_text
from app.services.embeddings.base import EmbeddingProvider, EmbeddingSpec
from tests.fakes.providers import HashingEmbeddingProvider


def _assert_exact(source, chunks):
    """The core page-mapping invariants every strategy must satisfy."""
    for c in chunks:
        assert c.text == source.text[c.char_start : c.char_end]
        assert c.pages == source.pages_for(c.char_start, c.char_end)
        assert c.pages, "every chunk must map to at least one page"
        assert c.page_start == min(c.pages) and c.page_end == max(c.pages)


# --- source text / page spans ---------------------------------------------------
def test_page_spans_and_empty_pages_skipped():
    src = build_source_text([(1, "alpha"), (2, ""), (3, "   "), (4, "omega")])
    assert src.text == "alpha" + PAGE_SEPARATOR + "omega"
    assert [(s.page_number, s.start, s.end) for s in src.spans] == [(1, 0, 5), (4, 6, 11)]
    assert src.pages_for(0, 5) == [1]
    assert src.pages_for(3, 9) == [1, 4]  # spans the boundary
    assert src.pages_for(5, 6) == []  # only the separator


# --- recursive (fixed / large) ---------------------------------------------------
def _pages_text(n: int, sentences_per_page: int = 12) -> list[tuple[int, str]]:
    # Two sentences per line, like real PDF extraction (a line break on most lines).
    def page(p: int) -> str:
        sents = [
            f"Page {p} sentence {s} discusses item {p * 100 + s}."
            for s in range(sentences_per_page)
        ]
        return "\n".join(" ".join(sents[i : i + 2]) for i in range(0, len(sents), 2))

    return [(p, page(p)) for p in range(1, n + 1)]


def test_fixed_chunks_are_exact_slices_with_correct_pages():
    src = build_source_text(_pages_text(4))
    chunks = split_recursive(
        src, chunk_size=400, chunk_overlap=100, separators=FixedParams().separators
    )
    assert len(chunks) > 4
    _assert_exact(src, chunks)
    assert all(len(c.text) <= 400 for c in chunks)
    multi = [c for c in chunks if len(c.pages) > 1]
    assert multi, "with these sizes some chunk must straddle a page boundary"
    for c in multi:
        assert c.pages == list(range(c.page_start, c.page_end + 1))


def test_chunk_spanning_page_boundary_reports_both_pages():
    src = build_source_text([(7, "End of page seven."), (8, "Start of page eight.")])
    chunks = split_recursive(src, chunk_size=1000, chunk_overlap=0, separators=["\n\n", " "])
    assert len(chunks) == 1 and chunks[0].pages == [7, 8]


def test_text_is_fully_covered_in_order():
    src = build_source_text(_pages_text(3))
    chunks = split_recursive(src, chunk_size=200, chunk_overlap=0, separators=[". ", " ", ""])
    starts = [c.char_start for c in chunks]
    assert starts == sorted(starts)
    squash = lambda s: s.replace(" ", "").replace("\n", "")  # noqa: E731
    assert squash("".join(c.text for c in chunks)) == squash(src.text)  # nothing lost


def test_duplicate_passages_are_located_at_their_own_position():
    # Identical boilerplate on several pages must map to *each* page, not the first.
    para = "Standard disclaimer paragraph repeated verbatim on every page of this file."
    src = build_source_text([(p, para) for p in range(1, 5)])
    chunks = split_recursive(src, chunk_size=len(para), chunk_overlap=0, separators=["\n"])
    assert [c.pages for c in chunks] == [[1], [2], [3], [4]]
    _assert_exact(src, chunks)


def test_locate_chunks_with_overlap():
    text = "aaa bbb ccc ddd eee"
    offs = locate_chunks(text, ["aaa bbb", "bbb ccc", "ccc ddd eee"], chunk_overlap=4)
    assert offs == [(0, 7), (4, 11), (8, 19)]


def test_empty_source_gives_no_chunks():
    assert (
        split_recursive(build_source_text([]), chunk_size=100, chunk_overlap=0, separators=[" "])
        == []
    )


# --- params & config identity -------------------------------------------------------
def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        FixedParams(chunk_size=100, chunk_overlap=100)


def test_unknown_param_rejected():
    with pytest.raises(ValueError):
        resolve_params("fixed", {"chunk_sise": 10}, {})


def test_presets_merge_with_overrides():
    presets = {"chunking": {"fixed": {"chunk_size": 900, "chunk_overlap": 100}}}
    p = resolve_params("fixed", {"chunk_overlap": 50}, presets)
    assert (p.chunk_size, p.chunk_overlap) == (900, 50)


def test_config_id_depends_on_every_parameter():
    a = chunking_config_id("fixed", FixedParams().model_dump())
    b = chunking_config_id("fixed", FixedParams(chunk_overlap=121).model_dump())
    c = chunking_config_id("large", FixedParams().model_dump())
    assert len({a, b, c}) == 3
    assert a == chunking_config_id("fixed", FixedParams().model_dump())


# --- sentences --------------------------------------------------------------------
def test_sentence_split_respects_abbreviations_and_initials():
    text = "Dr. Smith met J. K. Rowling, e.g. at 3 p.m. today. She agreed! Next item?"
    spans = split_sentences(text)
    sents = [text[a:b] for a, b in spans]
    assert sents == [
        "Dr. Smith met J. K. Rowling, e.g. at 3 p.m. today.",
        "She agreed!",
        "Next item?",
    ]


def test_sentence_split_paragraphs_and_lists():
    text = "Intro line\n\nSteps:\n- first step\n- second step\n1. numbered"
    sents = [text[a:b] for a, b in split_sentences(text)]
    assert sents == ["Intro line", "Steps:", "- first step", "- second step", "1. numbered"]


# --- semantic ---------------------------------------------------------------------
# Bag-of-words fake embeddings measure word overlap, so each topic reuses its vocabulary.
TOPIC_A = (
    "Plants use sunlight and water for photosynthesis in green leaves. "
    "Green leaves of plants capture sunlight for photosynthesis. "
    "Photosynthesis in green plants turns sunlight and water into sugar. "
)
TOPIC_B = (
    "Investors sold bank shares as the stock market fell. "
    "The stock market fell and investors sold more bank shares. "
    "Bank shares fell as investors left the stock market. "
)


def _semantic_params(**kw) -> SemanticParams:
    base = {
        "embedding": {"provider": "fake", "model": "hashing"},
        "buffer_size": 0,
        "min_chunk_chars": 0,
        "breakpoint_threshold_type": "percentile",
        "breakpoint_threshold_amount": 75,
    }
    base.update(kw)
    return SemanticParams.model_validate(base)


def test_semantic_boundary_falls_between_topics():
    src = build_source_text([(1, TOPIC_A.strip()), (2, TOPIC_B.strip())])
    provider = HashingEmbeddingProvider(512)
    chunks, diag = split_semantic(src, _semantic_params(), provider)
    _assert_exact(src, chunks)
    assert diag.sentence_count == 6 and len(diag.distances) == 5
    assert 2 in diag.breakpoints, "largest shift is between sentence 3 (plants) and 4 (stocks)"
    # No chunk mixes the two topics.
    for c in chunks:
        assert not ("photosynthesis" in c.text.lower() and "investors" in c.text.lower())
    assert chunks[0].pages == [1] and chunks[-1].pages == [2]
    assert provider.calls == [6], "one batched embedding call, no per-sentence calls"


class _FixedVectors(EmbeddingProvider):
    """Any provider works: this one returns hand-picked vectors (forces exact breakpoints)."""

    def __init__(self, vectors):
        self._v = vectors

    @property
    def spec(self):
        return EmbeddingSpec("stub", "fixed", len(self._v[0]))

    def embed_documents(self, texts):
        assert len(texts) == len(self._v)
        return self._v

    def embed_query(self, text):
        return self._v[0]


def test_semantic_is_provider_independent_and_threshold_driven():
    text = "One. Two. Three. Four."
    src = build_source_text([(1, text)])
    vecs = [[1, 0], [1, 0.05], [0, 1], [0.05, 1]]  # big jump between sentence 2 and 3
    chunks, diag = split_semantic(
        src, _semantic_params(breakpoint_threshold_amount=50), _FixedVectors(vecs)
    )
    assert [c.text for c in chunks] == ["One. Two.", "Three. Four."]
    assert diag.breakpoints == [1]


def test_semantic_merges_small_and_splits_large_chunks():
    text = "One. Two. Three. Four."
    src = build_source_text([(1, text)])
    vecs = [[1, 0], [0, 1], [1, 0], [0, 1]]  # every gap is a boundary candidate
    small, _ = split_semantic(
        src, _semantic_params(min_chunk_chars=9, breakpoint_threshold_amount=0), _FixedVectors(vecs)
    )
    assert all(len(c.text) >= 9 for c in small)
    _assert_exact(src, small)

    long_text = " ".join(["Same topic sentence about plants and photosynthesis."] * 80)
    src2 = build_source_text([(1, long_text[:2000]), (2, long_text[2000:])])
    big, _ = split_semantic(
        src2, _semantic_params(max_chunk_chars=500), HashingEmbeddingProvider(64)
    )
    assert all(len(c.text) <= 500 for c in big)
    _assert_exact(src2, big)
    assert any(c.pages == [1, 2] for c in big) or {1, 2} <= {p for c in big for p in c.pages}


def test_semantic_single_sentence_and_empty():
    src = build_source_text([(3, "Only one sentence here")])
    chunks, diag = split_semantic(src, _semantic_params(), HashingEmbeddingProvider())
    assert len(chunks) == 1 and chunks[0].pages == [3] and diag.threshold is None
    assert (
        split_semantic(build_source_text([]), _semantic_params(), HashingEmbeddingProvider())[0]
        == []
    )


def test_semantic_rejects_provider_returning_wrong_count():
    class Broken(_FixedVectors):
        def embed_documents(self, texts):
            return self._v[:1]

    src = build_source_text([(1, "One. Two. Three.")])
    with pytest.raises(RuntimeError):
        split_semantic(src, _semantic_params(), Broken([[1, 0]] * 3))


def test_sentence_split_time_grows_linearly():
    """Regression: every sentence end re-scanned all text before it (45 s for 4000 sentences)."""
    text = "The quick brown fox jumps over the lazy dog near the river bank today. " * 4000
    t0 = time.perf_counter()
    spans = split_sentences(text)
    assert len(spans) == 4000
    assert time.perf_counter() - t0 < 5
