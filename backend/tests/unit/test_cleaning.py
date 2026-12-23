from __future__ import annotations

from app.services.ingestion.cleaning import (
    HeaderFooterConfig,
    basic_clean,
    clean_pages,
    normalize_unicode,
    normalize_whitespace,
    remove_control_chars,
    remove_repeated_headers_footers,
)


# --- unicode / symbols -------------------------------------------------------
def test_nfc_composes_combining_characters():
    assert normalize_unicode("café") == "café"


def test_ligatures_expanded_and_exotic_spaces_normalised():
    assert normalize_unicode("ﬁnal deﬂection") == "final deflection"


def test_math_and_technical_symbols_are_preserved():
    text = "x² + y³ ≤ ∑ᵢ αᵢ·βᵢ, ∫₀¹ f(x)dx ≈ ½, λ → ∞, ±5 µm, H₂O, ≠ ∈ ∀ ∃ √ ∂"
    assert clean_pages([text]).pages == [text]


def test_non_latin_scripts_and_joiners_survive():
    text = "日本語のテキスト。Ελληνικά. العربية. हिन्दी‍. می‌خواهم"
    assert clean_pages([text]).pages == [text]  # ZWJ/ZWNJ are meaningful, kept


def test_invisible_characters_removed():
    assert normalize_unicode("in​vis­ible﻿") == "invisible"


# --- control chars / line breaks / whitespace ----------------------------------
def test_control_characters_removed_but_newlines_and_tabs_kept():
    assert remove_control_chars("a\x00b\x07c\n\td\x1b") == "abc\n\td"


def test_form_feed_becomes_newline():
    assert remove_control_chars("page1\fpage2") == "page1\npage2"


def test_line_breaks_normalised():
    assert basic_clean("a\r\nb\rc") == "a\nb\nc"


def test_whitespace_collapses_internal_runs_but_keeps_indentation():
    text = "def f():\n    return  1    +   2   \n\n\n\n\nnext"
    assert normalize_whitespace(text) == "def f():\n    return 1 + 2\n\nnext"


def test_paragraph_structure_preserved():
    text = "Heading\n\nParagraph one line one\nline two.\n\nParagraph two."
    assert clean_pages([text]).pages == [text]


# --- headers / footers ----------------------------------------------------------
def _pages(
    n: int,
    header: str | None = "ACME Corp — Annual Report 2024",
    footer: str | None = "Page {n} of {total}",
) -> list[str]:
    out = []
    for i in range(1, n + 1):
        lines = []
        if header:
            lines.append(header)
        topic = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"][i % 8]
        lines += [
            f"Unique body content for page {i} about topic {topic}.",
            f"More discussion of {topic} follows here.",
        ]
        if footer:
            lines.append(footer.format(n=i, total=n))
        out.append("\n".join(lines))
    return out


def test_repeated_header_and_numbered_footer_removed():
    res = remove_repeated_headers_footers(_pages(5))
    for i, page in enumerate(res.pages, start=1):
        assert "ACME Corp" not in page
        assert "Page" not in page
        assert f"page {i}" in page  # body intact
    assert res.removed[2] == ["ACME Corp — Annual Report 2024", "Page 3 of 5"]


def test_bare_page_numbers_removed_when_repeated():
    pages = [f"Body text {i} with content.\nSecond line.\n{i}" for i in range(1, 6)]
    res = remove_repeated_headers_footers(pages)
    assert all(not p.rstrip().endswith(str(i)) for i, p in enumerate(res.pages, start=1))


def test_too_few_pages_means_no_detection():
    res = remove_repeated_headers_footers(_pages(2))
    assert all("ACME Corp" in p for p in res.pages)


def test_line_on_minority_of_pages_is_kept():
    pages = _pages(6, header=None, footer=None)
    pages[0] = "Introduction\n" + pages[0]
    res = remove_repeated_headers_footers(pages)
    assert res.pages[0].startswith("Introduction")


def test_repeated_line_outside_header_zone_is_kept():
    # A sentence repeated mid-page on every page is content, not a header.
    pages = [
        f"Top {i}\nA\nB\nC\nRepeated disclaimer sentence.\nD\nE\nF\nBottom {i}x"
        for i in range(1, 6)
    ]
    res = remove_repeated_headers_footers(pages, HeaderFooterConfig(zone_lines=2))
    assert all("Repeated disclaimer sentence." in p for p in res.pages)


def test_numbered_body_lines_are_not_mistaken_for_headers():
    # Regression: digit-insensitive matching once deleted templated body text like this.
    pages = [
        "\n".join(
            f"Page {p} line {i} explains refund rule number {p * 10 + i} in detail."
            for i in range(1, 9)
        )
        for p in range(1, 6)
    ]
    res = remove_repeated_headers_footers(pages)
    assert res.pages == pages and all(r == [] for r in res.removed)


def test_short_numbered_list_items_repeated_within_zone_are_kept():
    # "Item # apples" occurs 3x in each page's top zone -> templated content, not a header.
    pages = [
        f"Item 1 apples\nItem 2 apples\nItem 3 apples\nRecipe {i} body {'x' * i}."
        for i in range(1, 6)
    ]
    res = remove_repeated_headers_footers(pages)
    assert all(p.startswith("Item 1 apples\nItem 2 apples") for p in res.pages)


def test_identical_line_on_every_page_top_is_a_header():
    pages = [
        f"CONFIDENTIAL DRAFT\nBody of page {i} talks about {'abcde'[i - 1]}." for i in range(1, 6)
    ]
    res = remove_repeated_headers_footers(pages)
    assert all(not p.startswith("CONFIDENTIAL") for p in res.pages)


def test_empty_pages_do_not_break_detection():
    pages = _pages(5)
    pages.insert(2, "")
    res = remove_repeated_headers_footers(pages)
    assert res.pages[2] == ""
    assert all("ACME Corp" not in p for p in res.pages)


def test_clean_pages_can_skip_header_detection_for_unpaginated_docs():
    pages = _pages(5)
    assert clean_pages(pages, detect_headers_footers=False).pages[0].startswith("ACME")
