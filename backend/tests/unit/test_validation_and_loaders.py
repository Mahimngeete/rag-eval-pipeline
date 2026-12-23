from __future__ import annotations

import pytest

from app.core.errors import AppError
from app.services.ingestion.loaders import load_document
from app.services.ingestion.validation import sanitize_filename, validate_upload
from tests.fixtures.builders import make_docx, make_pdf, make_zip

EXTS = [".pdf", ".txt", ".docx", ".md"]
MB = 1024 * 1024


def _validate(name: str, data: bytes, max_bytes: int = MB):
    return validate_upload(name, data, max_bytes=max_bytes, allowed_extensions=EXTS)


def _code(name: str, data: bytes, **kw) -> str:
    with pytest.raises(AppError) as ei:
        _validate(name, data, **kw)
    return ei.value.code


# --- filenames ---------------------------------------------------------------
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("../../etc/passwd.txt", "passwd.txt"),
        ("C:\\Windows\\System32\\evil.pdf", "evil.pdf"),
        ("..\\..\\secret.md", "secret.md"),
        ("CON.txt", "_CON.txt"),
        ("nul", "_nul"),
        ("résumé 2024 (final).pdf", "résumé 2024 (final).pdf"),
        ('bad<>:"|?*name.pdf', "bad_name.pdf"),
        ("tab\tand\x00null.txt", "tabandnull.txt"),
        ("....pdf", "document.pdf"),
        ("", "document"),
    ],
)
def test_sanitize_filename(raw, expected):
    assert sanitize_filename(raw) == expected


def test_sanitize_filename_truncates_long_names_keeping_extension():
    out = sanitize_filename("a" * 400 + ".pdf")
    assert out.endswith(".pdf") and len(out) <= 150


# --- validation ------------------------------------------------------------------
def test_valid_files_pass_and_report_type():
    assert _validate("a.pdf", make_pdf(["hello"])).file_type == "pdf"
    assert _validate("a.docx", make_docx(["hello"])).file_type == "docx"
    assert _validate("a.md", b"# Title\n\ntext").file_type == "md"


def test_unsupported_extension():
    assert _code("image.png", b"\x89PNG....") == "unsupported_format"
    assert _code("noext", b"hello") == "unsupported_format"


def test_empty_file():
    assert _code("a.txt", b"") == "empty_file"
    assert _code("a.txt", b"   \n\t ") == "empty_file"


def test_too_large():
    assert _code("a.txt", b"x" * 200, max_bytes=100) == "file_too_large"


def test_content_must_match_extension():
    assert _code("fake.pdf", b"just some text") == "content_mismatch"
    assert _code("fake.docx", b"%PDF-1.4 ...") == "content_mismatch"
    assert _code("fake.txt", make_pdf(["x"])) == "content_mismatch"
    assert _code("archive.docx", make_zip({"readme.txt": b"hi"})) == "content_mismatch"


def test_corrupted_pdf():
    assert _code("broken.pdf", b"%PDF-1.7\n garbage garbage") == "corrupted_file"


def test_corrupted_docx():
    data = make_docx(["hello"])
    assert _code("broken.docx", data[: len(data) // 2]) == "corrupted_file"


def test_encrypted_pdf():
    assert _code("locked.pdf", make_pdf(["secret"], encrypt_password="pw")) == "encrypted_file"


def test_binary_disguised_as_text():
    assert _code("data.txt", bytes(range(256)) * 4) == "binary_content"


# --- loaders ---------------------------------------------------------------------
def test_pdf_loader_keeps_page_numbers_and_flags_empty_and_image_pages():
    data = make_pdf(["First page text", None, None, "Fourth page"], image_pages={3})
    doc = load_document("pdf", data)
    assert doc.paginated
    assert [p.page_number for p in doc.pages] == [1, 2, 3, 4]
    assert "First page text" in doc.pages[0].text
    assert doc.pages[1].text.strip() == "" and doc.pages[1].image_count == 0
    assert doc.pages[2].text.strip() == "" and doc.pages[2].image_count == 1
    assert "Fourth page" in doc.pages[3].text


def test_docx_loader_keeps_paragraph_and_table_order():
    data = make_docx(
        ["Intro paragraph.", "After table."],
        table=[["Plan", "Price"], ["Pro", "$10"]],
        table_after=0,
    )
    doc = load_document("docx", data)
    assert not doc.paginated and len(doc.pages) == 1
    text = doc.pages[0].text
    assert text.index("Intro") < text.index("Plan | Price") < text.index("After table")
    assert "Pro | $10" in text


@pytest.mark.parametrize(
    ("data", "encoding_prefix"),
    [
        ("Ünïcödé text ✓".encode(), "utf"),
        ("\ufeffBOM text".encode(), "utf"),
        ("UTF-16 text ✓".encode("utf-16"), "utf"),
        ("Café déjà vu, naïve façade — résumé".encode("cp1252"), "cp"),
    ],
)
def test_text_loader_decodes_encodings(data, encoding_prefix):
    doc = load_document("txt", data)
    assert "\ufeff" not in doc.pages[0].text
    assert doc.metadata["encoding"].lower().replace("_", "").startswith(encoding_prefix)
    assert doc.pages[0].text.strip()
