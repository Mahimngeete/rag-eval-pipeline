"""Generate test documents programmatically (no binary fixtures in the repo)."""

from __future__ import annotations

import io

import pymupdf
from docx import Document as DocxDocument


def make_pdf(
    pages: list[str | None],
    *,
    image_pages: set[int] | frozenset[int] = frozenset(),
    header: str | None = None,
    footer: str | None = None,
    encrypt_password: str | None = None,
) -> bytes:
    """Build a PDF. ``pages[i]`` is the body text of page i+1 (None = no text).

    ``image_pages`` (1-based) get an embedded image - with no text that's what a
    scanned page looks like. ``header``/``footer`` may contain ``{n}`` / ``{total}``.
    """
    doc = pymupdf.open()
    total = len(pages)
    for i, body in enumerate(pages, start=1):
        page = doc.new_page(width=595, height=842)
        if header:
            page.insert_text((50, 40), header.format(n=i, total=total), fontsize=9)
        if body:
            y = 90
            for line in body.split("\n"):
                page.insert_text((50, y), line, fontsize=10)
                y += 14
        if footer:
            page.insert_text((50, 815), footer.format(n=i, total=total), fontsize=9)
        if i in image_pages:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 32, 32), False)
            pix.clear_with(120)
            page.insert_image(pymupdf.Rect(100, 300, 400, 600), pixmap=pix)
    if encrypt_password:
        data = doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw=encrypt_password + "-owner",
            user_pw=encrypt_password,
        )
    else:
        data = doc.tobytes()
    doc.close()
    return data


def make_docx(
    paragraphs: list[str], table: list[list[str]] | None = None, table_after: int | None = None
) -> bytes:
    doc = DocxDocument()
    for i, p in enumerate(paragraphs):
        doc.add_paragraph(p)
        if table and table_after == i:
            t = doc.add_table(rows=len(table), cols=len(table[0]))
            for r, row in enumerate(table):
                for c, val in enumerate(row):
                    t.cell(r, c).text = val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def make_zip(files: dict[str, bytes]) -> bytes:
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return buf.getvalue()
