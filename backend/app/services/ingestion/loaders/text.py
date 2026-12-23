"""TXT / Markdown loader and robust text decoding."""

from __future__ import annotations

from charset_normalizer import from_bytes

from app.core.errors import UnsupportedMediaError
from app.services.ingestion.loaders.base import ExtractedDocument, ExtractedPage

# Fraction of control characters (excluding \t \n \r \f) above which we call it binary.
# Random binary decodes to ~12% control chars; a stray control char in a short real text
# file must not trip this. (A NUL byte always means binary.)
_MAX_CONTROL_RATIO = 0.05


def _looks_binary(text: str) -> bool:
    if "\x00" in text:
        return True
    if not text:
        return False
    ctrl = sum(1 for ch in text if ord(ch) < 32 and ch not in "\t\n\r\f")
    return ctrl / len(text) > _MAX_CONTROL_RATIO


def decode_text(data: bytes) -> tuple[str, str]:
    """Decode bytes to text. Tries UTF-8 (with/without BOM), UTF-16 BOM, then detection."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        candidates = [("utf-16", data)]
    else:
        candidates = [("utf-8-sig", data)]
    for enc, raw in candidates:
        try:
            text = raw.decode(enc)
            if not _looks_binary(text):
                return text, enc
        except UnicodeDecodeError:
            pass
    if b"\x00" not in data:
        best = from_bytes(data).best()
        if best is not None:
            text = str(best)
            if not _looks_binary(text):
                return text, best.encoding
    raise UnsupportedMediaError(
        "The file does not contain readable text (binary content)", code="binary_content"
    )


def load_text(data: bytes) -> ExtractedDocument:
    text, encoding = decode_text(data)
    return ExtractedDocument(
        pages=[ExtractedPage(page_number=1, text=text)],
        paginated=False,
        metadata={"encoding": encoding},
    )
