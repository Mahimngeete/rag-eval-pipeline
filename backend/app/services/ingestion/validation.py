"""Upload validation: filenames, size, and *content* (not just extensions).

Every check raises an :class:`AppError` with a specific ``code`` so the UI can tell
the user exactly why a file was rejected:

* ``unsupported_format``   - extension not in the allowlist
* ``empty_file``           - zero bytes, or no text content at all
* ``file_too_large``       - over the configured limit
* ``content_mismatch``     - bytes don't match the claimed type (e.g. a .pdf that is a ZIP)
* ``corrupted_file``       - right type, but cannot be opened/parsed
* ``encrypted_file``       - password-protected PDF
* ``binary_content``       - a .txt/.md that is actually binary
"""

from __future__ import annotations

import io
import re
import unicodedata
import zipfile
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath

from app.core.errors import (
    PayloadTooLargeError,
    UnsupportedMediaError,
    ValidationFailedError,
)
from app.services.ingestion.loaders.text import decode_text

_WINDOWS_RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}
_UNSAFE_CHARS = re.compile(r"[^\w.\- ()]+", re.UNICODE)
MAX_FILENAME_LEN = 150
# A DOCX is a ZIP; refuse archives that expand absurdly (zip bombs).
MAX_DOCX_UNCOMPRESSED_BYTES = 300 * 1024 * 1024
MAX_DOCX_RATIO = 100


@dataclass(frozen=True)
class ValidatedFile:
    file_type: str  # pdf | docx | txt | md
    extension: str  # ".pdf" ...
    safe_filename: str
    size_bytes: int


def sanitize_filename(name: str) -> str:
    """Make a display/storage-safe filename. Never trusted as a path.

    Strips directory components (both separators), control characters, unsafe
    characters and Windows reserved names; keeps Unicode letters.
    """
    name = unicodedata.normalize("NFKC", name or "")
    # Drop any directory components from either path style.
    name = PureWindowsPath(PurePosixPath(name.replace("\\", "/")).name).name
    name = "".join(ch for ch in name if unicodedata.category(ch)[0] != "C")
    name = re.sub(r"_+", "_", _UNSAFE_CHARS.sub("_", name))
    stem, dot, ext = name.rpartition(".")
    if not dot:
        stem, ext = name, ""
    stem, ext = stem.strip(" ._"), ext.strip(" ._")
    if stem.upper() in _WINDOWS_RESERVED:
        stem = f"_{stem}"
    stem = stem[: MAX_FILENAME_LEN - len(ext) - 1] or "document"
    return f"{stem}.{ext}" if ext else stem


def extension_of(name: str) -> str:
    suffix = PurePosixPath((name or "").replace("\\", "/")).suffix.lower()
    return suffix


def _check_pdf(data: bytes) -> None:
    if b"%PDF-" not in data[:1024]:
        raise UnsupportedMediaError(
            "File has a .pdf extension but is not a PDF", code="content_mismatch"
        )
    import pymupdf

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # pymupdf raises FileDataError / RuntimeError variants
        raise ValidationFailedError(
            "The PDF is corrupted and cannot be opened",
            code="corrupted_file",
            details={"reason": type(exc).__name__},
        ) from exc
    try:
        if doc.needs_pass:
            raise ValidationFailedError(
                "The PDF is password-protected; remove the password and upload again",
                code="encrypted_file",
            )
        if doc.page_count == 0:
            raise ValidationFailedError("The PDF has no pages", code="empty_file")
    finally:
        doc.close()


def _check_docx(data: bytes) -> None:
    if not data.startswith(b"PK\x03\x04"):
        raise UnsupportedMediaError(
            "File has a .docx extension but is not a Word document", code="content_mismatch"
        )
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = set(zf.namelist())
            if "word/document.xml" not in names or "[Content_Types].xml" not in names:
                raise UnsupportedMediaError(
                    "The archive is not a Word (.docx) document", code="content_mismatch"
                )
            total = sum(i.file_size for i in zf.infolist())
            if total > MAX_DOCX_UNCOMPRESSED_BYTES or total > MAX_DOCX_RATIO * max(len(data), 1):
                raise ValidationFailedError(
                    "The document expands to an unsafe size", code="corrupted_file"
                )
            if zf.testzip() is not None:
                raise ValidationFailedError("The Word document is corrupted", code="corrupted_file")
    except zipfile.BadZipFile as exc:
        raise ValidationFailedError(
            "The Word document is corrupted", code="corrupted_file"
        ) from exc


def _check_text(data: bytes) -> None:
    if data[:5] == b"%PDF-" or data.startswith(b"PK\x03\x04"):
        raise UnsupportedMediaError(
            "File content is a PDF/ZIP but the extension says text", code="content_mismatch"
        )
    text, _encoding = decode_text(data)  # raises binary_content
    if not text.strip():
        raise ValidationFailedError("The file contains no text", code="empty_file")


_CHECKS = {
    ".pdf": ("pdf", _check_pdf),
    ".docx": ("docx", _check_docx),
    ".txt": ("txt", _check_text),
    ".md": ("md", _check_text),
    ".markdown": ("md", _check_text),
}


def validate_upload(
    filename: str, data: bytes, *, max_bytes: int, allowed_extensions: list[str]
) -> ValidatedFile:
    ext = extension_of(filename)
    allowed = {e.lower() for e in allowed_extensions}
    if ext not in allowed or ext not in _CHECKS:
        raise UnsupportedMediaError(
            f"Unsupported file type '{ext or '(none)'}'",
            code="unsupported_format",
            details={"allowed": sorted(allowed & set(_CHECKS))},
        )
    if len(data) == 0:
        raise ValidationFailedError("The file is empty", code="empty_file")
    if len(data) > max_bytes:
        raise PayloadTooLargeError(
            f"File exceeds the {max_bytes // (1024 * 1024)} MB limit",
            code="file_too_large",
            details={"max_bytes": max_bytes, "size_bytes": len(data)},
        )
    file_type, check = _CHECKS[ext]
    check(data)
    return ValidatedFile(
        file_type=file_type,
        extension=ext,
        safe_filename=sanitize_filename(filename),
        size_bytes=len(data),
    )
