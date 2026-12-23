from __future__ import annotations

from pathlib import Path

from tests.fixtures.builders import make_docx, make_pdf

PDF = "application/pdf"


def _upload(client, *files):
    return client.post(
        "/api/documents/upload",
        files=[("files", (name, data, mime)) for name, data, mime in files],
    )


def _report_pdf(n: int = 4) -> bytes:
    bodies = [
        "\n".join(
            f"Section {p}.{i}: the refund window for plan {p} is {p * 10} days."
            for i in range(1, 8)
        )
        for p in range(1, n + 1)
    ]
    return make_pdf(bodies, header="ACME Policy Handbook", footer="Page {n} of {total}")


# --- upload & processing ----------------------------------------------------------
def test_upload_pdf_is_processed_with_pages_and_headers_removed(client):
    r = _upload(client, ("handbook.pdf", _report_pdf(), PDF))
    assert r.status_code == 200
    res = r.json()["results"][0]
    assert res["status"] == "created" and res["job_id"]
    doc = res["document"]
    assert doc["status"] == "processed" and doc["page_count"] == 4 and doc["paginated"] is True
    assert doc["metadata"]["extraction"]["removed_header_footer_lines"] == 8

    pages = client.get(f"/api/documents/{doc['id']}/pages", params={"include_raw": True}).json()
    p2 = pages["pages"][1]
    assert p2["page_number"] == 2
    assert "ACME Policy Handbook" in p2["raw_text"]  # raw kept for debugging
    assert "ACME Policy Handbook" not in p2["clean_text"]
    assert p2["removed_lines"] == ["ACME Policy Handbook", "Page 2 of 4"]
    assert p2["char_start"] < p2["char_end"]
    # Without include_raw, raw text is not sent.
    assert client.get(f"/api/documents/{doc['id']}/pages").json()["pages"][0]["raw_text"] is None


def test_multi_upload_reports_each_file_outcome(client):
    pdf = _report_pdf(3)
    r = _upload(
        client,
        ("a.pdf", pdf, PDF),
        ("same-content.pdf", pdf, PDF),  # duplicate within the batch
        ("notes.md", b"# Notes\n\nSome markdown text.", "text/markdown"),
        ("photo.png", b"\x89PNG\r\n", "image/png"),
        ("fake.pdf", b"hello", PDF),
    )
    body = r.json()
    statuses = [
        (x["filename"], x["status"], (x["error"] or {}).get("code")) for x in body["results"]
    ]
    assert statuses == [
        ("a.pdf", "created", None),
        ("same-content.pdf", "duplicate", "duplicate_file"),
        ("notes.md", "created", None),
        ("photo.png", "rejected", "unsupported_format"),
        ("fake.pdf", "rejected", "content_mismatch"),
    ]
    assert (body["created"], body["duplicates"], body["rejected"]) == (2, 1, 2)
    dup = body["results"][1]["document"]
    assert dup["id"] == body["results"][0]["document"]["id"]  # points at the original


def test_duplicate_across_uploads(client):
    data = make_docx(["Hello world paragraph."])
    first = _upload(client, ("x.docx", data, "application/octet-stream")).json()["results"][0]
    second = _upload(client, ("y.docx", data, "application/octet-stream")).json()["results"][0]
    assert second["status"] == "duplicate" and second["document"]["id"] == first["document"]["id"]
    assert len(client.get("/api/documents").json()) == 1


def test_scanned_pdf_fails_with_clear_ocr_message(client):
    data = make_pdf([None, None], image_pages={1, 2})
    doc = _upload(client, ("scan.pdf", data, PDF)).json()["results"][0]["document"]
    assert doc["status"] == "failed"
    assert "scanned" in doc["error"] and "OCR is not supported" in doc["error"]
    assert doc["warnings"][0]["code"] == "image_only_pages"
    assert doc["warnings"][0]["pages"] == [1, 2]
    # Not chunkable.
    r = client.post(f"/api/chunks/{doc['id']}/preview", json={"strategy": "fixed"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "document_not_ready"


def test_partially_scanned_pdf_is_processed_with_warnings(client):
    data = make_pdf(["Real text on page one.", None, "Page three text.", None], image_pages={2})
    doc = _upload(client, ("mixed.pdf", data, PDF)).json()["results"][0]["document"]
    assert doc["status"] == "processed_with_warnings"
    codes = {w["code"]: w for w in doc["warnings"]}
    assert (
        codes["image_only_pages"]["pages"] == [2]
        and codes["image_only_pages"]["severity"] == "warning"
    )
    assert codes["blank_pages"]["pages"] == [4] and codes["blank_pages"]["severity"] == "info"
    pages = client.get(f"/api/documents/{doc['id']}/pages").json()["pages"]
    assert pages[1]["image_only"] is True and pages[1]["char_start"] is None


def test_corrupted_and_empty_files_rejected(client):
    r = _upload(
        client, ("broken.pdf", b"%PDF-1.7\nnot really", PDF), ("empty.txt", b"", "text/plain")
    )
    codes = [x["error"]["code"] for x in r.json()["results"]]
    assert codes == ["corrupted_file", "empty_file"]
    assert client.get("/api/documents").json() == []


def test_oversized_file_rejected(client, settings):
    big = b"a" * (settings.max_upload_bytes + 10)
    res = _upload(client, ("big.txt", big, "text/plain")).json()["results"][0]
    assert res["status"] == "rejected" and res["error"]["code"] == "file_too_large"


def test_unsafe_filename_is_sanitised_and_never_used_as_path(client, settings):
    r = _upload(client, ("../../../evil.txt", b"plain text content", "text/plain"))
    doc = r.json()["results"][0]["document"]
    assert doc["filename"] == "evil.txt" and doc["original_filename"] == "../../../evil.txt"
    stored = list(Path(settings.upload_dir).iterdir())
    assert [p.name for p in stored] == [f"{doc['id']}.txt"]
    assert not (Path(settings.data_dir).parent / "evil.txt").exists()


def test_unicode_text_document_round_trip(client):
    text = "Ünïcödé — x² ≤ ∑ αᵢ\r\nSecond\x07 line ✓"  # \x07 stripped; a NUL would mean binary
    doc = _upload(client, ("u.txt", text.encode("utf-16"), "text/plain")).json()
    doc = doc["results"][0]["document"]
    pages = client.get(f"/api/documents/{doc['id']}/pages").json()["pages"]
    assert pages[0]["clean_text"] == "Ünïcödé — x² ≤ ∑ αᵢ\nSecond line ✓"


def test_original_file_download_and_404s(client):
    data = _report_pdf(1)
    doc = _upload(client, ("one.pdf", data, PDF)).json()["results"][0]["document"]
    r = client.get(f"/api/documents/{doc['id']}/file")
    assert r.status_code == 200 and r.content == data
    assert r.headers["content-type"] == PDF
    missing = client.get("/api/documents/does-not-exist")
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "not_found"


def test_reprocess_and_delete(client, settings):
    doc = _upload(client, ("r.pdf", _report_pdf(3), PDF)).json()["results"][0]["document"]
    stored = client.post(f"/api/chunks/{doc['id']}", json={"strategy": "fixed"}).json()
    assert stored["chunk_count"] > 0

    r = client.post(f"/api/documents/{doc['id']}/process")
    assert r.status_code == 202
    assert client.get(f"/api/documents/{doc['id']}").json()["status"] == "processed"
    # Reprocessing invalidates chunks derived from the old text.
    assert client.get(f"/api/chunks/{doc['id']}").json()["configs"] == []

    assert client.delete(f"/api/documents/{doc['id']}").status_code == 204
    assert client.get(f"/api/documents/{doc['id']}").status_code == 404
    assert list(Path(settings.upload_dir).iterdir()) == []


def test_too_many_files(client, settings):
    files = [
        (f"f{i}.txt", f"text {i}".encode(), "text/plain")
        for i in range(settings.max_files_per_upload + 1)
    ]
    r = _upload(client, *files)
    assert r.status_code == 422 and r.json()["error"]["code"] == "too_many_files"
