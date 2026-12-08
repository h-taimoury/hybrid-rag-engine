from pathlib import Path
from typing import Any

from app import main
from fastapi.testclient import TestClient


class _FakePgPool:
    def __init__(self, rows: dict[str, dict[str, Any]]) -> None:
        self._rows = rows

    async def fetchrow(self, _query: str, doc_id: str) -> dict[str, Any] | None:
        return self._rows.get(doc_id)


def test_get_document_pdf_streams_inline_pdf(tmp_path: Path, monkeypatch: Any) -> None:
    sample_bytes = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF\n"
    pdf_file = tmp_path / "bosch-bme680.pdf"
    pdf_file.write_bytes(sample_bytes)

    monkeypatch.setattr(main.settings, "pdfs_dir", str(tmp_path))
    monkeypatch.setattr(
        main.clients,
        "pg_pool",
        _FakePgPool({"bosch-bme680": {"filename": "bosch-bme680.pdf"}}),
    )

    client = TestClient(main.app)
    resp = client.get("/api/v1/documents/bosch-bme680/pdf")

    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    assert "inline" in resp.headers.get("content-disposition", "")
    assert resp.content == sample_bytes
    head_resp = client.head("/api/v1/documents/bosch-bme680/pdf")
    assert head_resp.status_code == 200
    assert head_resp.headers["content-type"] == "application/pdf"
    assert head_resp.content == b""


def test_get_document_pdf_rejects_invalid_slug(monkeypatch: Any) -> None:
    monkeypatch.setattr(main.clients, "pg_pool", _FakePgPool({}))
    client = TestClient(main.app)

    resp = client.get("/api/v1/documents/BAD_SLUG!/pdf")
    assert resp.status_code == 400


def test_get_document_pdf_returns_404_when_doc_unknown(monkeypatch: Any) -> None:
    monkeypatch.setattr(main.clients, "pg_pool", _FakePgPool({}))
    client = TestClient(main.app)

    resp = client.get("/api/v1/documents/non-existent-doc/pdf")
    assert resp.status_code == 404


def test_get_document_pdf_returns_404_when_file_missing(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setattr(main.settings, "pdfs_dir", str(tmp_path))
    monkeypatch.setattr(
        main.clients,
        "pg_pool",
        _FakePgPool({"alphabet-10q": {"filename": "missing.pdf"}}),
    )

    client = TestClient(main.app)
    resp = client.get("/api/v1/documents/alphabet-10q/pdf")
    assert resp.status_code == 404
