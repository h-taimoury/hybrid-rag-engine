import http.client
import time
import urllib.request
from pathlib import Path

import asyncpg
import fitz
import pytest
from app.embeddings import LocalHybridEmbedder
from app.ingestion import PageLine, chunk_page_lines, ingest_pdf
from app.retrieval import (
    ScoredCandidate,
    compute_rrf,
    hybrid_search,
    passes_confidence_gate,
)
from qdrant_client import AsyncQdrantClient
from testcontainers.community.postgres import PostgresContainer
from testcontainers.core.container import DockerContainer


def test_rrf_combines_dense_and_bm25_preserving_raw_scores():
    dense = [
        (
            "c1",
            0.82,
            {"doc_id": "aws-apigw-private", "page_number": 3, "text": "private link"},
        ),
        (
            "c2",
            0.76,
            {"doc_id": "bosch-bme680", "page_number": 5, "text": "sensor spec"},
        ),
    ]
    bm25 = [
        (
            "c2",
            14.5,
            {"doc_id": "bosch-bme680", "page_number": 5, "text": "sensor spec"},
        ),
        ("c3", 9.1, {"doc_id": "alphabet-10q", "page_number": 2, "text": "001-37580"}),
    ]

    ranked = compute_rrf(dense, bm25, rrf_k=60, top_k=5)
    assert ranked[0].chunk_id == "c2"
    assert ranked[0].dense_score == pytest.approx(0.76)
    assert ranked[0].bm25_score == pytest.approx(14.5)
    assert ranked[0].rrf_score == pytest.approx(1 / 62 + 1 / 61)


def test_confidence_gate_uses_raw_scores_not_rrf():
    weak = [
        ScoredCandidate(
            chunk_id="c1",
            doc_id="aws-apigw-private",
            page_number=1,
            section_header=None,
            text="irrelevant",
            dense_score=0.31,
            bm25_score=1.2,
            rrf_score=0.0327,
        )
    ]
    assert passes_confidence_gate(weak, min_dense=0.55, min_bm25=4.0) is False

    bm25_strong = [
        ScoredCandidate(
            chunk_id="c2",
            doc_id="bosch-bme680",
            page_number=1,
            section_header=None,
            text="BST-BME680-DS001-09",
            dense_score=0.38,
            bm25_score=11.4,
            rrf_score=0.0163,
        )
    ]
    assert passes_confidence_gate(bm25_strong, min_dense=0.55, min_bm25=4.0) is True


def test_chunk_page_lines_preserves_bboxes_and_headers():
    bbox = {
        "x0": 10.0,
        "y0": 20.0,
        "x1": 200.0,
        "y1": 32.0,
        "page_w": 595.0,
        "page_h": 842.0,
    }
    lines = [
        PageLine(text="1. ELECTRICAL CHARACTERISTICS", bbox=bbox, is_header=True),
        *[
            PageLine(
                text=f"Row {i}: SKU BST-BME680-DS001-09 operates at 1.71 V to 3.6 V.",
                bbox=bbox,
                is_header=False,
            )
            for i in range(40)
        ],
    ]
    chunks, next_idx, header = chunk_page_lines(
        doc_id="bosch-bme680",
        page_number=7,
        lines=lines,
        start_chunk_index=0,
        active_header=None,
        max_tokens=120,
        overlap_tokens=25,
    )
    assert len(chunks) >= 2
    assert next_idx == len(chunks)
    assert header == "1. ELECTRICAL CHARACTERISTICS"
    assert all(c.section_header == "1. ELECTRICAL CHARACTERISTICS" for c in chunks)
    assert all(len(c.bboxes) > 0 for c in chunks)


def _wait_for_qdrant(url: str, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/readyz", timeout=1) as resp:
                if resp.status == 200:
                    return
        except (OSError, http.client.HTTPException):
            time.sleep(0.5)
    raise TimeoutError(f"Qdrant did not become ready at {url}")


@pytest.mark.integration
async def test_ingestion_idempotency_and_hybrid_search_testcontainers(tmp_path: Path):
    pdf_path = tmp_path / "synthetic-spec.pdf"
    pdf = fitz.open()
    page1 = pdf.new_page()
    page1.insert_text(
        (72, 72),
        "1. SENSOR SPECIFICATION\n"
        "Document number BST-BME680-DS001-09.\n"
        "The BME680 supply voltage range is 1.71 V to 3.6 V with relative pressure accuracy +/-0.12 hPa.\n",
    )
    page2 = pdf.new_page()
    page2.insert_text(
        (72, 72),
        "2. PRIVATE CLOUD NETWORKING\n"
        "Amazon API Gateway private APIs use AWS PrivateLink interface VPC endpoints "
        "to route traffic inside a VPC without traversing the public internet.\n",
    )
    pdf.save(pdf_path)
    pdf.close()

    migration_sql = (
        Path(__file__).resolve().parent.parent.parent / "migrations" / "001_init.sql"
    ).read_text(encoding="utf-8")

    with (
        PostgresContainer("postgres:16-alpine") as pg,
        DockerContainer("qdrant/qdrant:latest").with_exposed_ports(6333) as qd,
    ):
        pg_dsn = pg.get_connection_url().replace(
            "postgresql+psycopg2://", "postgresql://"
        )
        qdrant_url = f"http://{qd.get_container_host_ip()}:{qd.get_exposed_port(6333)}"
        _wait_for_qdrant(qdrant_url)

        pg_pool = await asyncpg.create_pool(dsn=pg_dsn)
        qdrant = AsyncQdrantClient(url=qdrant_url, timeout=10.0)
        embedder = LocalHybridEmbedder("BAAI/bge-small-en-v1.5", "Qdrant/bm25")

        try:
            async with pg_pool.acquire() as conn:
                await conn.execute(migration_sql)

            first = await ingest_pdf(
                pg_pool=pg_pool,
                qdrant=qdrant,
                embedder=embedder,
                pdf_path=pdf_path,
                doc_id="synthetic-spec",
                title="Synthetic Spec",
            )
            assert first["status"] == "ingested"
            assert first["pages"] == 2

            second = await ingest_pdf(
                pg_pool=pg_pool,
                qdrant=qdrant,
                embedder=embedder,
                pdf_path=pdf_path,
                doc_id="synthetic-spec",
                title="Synthetic Spec",
            )
            assert second["status"] == "skipped"

            passed, hits = await hybrid_search(
                qdrant=qdrant,
                pg_pool=pg_pool,
                embedder=embedder,
                query="What is the voltage range for BST-BME680-DS001-09?",
                min_dense=0.55,
                min_bm25=3.0,
            )
            assert passed is True
            assert len(hits) >= 1
            assert hits[0].page_number == 1
            assert hits[0].bm25_score > 0
            assert len(hits[0].bboxes) > 0

            passed_oos, _ = await hybrid_search(
                qdrant=qdrant,
                pg_pool=pg_pool,
                embedder=embedder,
                query="Traditional recipe for Bavarian pretzel dough baking temperature",
                min_dense=0.70,
                min_bm25=5.0,
            )
            assert passed_oos is False
        finally:
            await pg_pool.close()
            await qdrant.close()
