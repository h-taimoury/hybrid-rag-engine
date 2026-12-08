import hashlib
import json
import logging
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

import asyncpg
import pymupdf as fitz
import tiktoken
from qdrant_client import AsyncQdrantClient, models

from app.embeddings import LocalHybridEmbedder

logger = logging.getLogger(__name__)

DOC_CHUNKS_COLLECTION = "doc_chunks"
SEMANTIC_CACHE_COLLECTION = "semantic_cache"
DENSE_VECTOR_SIZE = 384

CORPUS_MANIFEST = [
    {
        "doc_id": "aws-apigw-private",
        "filename": "aws-apigw-private.pdf",
        "title": "AWS Best Practices: API Gateway Private APIs & Integrations",
    },
    {
        "doc_id": "bosch-bme680",
        "filename": "bosch-bme680.pdf",
        "title": "Bosch Sensortec BME680 Environmental Sensor Datasheet",
    },
    {
        "doc_id": "alphabet-10q",
        "filename": "alphabet-10q.pdf",
        "title": "Alphabet Inc. Form 10-Q (Q3 2026 Excerpt)",
    },
]

_ENCODING = tiktoken.get_encoding("cl100k_base")
_HEADER_RE = re.compile(r"^(\d+(\.\d+)*\s+[A-Z]|[A-Z][A-Z0-9\s\-/&]{4,60})$")


@dataclass(slots=True)
class PageLine:
    text: str
    bbox: dict[str, float]
    is_header: bool


@dataclass(slots=True)
class ExtractedChunk:
    chunk_id: uuid.UUID
    doc_id: str
    chunk_index: int
    page_number: int
    section_header: str | None
    text: str
    token_count: int
    bboxes: list[dict[str, float]]


def count_tokens(text: str) -> int:
    return len(_ENCODING.encode(text))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65_536), b""):
            h.update(block)
    return h.hexdigest()


def extract_page_lines(page: fitz.Page) -> list[PageLine]:
    """Extract normalized text lines with PyMuPDF bounding boxes and header heuristics."""
    page_w = float(page.rect.width)
    page_h = float(page.rect.height)
    raw_dict = page.get_text("dict")
    lines_out: list[PageLine] = []

    for block in raw_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            text = " ".join(
                s.get("text", "").strip() for s in spans if s.get("text", "").strip()
            )
            text = re.sub(r"\s+", " ", text).strip()
            if not text:
                continue

            max_font = max((float(s.get("size", 0.0)) for s in spans), default=0.0)
            is_bold = any(bool(int(s.get("flags", 0)) & 16) for s in spans)
            is_header = len(text) <= 90 and (
                (max_font >= 12.5 and is_bold) or bool(_HEADER_RE.match(text))
            )

            x0, y0, x1, y1 = line["bbox"]
            lines_out.append(
                PageLine(
                    text=text,
                    bbox={
                        "x0": round(float(x0), 2),
                        "y0": round(float(y0), 2),
                        "x1": round(float(x1), 2),
                        "y1": round(float(y1), 2),
                        "page_w": round(page_w, 2),
                        "page_h": round(page_h, 2),
                    },
                    is_header=is_header,
                )
            )
    return lines_out


def chunk_page_lines(
    doc_id: str,
    page_number: int,
    lines: list[PageLine],
    start_chunk_index: int,
    active_header: str | None,
    max_tokens: int = 450,
    overlap_tokens: int = 65,
) -> tuple[list[ExtractedChunk], int, str | None]:
    """Line-aware overlapping chunker that avoids mid-line/mid-SKU splits and preserves bboxes."""
    chunks: list[ExtractedChunk] = []
    buf: list[tuple[PageLine, int]] = []
    buf_tokens = 0
    chunk_index = start_chunk_index
    current_header = active_header

    def flush() -> None:
        nonlocal chunk_index
        if not buf:
            return
        text = "\n".join(item[0].text for item in buf).strip()
        if not text:
            return
        # Cap stored rects to keep JSONB compact; frontend falls back cleanly if needed
        bboxes = [item[0].bbox for item in buf[:40]]
        chunks.append(
            ExtractedChunk(
                chunk_id=uuid.uuid4(),
                doc_id=doc_id,
                chunk_index=chunk_index,
                page_number=page_number,
                section_header=current_header,
                text=text,
                token_count=count_tokens(text),
                bboxes=bboxes,
            )
        )
        chunk_index += 1

    for line in lines:
        if line.is_header:
            current_header = line.text[:120]
        tok = max(1, count_tokens(line.text))

        if buf and buf_tokens + tok > max_tokens:
            flush()
            # Keep trailing overlap lines without slicing mid-line
            overlap_buf: list[tuple[PageLine, int]] = []
            overlap_sum = 0
            for prev_line, prev_tok in reversed(buf):
                if overlap_sum + prev_tok > overlap_tokens and overlap_buf:
                    break
                overlap_buf.append((prev_line, prev_tok))
                overlap_sum += prev_tok
            buf = list(reversed(overlap_buf))
            buf_tokens = overlap_sum

        buf.append((line, tok))
        buf_tokens += tok

    flush()
    return chunks, chunk_index, current_header


def parse_pdf_to_chunks(
    pdf_path: Path, doc_id: str
) -> tuple[int, list[ExtractedChunk]]:
    doc = fitz.open(pdf_path)
    page_count = len(doc)
    all_chunks: list[ExtractedChunk] = []
    chunk_index = 0
    active_header: str | None = None

    try:
        for page_idx in range(page_count):
            page_lines = extract_page_lines(doc[page_idx])
            if not page_lines:
                continue
            page_chunks, chunk_index, active_header = chunk_page_lines(
                doc_id=doc_id,
                page_number=page_idx + 1,
                lines=page_lines,
                start_chunk_index=chunk_index,
                active_header=active_header,
            )
            all_chunks.extend(page_chunks)
    finally:
        doc.close()

    return page_count, all_chunks


async def ensure_qdrant_collections(qdrant: AsyncQdrantClient) -> None:
    if not await qdrant.collection_exists(DOC_CHUNKS_COLLECTION):
        await qdrant.create_collection(
            collection_name=DOC_CHUNKS_COLLECTION,
            vectors_config={
                "dense": models.VectorParams(
                    size=DENSE_VECTOR_SIZE, distance=models.Distance.COSINE
                )
            },
            sparse_vectors_config={
                "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
        await qdrant.create_payload_index(
            collection_name=DOC_CHUNKS_COLLECTION,
            field_name="doc_id",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )

    if not await qdrant.collection_exists(SEMANTIC_CACHE_COLLECTION):
        await qdrant.create_collection(
            collection_name=SEMANTIC_CACHE_COLLECTION,
            vectors_config={
                "dense": models.VectorParams(
                    size=DENSE_VECTOR_SIZE, distance=models.Distance.COSINE
                )
            },
        )
        for field_name in ("doc_filter", "query_sha256", "corpus_version"):
            await qdrant.create_payload_index(
                collection_name=SEMANTIC_CACHE_COLLECTION,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )


async def ingest_pdf(
    pg_pool: asyncpg.Pool,
    qdrant: AsyncQdrantClient,
    embedder: LocalHybridEmbedder,
    pdf_path: Path,
    doc_id: str,
    title: str,
    batch_size: int = 32,
) -> dict[str, object]:
    """Idempotent ingestion into PostgreSQL (metadata + bboxes) and Qdrant (dense + BM25)."""
    await ensure_qdrant_collections(qdrant)
    file_hash = sha256_file(pdf_path)

    async with pg_pool.acquire() as conn:
        existing_hash = await conn.fetchval(
            "SELECT sha256 FROM documents WHERE doc_id = $1", doc_id
        )
        if existing_hash == file_hash:
            logger.info("Skipping unchanged document %s (sha256 match)", doc_id)
            return {"doc_id": doc_id, "status": "skipped", "sha256": file_hash}

    page_count, chunks = parse_pdf_to_chunks(pdf_path, doc_id)
    if not chunks:
        raise ValueError(f"No extractable text found in {pdf_path}")

    # Replace existing vectors if document content changed
    await qdrant.delete(
        collection_name=DOC_CHUNKS_COLLECTION,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_id", match=models.MatchValue(value=doc_id)
                    )
                ]
            )
        ),
    )

    # Embed and upsert into Qdrant in memory-friendly batches
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        texts = [c.text for c in batch]
        dense_vecs, sparse_vecs = await embedder.embed_documents(texts)

        points = [
            models.PointStruct(
                id=str(chunk.chunk_id),
                vector={
                    "dense": dvec,
                    "bm25": models.SparseVector(
                        indices=svec.indices, values=svec.values
                    ),
                },
                payload={
                    "chunk_id": str(chunk.chunk_id),
                    "doc_id": chunk.doc_id,
                    "page_number": chunk.page_number,
                    "section_header": chunk.section_header,
                    "text": chunk.text,
                },
            )
            for chunk, dvec, svec in zip(batch, dense_vecs, sparse_vecs, strict=True)
        ]
        await qdrant.upsert(
            collection_name=DOC_CHUNKS_COLLECTION,
            points=points,
            wait=True,
        )

    # Persist canonical document + chunk rows atomically in PostgreSQL
    async with pg_pool.acquire() as conn, conn.transaction():
        await conn.execute("DELETE FROM documents WHERE doc_id = $1", doc_id)
        await conn.execute(
            """
                INSERT INTO documents (doc_id, filename, title, sha256, page_count)
                VALUES ($1, $2, $3, $4, $5)
                """,
            doc_id,
            pdf_path.name,
            title,
            file_hash,
            page_count,
        )
        await conn.executemany(
            """
                INSERT INTO chunks (
                    chunk_id, doc_id, chunk_index, page_number,
                    section_header, text, token_count, bboxes_json
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb)
                """,
            [
                (
                    c.chunk_id,
                    c.doc_id,
                    c.chunk_index,
                    c.page_number,
                    c.section_header,
                    c.text,
                    c.token_count,
                    json.dumps(c.bboxes),
                )
                for c in chunks
            ],
        )

    return {
        "doc_id": doc_id,
        "status": "ingested",
        "pages": page_count,
        "chunks": len(chunks),
        "sha256": file_hash,
    }
