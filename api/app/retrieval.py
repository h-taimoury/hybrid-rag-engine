import json
import uuid
from dataclasses import dataclass

import asyncpg
from qdrant_client import AsyncQdrantClient, models

from app.embeddings import LocalHybridEmbedder
from app.ingestion import DOC_CHUNKS_COLLECTION
from app.schemas import BBoxRect, ChunkHit


@dataclass(slots=True)
class ScoredCandidate:
    chunk_id: str
    doc_id: str
    page_number: int
    section_header: str | None
    text: str
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0


def compute_rrf(
    dense_results: list[tuple[str, float, dict]],
    bm25_results: list[tuple[str, float, dict]],
    rrf_k: int = 60,
    top_k: int = 5,
) -> list[ScoredCandidate]:
    """Pure Python Reciprocal Rank Fusion preserving raw dense & BM25 scores."""
    candidates: dict[str, ScoredCandidate] = {}

    for rank_idx, (cid, score, payload) in enumerate(dense_results, start=1):
        cand = candidates.setdefault(
            cid,
            ScoredCandidate(
                chunk_id=cid,
                doc_id=str(payload["doc_id"]),
                page_number=int(payload["page_number"]),
                section_header=payload.get("section_header"),
                text=str(payload["text"]),
            ),
        )
        cand.dense_score = float(score)
        cand.rrf_score += 1.0 / (rrf_k + rank_idx)

    for rank_idx, (cid, score, payload) in enumerate(bm25_results, start=1):
        cand = candidates.setdefault(
            cid,
            ScoredCandidate(
                chunk_id=cid,
                doc_id=str(payload["doc_id"]),
                page_number=int(payload["page_number"]),
                section_header=payload.get("section_header"),
                text=str(payload["text"]),
            ),
        )
        cand.bm25_score = float(score)
        cand.rrf_score += 1.0 / (rrf_k + rank_idx)

    ranked = sorted(candidates.values(), key=lambda c: c.rrf_score, reverse=True)
    return ranked[:top_k]


def passes_confidence_gate(
    candidates: list[ScoredCandidate],
    min_dense: float = 0.65,
    min_bm25: float = 12.0,
) -> bool:
    """Invariant: gate strictly on raw pre-fusion scores, never rank-only RRF."""
    if not candidates:
        return False
    max_dense = max(c.dense_score for c in candidates)
    max_bm25 = max(c.bm25_score for c in candidates)
    return max_dense >= min_dense or max_bm25 >= min_bm25


async def hybrid_search(
    qdrant: AsyncQdrantClient,
    pg_pool: asyncpg.Pool,
    embedder: LocalHybridEmbedder,
    query: str,
    doc_id: str | None = None,
    branch_limit: int = 20,
    top_k: int = 5,
    min_dense: float = 0.65,
    min_bm25: float = 12.0,
) -> tuple[bool, list[ChunkHit]]:
    if not await qdrant.collection_exists(DOC_CHUNKS_COLLECTION):
        return False, []

    dense_vec, sparse_vec = await embedder.embed_query(query)

    q_filter: models.Filter | None = None
    if doc_id:
        q_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="doc_id", match=models.MatchValue(value=doc_id)
                )
            ]
        )

    dense_resp, bm25_resp = await qdrant.query_batch_points(
        collection_name=DOC_CHUNKS_COLLECTION,
        requests=[
            models.QueryRequest(
                query=dense_vec,
                using="dense",
                filter=q_filter,
                limit=branch_limit,
                with_payload=True,
            ),
            models.QueryRequest(
                query=models.SparseVector(
                    indices=sparse_vec.indices,
                    values=sparse_vec.values,
                ),
                using="bm25",
                filter=q_filter,
                limit=branch_limit,
                with_payload=True,
            ),
        ],
    )

    dense_tuples = [
        (str(pt.id), float(pt.score), dict(pt.payload or {}))
        for pt in dense_resp.points
    ]
    bm25_tuples = [
        (str(pt.id), float(pt.score), dict(pt.payload or {})) for pt in bm25_resp.points
    ]

    top_candidates = compute_rrf(dense_tuples, bm25_tuples, rrf_k=60, top_k=top_k)
    passed = passes_confidence_gate(
        top_candidates, min_dense=min_dense, min_bm25=min_bm25
    )

    if not top_candidates:
        return False, []

    chunk_uuids = [uuid.UUID(c.chunk_id) for c in top_candidates]
    bbox_map: dict[str, list[BBoxRect]] = {}
    async with pg_pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT chunk_id, bboxes_json FROM chunks WHERE chunk_id = ANY($1::uuid[])",
            chunk_uuids,
        )
        for row in rows:
            raw_boxes = row["bboxes_json"]
            if isinstance(raw_boxes, str):
                raw_boxes = json.loads(raw_boxes)
            bbox_map[str(row["chunk_id"])] = [BBoxRect(**b) for b in raw_boxes]

    hits = [
        ChunkHit(
            chunk_id=c.chunk_id,
            doc_id=c.doc_id,
            page_number=c.page_number,
            section_header=c.section_header,
            dense_score=round(c.dense_score, 4),
            bm25_score=round(c.bm25_score, 4),
            rrf_score=round(c.rrf_score, 6),
            text=c.text,
            bboxes=bbox_map.get(c.chunk_id, []),
        )
        for c in top_candidates
    ]
    return passed, hits
