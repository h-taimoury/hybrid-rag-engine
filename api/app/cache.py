import hashlib
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

import asyncpg
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qmodels

from app.embeddings import LocalHybridEmbedder
from app.ingestion import SEMANTIC_CACHE_COLLECTION
from app.schemas import ChunkHit

ALL_DOCS_SENTINEL = "__all__"
CACHE_NAMESPACE = uuid.UUID("8f4e2a10-6b91-4d3f-9c12-1a2b3c4d5e6f")


@dataclass(slots=True)
class CacheHit:
    tier: str  # "exact_hit" | "semantic_hit"
    answer_markdown: str
    chunks: list[ChunkHit]
    model_id: str


def normalize_query(query: str) -> str:
    return " ".join(query.strip().lower().split())


def compute_query_sha256(redacted_query: str) -> str:
    return hashlib.sha256(normalize_query(redacted_query).encode("utf-8")).hexdigest()


async def ensure_cache_collection(
    qdrant: AsyncQdrantClient, vector_size: int = 384
) -> None:
    if not await qdrant.collection_exists(SEMANTIC_CACHE_COLLECTION):
        await qdrant.create_collection(
            collection_name=SEMANTIC_CACHE_COLLECTION,
            vectors_config={
                "dense": qmodels.VectorParams(
                    size=vector_size,
                    distance=qmodels.Distance.COSINE,
                )
            },
        )

    for field_name in ("doc_filter", "query_sha256", "corpus_version", "llm_provider"):
        await qdrant.create_payload_index(
            collection_name=SEMANTIC_CACHE_COLLECTION,
            field_name=field_name,
            field_schema=qmodels.PayloadSchemaType.KEYWORD,
        )


async def get_corpus_version(pg_pool: asyncpg.Pool) -> str:
    rows = await pg_pool.fetch("SELECT sha256 FROM documents ORDER BY doc_id ASC")
    if not rows:
        return "empty"
    joined = ":".join(str(row["sha256"]) for row in rows)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _base_filter(
    doc_id: str | None, corpus_version: str, llm_provider: str
) -> qmodels.Filter:
    doc_key = doc_id if doc_id else ALL_DOCS_SENTINEL
    return qmodels.Filter(
        must=[
            qmodels.FieldCondition(
                key="doc_filter", match=qmodels.MatchValue(value=doc_key)
            ),
            qmodels.FieldCondition(
                key="corpus_version", match=qmodels.MatchValue(value=corpus_version)
            ),
            qmodels.FieldCondition(
                key="llm_provider", match=qmodels.MatchValue(value=llm_provider)
            ),
        ]
    )


def _deserialize_chunks(raw_chunks: object) -> list[ChunkHit]:
    if not isinstance(raw_chunks, list):
        return []
    return [ChunkHit.model_validate(item) for item in raw_chunks]


async def lookup_two_tier_cache(
    *,
    qdrant: AsyncQdrantClient,
    embedder: LocalHybridEmbedder,
    redacted_query: str,
    query_sha256: str,
    doc_id: str | None,
    corpus_version: str,
    llm_provider: str,
    similarity_threshold: float,
) -> tuple[CacheHit | None, list[float] | None]:
    doc_key = doc_id if doc_id else ALL_DOCS_SENTINEL

    # Tier 1: Exact normalized SHA-256 lookup (<15ms, zero embedding latency)
    exact_filter = qmodels.Filter(
        must=[
            qmodels.FieldCondition(
                key="query_sha256", match=qmodels.MatchValue(value=query_sha256)
            ),
            qmodels.FieldCondition(
                key="doc_filter", match=qmodels.MatchValue(value=doc_key)
            ),
            qmodels.FieldCondition(
                key="corpus_version", match=qmodels.MatchValue(value=corpus_version)
            ),
            qmodels.FieldCondition(
                key="llm_provider", match=qmodels.MatchValue(value=llm_provider)
            ),
        ]
    )
    points, _ = await qdrant.scroll(
        collection_name=SEMANTIC_CACHE_COLLECTION,
        scroll_filter=exact_filter,
        limit=1,
        with_payload=True,
        with_vectors=False,
    )
    if points:
        payload = points[0].payload or {}
        return (
            CacheHit(
                tier="exact_hit",
                answer_markdown=str(payload.get("answer_markdown", "")),
                chunks=_deserialize_chunks(payload.get("chunks", [])),
                model_id=str(payload.get("model_id", "cached")),
            ),
            None,
        )

    # Tier 2: Semantic cosine similarity search (>= 0.96)
    dense_vec, _ = await embedder.embed_query(redacted_query)
    search_res = await qdrant.query_points(
        collection_name=SEMANTIC_CACHE_COLLECTION,
        query=dense_vec,
        using="dense",
        query_filter=_base_filter(doc_id, corpus_version, llm_provider),
        score_threshold=similarity_threshold,
        limit=1,
        with_payload=True,
    )
    if search_res.points:
        payload = search_res.points[0].payload or {}
        return (
            CacheHit(
                tier="semantic_hit",
                answer_markdown=str(payload.get("answer_markdown", "")),
                chunks=_deserialize_chunks(payload.get("chunks", [])),
                model_id=str(payload.get("model_id", "cached")),
            ),
            dense_vec,
        )

    return None, dense_vec


async def store_cache_entry(
    *,
    qdrant: AsyncQdrantClient,
    dense_vec: list[float],
    query_sha256: str,
    doc_id: str | None,
    corpus_version: str,
    llm_provider: str,
    answer_markdown: str,
    chunks: list[ChunkHit],
    model_id: str,
) -> None:
    doc_key = doc_id if doc_id else ALL_DOCS_SENTINEL
    point_id = str(
        uuid.uuid5(
            CACHE_NAMESPACE,
            f"{llm_provider}:{corpus_version}:{doc_key}:{query_sha256}",
        )
    )
    await qdrant.upsert(
        collection_name=SEMANTIC_CACHE_COLLECTION,
        points=[
            qmodels.PointStruct(
                id=point_id,
                vector={"dense": dense_vec},
                payload={
                    "query_sha256": query_sha256,
                    "doc_filter": doc_key,
                    "corpus_version": corpus_version,
                    "llm_provider": llm_provider,
                    "answer_markdown": answer_markdown,
                    "chunks": [c.model_dump() for c in chunks],
                    "model_id": model_id,
                    "created_at": datetime.now(UTC).isoformat(),
                },
            )
        ],
    )
