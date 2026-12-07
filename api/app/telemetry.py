import asyncio
import logging
import uuid
from dataclasses import dataclass

import asyncpg

from app.metrics import PIPELINE_STAGE_LATENCY_MS

logger = logging.getLogger("app.telemetry")
_BACKGROUND_TASKS: set[asyncio.Task[None]] = set()


@dataclass(slots=True)
class QueryTelemetryRecord:
    correlation_id: str
    query_hash: str
    doc_filter: str | None
    cache_hit: bool
    guardrail_triggered: str | None
    pii_redacted: bool
    refused: bool
    guardrail_ms: float
    cache_ms: float
    retrieval_ms: float
    ttft_ms: float | None
    total_ms: float
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    model_id: str | None


async def _write_telemetry(pg_pool: asyncpg.Pool, rec: QueryTelemetryRecord) -> None:
    try:
        corr_uuid = uuid.UUID(rec.correlation_id)
    except ValueError:
        corr_uuid = uuid.uuid4()

    try:
        await pg_pool.execute(
            """
            INSERT INTO query_telemetry (
                id, correlation_id, query_hash, doc_filter, cache_hit,
                guardrail_triggered, pii_redacted, refused,
                guardrail_ms, cache_ms, retrieval_ms, ttft_ms, total_ms,
                input_tokens, output_tokens, estimated_cost_usd, model_id
            ) VALUES (
                $1, $2, $3, $4, $5,
                $6, $7, $8,
                $9, $10, $11, $12, $13,
                $14, $15, $16, $17
            )
            """,
            uuid.uuid4(),
            corr_uuid,
            rec.query_hash,
            rec.doc_filter,
            rec.cache_hit,
            rec.guardrail_triggered,
            rec.pii_redacted,
            rec.refused,
            round(rec.guardrail_ms, 2),
            round(rec.cache_ms, 2),
            round(rec.retrieval_ms, 2),
            round(rec.ttft_ms, 2) if rec.ttft_ms is not None else None,
            round(rec.total_ms, 2),
            rec.input_tokens,
            rec.output_tokens,
            round(rec.estimated_cost_usd, 6),
            rec.model_id,
        )
    except asyncpg.PostgresError:
        logger.exception("Failed to persist query_telemetry row")


def record_and_schedule_telemetry(
    pg_pool: asyncpg.Pool | None, rec: QueryTelemetryRecord
) -> None:
    PIPELINE_STAGE_LATENCY_MS.labels(stage="guardrail").observe(rec.guardrail_ms)
    PIPELINE_STAGE_LATENCY_MS.labels(stage="cache").observe(rec.cache_ms)
    PIPELINE_STAGE_LATENCY_MS.labels(stage="retrieval").observe(rec.retrieval_ms)
    if rec.ttft_ms is not None:
        PIPELINE_STAGE_LATENCY_MS.labels(stage="ttft").observe(rec.ttft_ms)
    PIPELINE_STAGE_LATENCY_MS.labels(stage="total").observe(rec.total_ms)

    if pg_pool is None:
        return
    task = asyncio.create_task(_write_telemetry(pg_pool, rec))
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
