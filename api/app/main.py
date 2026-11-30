import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.config import get_settings
from app.db import DataClients
from app.embeddings import LocalHybridEmbedder
from app.ingestion import ensure_qdrant_collections
from app.logging_config import configure_logging, correlation_id_var
from app.metrics import (
    GUARDRAIL_TRIGGERS_TOTAL,
    HTTP_REQUEST_LATENCY_SECONDS,
    HTTP_REQUESTS_TOTAL,
    PIPELINE_STAGE_LATENCY_MS,
)
from app.rate_limit import SlidingWindowRateLimiter, extract_client_ip
from app.retrieval import hybrid_search
from app.schemas import (
    DocumentInfo,
    HealthResponse,
    LatenciesMs,
    QueryRequest,
    SSEDoneEvent,
    SSEMetaEvent,
    SSERefusalEvent,
    SSETokenEvent,
    TokenUsage,
)

settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger("app.api")

clients = DataClients(settings)
embedder = LocalHybridEmbedder(
    dense_model_name=settings.dense_embed_model,
    sparse_model_name=settings.sparse_embed_model,
)
rate_limiter = SlidingWindowRateLimiter(
    per_minute=settings.rate_limit_per_min,
    per_day=settings.rate_limit_per_day,
)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    await clients.startup()
    await asyncio.to_thread(embedder.load)
    if clients.qdrant is not None:
        try:
            await ensure_qdrant_collections(clients.qdrant)
        except Exception:
            logger.exception("Failed to ensure Qdrant collections on startup")
    try:
        yield
    finally:
        await clients.shutdown()


app = FastAPI(
    title="Hybrid-Search Document Intelligence & RAG Eval Engine",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def observability_and_rate_limit_middleware(request: Request, call_next):
    corr_id = request.headers.get("x-correlation-id") or str(uuid.uuid4())
    token = correlation_id_var.set(corr_id)
    start = time.perf_counter()

    try:
        if request.url.path.startswith("/api/"):
            client_ip = extract_client_ip(request)
            allowed, retry_after = rate_limiter.check(client_ip)
            if not allowed:
                HTTP_REQUESTS_TOTAL.labels(
                    request.method, request.url.path, "429"
                ).inc()
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={"detail": "Rate limit exceeded. Please retry shortly."},
                    headers={
                        "Retry-After": str(retry_after),
                        "X-Correlation-ID": corr_id,
                    },
                )

        response: Response = await call_next(request)
        elapsed = time.perf_counter() - start
        HTTP_REQUESTS_TOTAL.labels(
            request.method, request.url.path, str(response.status_code)
        ).inc()
        HTTP_REQUEST_LATENCY_SECONDS.labels(request.method, request.url.path).observe(
            elapsed
        )
        response.headers["X-Correlation-ID"] = corr_id

        logger.info(
            "http_request",
            extra={
                "extra_fields": {
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "duration_ms": round(elapsed * 1000, 2),
                }
            },
        )
        return response
    finally:
        correlation_id_var.reset(token)


@app.get("/health", response_model=HealthResponse, tags=["ops"])
async def health(response: Response) -> HealthResponse:
    pg_ok = await clients.check_postgres()
    qdrant_ok = await clients.check_qdrant()
    healthy = pg_ok and qdrant_ok
    if not healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(
        status="ok" if healthy else "degraded",
        postgres=pg_ok,
        qdrant=qdrant_ok,
        version=app.version,
    )


@app.get("/metrics", tags=["ops"])
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/api/v1/documents", response_model=list[DocumentInfo], tags=["rag"])
async def list_documents() -> list[DocumentInfo]:
    if clients.pg_pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")
    async with clients.pg_pool.acquire() as conn:
        rows = await conn.fetch("""
            SELECT d.doc_id, d.filename, d.title, d.page_count,
                   COUNT(c.chunk_id)::int AS chunk_count
            FROM documents d
            LEFT JOIN chunks c ON c.doc_id = d.doc_id
            GROUP BY d.doc_id, d.filename, d.title, d.page_count
            ORDER BY d.doc_id
            """)
    return [DocumentInfo(**dict(row)) for row in rows]


def _format_sse(event: str, data_json: str) -> str:
    return f"event: {event}\ndata: {data_json}\n\n"


@app.post("/api/v1/query", tags=["rag"])
async def query_documents(payload: QueryRequest) -> StreamingResponse:
    """Slice 2 hybrid retrieval + raw-score confidence gate (LLM synthesis wired in Slice 3)."""
    if clients.pg_pool is None or clients.qdrant is None:
        raise HTTPException(status_code=503, detail="Backend data stores unavailable")

    corr_id = correlation_id_var.get()
    req_start = time.perf_counter()

    async def event_stream() -> AsyncIterator[str]:
        assert clients.pg_pool is not None and clients.qdrant is not None
        ret_start = time.perf_counter()
        passed, hits = await hybrid_search(
            qdrant=clients.qdrant,
            pg_pool=clients.pg_pool,
            embedder=embedder,
            query=payload.query,
            doc_id=payload.doc_id,
            min_dense=settings.confidence_min_dense,
            min_bm25=settings.confidence_min_bm25,
        )
        retrieval_ms = round((time.perf_counter() - ret_start) * 1000, 2)
        PIPELINE_STAGE_LATENCY_MS.labels("retrieval").observe(retrieval_ms)

        meta = SSEMetaEvent(
            correlation_id=corr_id,
            cache_hit=False,
            pii_redacted=False,
            redacted_query=payload.query,
            chunks=hits,
        )
        yield _format_sse("meta", meta.model_dump_json())

        if not passed:
            GUARDRAIL_TRIGGERS_TOTAL.labels("insufficient_evidence").inc()
            refusal = SSERefusalEvent(
                reason="insufficient_evidence",
                message="Insufficient evidence in the loaded documents to answer this question reliably.",
            )
            yield _format_sse("refusal", refusal.model_dump_json())
        else:
            top = hits[0]
            preview = (
                f"Retrieved {len(hits)} grounded chunks. Top evidence from "
                f"[{top.doc_id}:p.{top.page_number}] "
                f"(dense={top.dense_score}, bm25={top.bm25_score}, rrf={top.rrf_score}):\n\n"
                f"{top.text[:450]}..."
            )
            yield _format_sse("token", SSETokenEvent(delta=preview).model_dump_json())

        done = SSEDoneEvent(
            latencies_ms=LatenciesMs(
                retrieval=retrieval_ms,
                total=round((time.perf_counter() - req_start) * 1000, 2),
            ),
            usage=TokenUsage(),
            estimated_cost_usd=0.0,
            model_id="slice2-retrieval-preview",
        )
        yield _format_sse("done", done.model_dump_json())

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
