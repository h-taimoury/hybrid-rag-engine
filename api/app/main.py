import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.config import get_settings
from app.db import DataClients
from app.logging_config import configure_logging, correlation_id_var
from app.metrics import HTTP_REQUEST_LATENCY_SECONDS, HTTP_REQUESTS_TOTAL
from app.rate_limit import SlidingWindowRateLimiter, extract_client_ip
from app.schemas import (
    HealthResponse,
    LatenciesMs,
    QueryRequest,
    SSEDoneEvent,
    SSEMetaEvent,
    SSERefusalEvent,
    TokenUsage,
)

settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger("app.api")

clients = DataClients(settings)
rate_limiter = SlidingWindowRateLimiter(
    per_minute=settings.rate_limit_per_min,
    per_day=settings.rate_limit_per_day,
)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    await clients.startup()
    try:
        yield
    finally:
        await clients.shutdown()


app = FastAPI(
    title="Hybrid-Search Document Intelligence & RAG Eval Engine",
    version=settings.app_version,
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
        # Never rate-limit infrastructure probes (/health, /metrics, /docs)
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
        version=settings.app_version,
    )


@app.get("/metrics", tags=["ops"])
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


def _format_sse(event: str, data_json: str) -> str:
    return f"event: {event}\ndata: {data_json}\n\n"


@app.post("/api/v1/query", tags=["rag"])
async def query_stub(payload: QueryRequest) -> StreamingResponse:
    """Slice 1 walking-skeleton SSE endpoint (wired to real hybrid retrieval + LLM in Slices 2-3)."""
    corr_id = correlation_id_var.get()
    start = time.perf_counter()

    async def event_stream() -> AsyncIterator[str]:
        meta = SSEMetaEvent(
            correlation_id=corr_id,
            cache_hit=False,
            pii_redacted=False,
            redacted_query=payload.query,
            chunks=[],
        )
        yield _format_sse("meta", meta.model_dump_json())

        refusal = SSERefusalEvent(
            reason="insufficient_evidence",
            message="Slice 1 skeleton active: no documents indexed yet (wired in Slice 2).",
        )
        yield _format_sse("refusal", refusal.model_dump_json())

        done = SSEDoneEvent(
            latencies_ms=LatenciesMs(
                total=round((time.perf_counter() - start) * 1000, 2)
            ),
            usage=TokenUsage(),
            estimated_cost_usd=0.0,
            model_id=None,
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
