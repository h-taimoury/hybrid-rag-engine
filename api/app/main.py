import asyncio
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.budget import is_daily_budget_exceeded, record_daily_usage
from app.cache import (
    compute_query_sha256,
    ensure_cache_collection,
    get_corpus_version,
    lookup_two_tier_cache,
    store_cache_entry,
)
from app.config import get_settings
from app.db import DataClients
from app.embeddings import LocalHybridEmbedder
from app.evals import get_eval_run, list_eval_runs
from app.guardrails import evaluate_input_guardrails
from app.llm import LLMUsage, build_llm_provider, verify_citations
from app.logging_config import configure_logging, correlation_id_var
from app.metrics import (
    CACHE_EVENTS_TOTAL,
    GUARDRAIL_TRIGGERS_TOTAL,
    HTTP_REQUEST_LATENCY_SECONDS,
    HTTP_REQUESTS_TOTAL,
    TOKEN_SPEND_USD_TOTAL,
)
from app.rate_limit import SlidingWindowRateLimiter, extract_client_ip
from app.retrieval import hybrid_search
from app.schemas import (
    DocumentInfo,
    EvalListResponse,
    EvalRunDetail,
    HealthResponse,
    LatenciesMs,
    QueryRequest,
    SSEDoneEvent,
    SSEMetaEvent,
    SSERefusalEvent,
    SSETokenEvent,
    TokenUsage,
)
from app.telemetry import QueryTelemetryRecord, record_and_schedule_telemetry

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
llm_provider = build_llm_provider(settings)


def _format_sse(event: str, data_json: str) -> str:
    return f"event: {event}\ndata: {data_json}\n\n"


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    await clients.startup()
    try:
        assert clients.qdrant is not None
        await ensure_cache_collection(clients.qdrant)
        await asyncio.to_thread(embedder.load)
        logger.info(
            "Pipeline ready (version=%s, llm_provider=%s, model=%s, reasoning=%s)",
            settings.app_version,
            settings.llm_provider,
            llm_provider.model_id,
            settings.llm_reasoning_effort,
        )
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
async def observability_and_rate_limit_middleware(
    request: Request, call_next: Any
) -> Response:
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
        version=settings.app_version,
        llm_provider=settings.llm_provider,
        model_id=llm_provider.model_id,
    )


@app.get("/metrics", tags=["ops"])
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/api/v1/documents", response_model=list[DocumentInfo], tags=["rag"])
async def list_documents() -> list[DocumentInfo]:
    assert clients.pg_pool is not None
    rows = await clients.pg_pool.fetch("""
        SELECT d.doc_id, d.filename, d.title, d.page_count, COUNT(c.chunk_id)::int AS chunk_count
        FROM documents d
        LEFT JOIN chunks c ON c.doc_id = d.doc_id
        GROUP BY d.doc_id, d.filename, d.title, d.page_count
        ORDER BY d.doc_id ASC
        """)
    return [
        DocumentInfo(
            doc_id=r["doc_id"],
            filename=r["filename"],
            title=r["title"],
            page_count=r["page_count"],
            chunk_count=r["chunk_count"],
        )
        for r in rows
    ]


DOC_ID_SLUG_RE = re.compile(r"^[a-z0-9-]+$")


@app.api_route(
    "/api/v1/documents/{doc_id}/pdf",
    methods=["GET", "HEAD"],
    tags=["rag"],
)
async def get_document_pdf(doc_id: str) -> FileResponse:
    if not DOC_ID_SLUG_RE.fullmatch(doc_id):
        raise HTTPException(status_code=400, detail="Invalid document ID format.")
    if clients.pg_pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable.")

    row = await clients.pg_pool.fetchrow(
        "SELECT filename FROM documents WHERE doc_id = $1",
        doc_id,
    )
    if row is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    pdfs_root = settings.resolved_pdfs_dir.resolve()
    safe_name = Path(str(row["filename"])).name
    pdf_path = (pdfs_root / safe_name).resolve()

    if not pdf_path.is_relative_to(pdfs_root) or not pdf_path.is_file():
        raise HTTPException(status_code=404, detail="PDF file not available on disk.")

    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        filename=safe_name,
        content_disposition_type="inline",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.get("/api/v1/evals", response_model=EvalListResponse, tags=["evals"])
async def get_evals(limit: int = 20) -> EvalListResponse:
    clamped = max(1, min(limit, 100))
    runs = await list_eval_runs(
        clients.pg_pool, settings.resolved_evals_dir, limit=clamped
    )
    return EvalListResponse(latest=runs[0] if runs else None, runs=runs)


@app.get("/api/v1/evals/{run_id}", response_model=EvalRunDetail, tags=["evals"])
async def get_eval_by_id(run_id: str) -> EvalRunDetail:
    detail = await get_eval_run(clients.pg_pool, settings.resolved_evals_dir, run_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Evaluation run not found.")
    return detail


@app.post("/api/v1/query", tags=["rag"])
async def query_documents(payload: QueryRequest) -> StreamingResponse:
    corr_id = correlation_id_var.get()

    async def event_stream() -> AsyncIterator[str]:
        t0 = time.perf_counter()
        guardrail_ms = 0.0
        cache_ms = 0.0
        retrieval_ms = 0.0
        ttft_ms: float | None = None
        cache_hit_flag = False
        guardrail_triggered: str | None = None
        pii_redacted_flag = False
        refused_flag = False
        query_hash = ""
        usage = LLMUsage(
            input_tokens=0,
            output_tokens=0,
            estimated_cost_usd=0.0,
            model_id=llm_provider.model_id,
        )

        try:
            assert clients.pg_pool is not None and clients.qdrant is not None

            # 1. Input Guardrails (PII redaction + prompt-injection detector)
            tg0 = time.perf_counter()
            guard = evaluate_input_guardrails(payload.query)
            guardrail_ms = (time.perf_counter() - tg0) * 1000.0
            pii_redacted_flag = guard.pii_redacted
            query_hash = compute_query_sha256(guard.redacted_query)

            if pii_redacted_flag:
                GUARDRAIL_TRIGGERS_TOTAL.labels(reason="pii_redacted").inc()

            if guard.injection_detected:
                guardrail_triggered = "prompt_injection"
                refused_flag = True
                GUARDRAIL_TRIGGERS_TOTAL.labels(reason="prompt_injection").inc()

                meta = SSEMetaEvent(
                    correlation_id=corr_id,
                    cache_hit=False,
                    pii_redacted=pii_redacted_flag,
                    redacted_query=guard.redacted_query,
                    chunks=[],
                )
                yield _format_sse("meta", meta.model_dump_json())

                refusal = SSERefusalEvent(
                    reason="prompt_injection",
                    message="Request blocked by input safety guardrails (prompt injection detected).",
                )
                yield _format_sse("refusal", refusal.model_dump_json())

                done = SSEDoneEvent(
                    latencies_ms=LatenciesMs(
                        guardrail=round(guardrail_ms, 2),
                        total=round((time.perf_counter() - t0) * 1000.0, 2),
                    ),
                    usage=TokenUsage(),
                    estimated_cost_usd=0.0,
                    model_id=None,
                )
                yield _format_sse("done", done.model_dump_json())
                return

            # 2. Two-Tier Semantic Cache (Tier 1 SHA-256 -> Tier 2 Qdrant cosine >= 0.96)
            tc0 = time.perf_counter()
            corpus_ver = await get_corpus_version(clients.pg_pool)
            hit, dense_vec = await lookup_two_tier_cache(
                qdrant=clients.qdrant,
                embedder=embedder,
                redacted_query=guard.redacted_query,
                query_sha256=query_hash,
                doc_id=payload.doc_id,
                corpus_version=corpus_ver,
                llm_provider=settings.llm_provider,
                similarity_threshold=settings.semantic_cache_threshold,
            )
            cache_ms = (time.perf_counter() - tc0) * 1000.0

            if hit is not None:
                cache_hit_flag = True
                CACHE_EVENTS_TOTAL.labels(outcome=hit.tier).inc()

                meta = SSEMetaEvent(
                    correlation_id=corr_id,
                    cache_hit=True,
                    pii_redacted=pii_redacted_flag,
                    redacted_query=guard.redacted_query,
                    chunks=hit.chunks,
                )
                yield _format_sse("meta", meta.model_dump_json())

                tok = SSETokenEvent(delta=hit.answer_markdown)
                yield _format_sse("token", tok.model_dump_json())

                audit = verify_citations(hit.answer_markdown, hit.chunks)
                done = SSEDoneEvent(
                    latencies_ms=LatenciesMs(
                        guardrail=round(guardrail_ms, 2),
                        cache=round(cache_ms, 2),
                        total=round((time.perf_counter() - t0) * 1000.0, 2),
                    ),
                    usage=TokenUsage(),
                    estimated_cost_usd=0.0,
                    model_id=hit.model_id,
                    citations_verified=audit.all_valid,
                    unverified_citations=audit.unverified_tags,
                )
                yield _format_sse("done", done.model_dump_json())
                return

            CACHE_EVENTS_TOTAL.labels(outcome="miss").inc()

            # 3. Hybrid Retrieval + Raw-Score Confidence Gate
            tr0 = time.perf_counter()
            passed, hits = await hybrid_search(
                qdrant=clients.qdrant,
                pg_pool=clients.pg_pool,
                embedder=embedder,
                query=guard.redacted_query,
                doc_id=payload.doc_id,
                top_k=5,
                min_dense=settings.confidence_min_dense,
                min_bm25=settings.confidence_min_bm25,
            )
            retrieval_ms = (time.perf_counter() - tr0) * 1000.0

            meta = SSEMetaEvent(
                correlation_id=corr_id,
                cache_hit=False,
                pii_redacted=pii_redacted_flag,
                redacted_query=guard.redacted_query,
                chunks=hits,
            )
            yield _format_sse("meta", meta.model_dump_json())

            if not passed:
                refused_flag = True
                GUARDRAIL_TRIGGERS_TOTAL.labels(reason="insufficient_evidence").inc()

                refusal = SSERefusalEvent(
                    reason="insufficient_evidence",
                    message="Insufficient evidence in the loaded documents to answer this question reliably.",
                )
                yield _format_sse("refusal", refusal.model_dump_json())

                done = SSEDoneEvent(
                    latencies_ms=LatenciesMs(
                        guardrail=round(guardrail_ms, 2),
                        cache=round(cache_ms, 2),
                        retrieval=round(retrieval_ms, 2),
                        total=round((time.perf_counter() - t0) * 1000.0, 2),
                    ),
                    usage=TokenUsage(),
                    estimated_cost_usd=0.0,
                    model_id=None,
                )
                yield _format_sse("done", done.model_dump_json())
                return

            # 4. PostgreSQL Daily Spend Circuit Breaker (enforced for paid OpenAI calls)
            if settings.llm_provider == "openai":
                exceeded, _ = await is_daily_budget_exceeded(
                    clients.pg_pool, settings.daily_budget_usd
                )
                if exceeded:
                    guardrail_triggered = "budget_exceeded"
                    refused_flag = True
                    GUARDRAIL_TRIGGERS_TOTAL.labels(reason="budget_exceeded").inc()

                    refusal = SSERefusalEvent(
                        reason="budget_exceeded",
                        message=(
                            f"Daily LLM budget (${settings.daily_budget_usd:.2f}) reached. "
                            "Cached answers remain available."
                        ),
                    )
                    yield _format_sse("refusal", refusal.model_dump_json())

                    done = SSEDoneEvent(
                        latencies_ms=LatenciesMs(
                            guardrail=round(guardrail_ms, 2),
                            cache=round(cache_ms, 2),
                            retrieval=round(retrieval_ms, 2),
                            total=round((time.perf_counter() - t0) * 1000.0, 2),
                        ),
                        usage=TokenUsage(),
                        estimated_cost_usd=0.0,
                        model_id=None,
                    )
                    yield _format_sse("done", done.model_dump_json())
                    return

            # 5. Streaming Grounded Synthesis + Post-Stream Citation Audit
            t_llm_start = time.perf_counter()
            answer_parts: list[str] = []
            async for delta in llm_provider.stream_answer(
                query=guard.redacted_query,
                chunks=hits,
                usage_out=usage,
            ):
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t_llm_start) * 1000.0
                answer_parts.append(delta)
                yield _format_sse("token", SSETokenEvent(delta=delta).model_dump_json())

            full_answer = "".join(answer_parts)
            audit = verify_citations(full_answer, hits)

            if usage.estimated_cost_usd > 0:
                TOKEN_SPEND_USD_TOTAL.labels(model_id=usage.model_id).inc(
                    usage.estimated_cost_usd
                )
                await record_daily_usage(
                    clients.pg_pool,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    cost_usd=usage.estimated_cost_usd,
                )

            # Only cache verified answers so hallucinated citations never persist
            if dense_vec is not None and full_answer and audit.all_valid:
                await store_cache_entry(
                    qdrant=clients.qdrant,
                    dense_vec=dense_vec,
                    query_sha256=query_hash,
                    doc_id=payload.doc_id,
                    corpus_version=corpus_ver,
                    llm_provider=settings.llm_provider,
                    answer_markdown=full_answer,
                    chunks=hits,
                    model_id=usage.model_id,
                )

            done = SSEDoneEvent(
                latencies_ms=LatenciesMs(
                    guardrail=round(guardrail_ms, 2),
                    cache=round(cache_ms, 2),
                    retrieval=round(retrieval_ms, 2),
                    ttft=round(ttft_ms, 2) if ttft_ms is not None else None,
                    total=round((time.perf_counter() - t0) * 1000.0, 2),
                ),
                usage=TokenUsage(
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                ),
                estimated_cost_usd=usage.estimated_cost_usd,
                model_id=usage.model_id,
                reasoning_effort=usage.reasoning_effort,
                citations_verified=audit.all_valid,
                unverified_citations=audit.unverified_tags,
            )
            yield _format_sse("done", done.model_dump_json())
        finally:
            final_total_ms = (time.perf_counter() - t0) * 1000.0
            record_and_schedule_telemetry(
                clients.pg_pool,
                QueryTelemetryRecord(
                    correlation_id=corr_id,
                    query_hash=query_hash or compute_query_sha256(payload.query),
                    doc_filter=payload.doc_id,
                    cache_hit=cache_hit_flag,
                    guardrail_triggered=guardrail_triggered,
                    pii_redacted=pii_redacted_flag,
                    refused=refused_flag,
                    guardrail_ms=guardrail_ms,
                    cache_ms=cache_ms,
                    retrieval_ms=retrieval_ms,
                    ttft_ms=ttft_ms,
                    total_ms=final_total_ms,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    estimated_cost_usd=usage.estimated_cost_usd,
                    model_id=None if refused_flag else usage.model_id,
                ),
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
