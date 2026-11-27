from prometheus_client import Counter, Histogram

HTTP_REQUESTS_TOTAL = Counter(
    "rag_http_requests_total",
    "Total HTTP requests by method, path, and status code",
    ["method", "path", "status"],
)

HTTP_REQUEST_LATENCY_SECONDS = Histogram(
    "rag_http_request_latency_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
    buckets=(0.01, 0.05, 0.1, 0.15, 0.25, 0.5, 1.0, 2.0, 5.0),
)

PIPELINE_STAGE_LATENCY_MS = Histogram(
    "rag_pipeline_stage_latency_ms",
    "Latency per RAG pipeline stage in milliseconds",
    ["stage"],
    buckets=(1, 5, 15, 30, 60, 150, 250, 500, 1200, 2500, 5000),
)

CACHE_EVENTS_TOTAL = Counter(
    "rag_cache_events_total",
    "Semantic and exact cache lookups by outcome",
    ["outcome"],  # exact_hit | semantic_hit | miss
)

GUARDRAIL_TRIGGERS_TOTAL = Counter(
    "rag_guardrail_triggers_total",
    "Guardrail and refusal triggers by reason",
    [
        "reason"
    ],  # prompt_injection | pii_redacted | insufficient_evidence | budget_exceeded
)

TOKEN_SPEND_USD_TOTAL = Counter(
    "rag_token_spend_usd_total",
    "Cumulative estimated LLM token spend in USD",
    ["model_id"],
)
