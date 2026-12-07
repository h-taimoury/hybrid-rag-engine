from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    doc_id: str | None = Field(default=None, pattern=r"^[a-z0-9-]+$")


class BBoxRect(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float
    page_w: float
    page_h: float


class ChunkHit(BaseModel):
    chunk_id: str
    doc_id: str
    page_number: int
    section_header: str | None = None
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    text: str
    bboxes: list[BBoxRect] = Field(default_factory=list)


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    title: str
    page_count: int
    chunk_count: int


class SSEMetaEvent(BaseModel):
    correlation_id: str
    cache_hit: bool = False
    pii_redacted: bool = False
    redacted_query: str
    chunks: list[ChunkHit] = Field(default_factory=list)


class SSETokenEvent(BaseModel):
    delta: str


class SSERefusalEvent(BaseModel):
    reason: Literal["prompt_injection", "insufficient_evidence", "budget_exceeded"]
    message: str


class LatenciesMs(BaseModel):
    guardrail: float = 0.0
    cache: float = 0.0
    retrieval: float = 0.0
    ttft: float | None = None
    total: float = 0.0


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0


class SSEDoneEvent(BaseModel):
    latencies_ms: LatenciesMs
    usage: TokenUsage
    estimated_cost_usd: float = 0.0
    model_id: str | None = None
    reasoning_effort: str | None = None
    citations_verified: bool | None = None
    unverified_citations: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    postgres: bool
    qdrant: bool
    version: str
    llm_provider: str | None = None
    model_id: str | None = None


class EvalRunSummary(BaseModel):
    run_id: str
    git_sha: str
    tier: Literal["tier1_ci", "tier2_release"]
    dataset_version: str
    created_at: datetime
    recall_at_5: float | None = None
    mrr: float | None = None
    guardrail_catch_rate: float | None = None
    citation_faithfulness: float | None = None
    refusal_accuracy: float | None = None
    p95_latency_ms: float | None = None
    gate_passed: bool | None = None
    source: Literal["postgres", "baseline_snapshot"] = "postgres"


class EvalRunDetail(EvalRunSummary):
    cases_json: dict[str, Any]


class EvalListResponse(BaseModel):
    latest: EvalRunSummary | None = None
    runs: list[EvalRunSummary] = Field(default_factory=list)
