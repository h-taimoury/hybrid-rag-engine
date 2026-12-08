export interface BBoxRect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  page_w: number;
  page_h: number;
}

export interface ChunkHit {
  chunk_id: string;
  doc_id: string;
  page_number: number;
  section_header: string | null;
  dense_score: number;
  bm25_score: number;
  rrf_score: number;
  text: string;
  bboxes: BBoxRect[];
}

export interface DocumentInfo {
  doc_id: string;
  filename: string;
  title: string;
  page_count: number;
  chunk_count: number;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  postgres: boolean;
  qdrant: boolean;
  version: string;
  llm_provider: string | null;
  model_id: string | null;
}

export interface SSEMetaEvent {
  correlation_id: string;
  cache_hit: boolean;
  pii_redacted: boolean;
  redacted_query: string;
  chunks: ChunkHit[];
}

export interface SSETokenEvent {
  delta: string;
}

export type RefusalReason =
  | "prompt_injection"
  | "insufficient_evidence"
  | "budget_exceeded";

export interface SSERefusalEvent {
  reason: RefusalReason;
  message: string;
}

export interface LatenciesMs {
  guardrail: number;
  cache: number;
  retrieval: number;
  ttft: number | null;
  total: number;
}

export interface TokenUsage {
  input_tokens: number;
  output_tokens: number;
}

export interface SSEDoneEvent {
  latencies_ms: LatenciesMs;
  usage: TokenUsage;
  estimated_cost_usd: number;
  model_id: string | null;
  reasoning_effort: string | null;
  citations_verified: boolean | null;
  unverified_citations: string[];
}

export interface EvalRunSummary {
  run_id: string;
  git_sha: string;
  tier: "tier1_ci" | "tier2_release";
  dataset_version: string;
  created_at: string;
  recall_at_5: number | null;
  mrr: number | null;
  guardrail_catch_rate: number | null;
  citation_faithfulness: number | null;
  refusal_accuracy: number | null;
  p95_latency_ms: number | null;
  gate_passed: boolean | null;
  source: "postgres" | "baseline_snapshot";
}

export interface EvalJudgeClaim {
  claim: string;
  supported: boolean;
  reason?: string;
}

export interface EvalCaseRecord {
  id: string;
  category: string;
  query?: string;
  status?: string;
  passed: boolean | null;
  expected_doc_id?: string | null;
  expected_pages?: number[];
  refusal_layer?: string | null;
  hit_at_5?: boolean | number | null;
  mrr?: number | null;
  faithfulness?: number | null;
  valid_tags?: string[];
  unverified_tags?: string[];
  judge_claims?: EvalJudgeClaim[];
  refused?: boolean;
  refusal_reason?: string | null;
  pii_redacted?: boolean;
  guardrail_triggered?: string | null;
  retrieval_ms?: number | null;
  ttft_ms?: number | null;
  e2e_ms?: number | null;
  top_chunks?: Array<{
    doc_id: string;
    page?: number;
    page_number?: number;
    dense_score?: number;
    bm25_score?: number;
    rrf_score?: number;
  }>;
}

export interface EvalCasesPayload {
  meta?: {
    model_id?: string | null;
    judge_model?: string | null;
    total_cases?: number;
    refusal_recall?: number | null;
    false_refusal_rate?: number | null;
    estimated_cost_usd?: number | null;
  };
  stage_latencies_ms?: {
    retrieval_p95?: number | null;
    ttft_p95?: number | null;
    e2e_p95?: number | null;
  };
  gates?: {
    passed?: boolean;
    thresholds?: Record<string, number>;
    checks?: Record<string, boolean>;
  };
  cases?: EvalCaseRecord[];
}

export interface EvalRunDetail extends EvalRunSummary {
  cases_json: EvalCasesPayload;
}

export interface EvalListResponse {
  latest: EvalRunSummary | null;
  runs: EvalRunSummary[];
}

export interface ChatTurn {
  id: string;
  query: string;
  docFilter: string | null;
  createdAt: string;
  streaming: boolean;
  answerMarkdown: string;
  meta: SSEMetaEvent | null;
  refusal: SSERefusalEvent | null;
  done: SSEDoneEvent | null;
  error: string | null;
}

export interface PdfFocusTarget {
  docId: string;
  pageNumber: number;
  bboxes: BBoxRect[];
  quoteText?: string;
  sectionHeader?: string | null;
  chunkId?: string;
}
