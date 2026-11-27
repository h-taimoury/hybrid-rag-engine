CREATE TABLE IF NOT EXISTS documents (
    doc_id       TEXT PRIMARY KEY,
    filename     TEXT NOT NULL,
    title        TEXT NOT NULL,
    sha256       CHAR(64) NOT NULL UNIQUE,
    page_count   INT NOT NULL,
    ingested_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id       UUID PRIMARY KEY,
    doc_id         TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    chunk_index    INT NOT NULL,
    page_number    INT NOT NULL,
    section_header TEXT,
    text           TEXT NOT NULL,
    token_count    INT NOT NULL,
    bboxes_json    JSONB NOT NULL DEFAULT '[]'::jsonb,
    UNIQUE (doc_id, chunk_index)
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_page ON chunks (doc_id, page_number);

CREATE TABLE IF NOT EXISTS query_telemetry (
    id                  UUID PRIMARY KEY,
    correlation_id      UUID NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    query_hash          CHAR(64) NOT NULL,
    doc_filter          TEXT,
    cache_hit           BOOLEAN NOT NULL DEFAULT FALSE,
    guardrail_triggered TEXT,
    pii_redacted        BOOLEAN NOT NULL DEFAULT FALSE,
    refused             BOOLEAN NOT NULL DEFAULT FALSE,
    guardrail_ms        REAL NOT NULL DEFAULT 0,
    cache_ms            REAL NOT NULL DEFAULT 0,
    retrieval_ms        REAL NOT NULL DEFAULT 0,
    ttft_ms             REAL,
    total_ms            REAL NOT NULL,
    input_tokens        INT NOT NULL DEFAULT 0,
    output_tokens       INT NOT NULL DEFAULT 0,
    estimated_cost_usd  NUMERIC(10, 6) NOT NULL DEFAULT 0,
    model_id            TEXT
);
CREATE INDEX IF NOT EXISTS idx_telemetry_created ON query_telemetry (created_at DESC);

CREATE TABLE IF NOT EXISTS daily_usage (
    usage_date      DATE PRIMARY KEY,
    total_tokens    BIGINT NOT NULL DEFAULT 0,
    total_cost_usd  NUMERIC(10, 6) NOT NULL DEFAULT 0,
    request_count   INT NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS eval_runs (
    run_id                UUID PRIMARY KEY,
    git_sha               TEXT NOT NULL,
    tier                  TEXT NOT NULL CHECK (tier IN ('tier1_ci', 'tier2_release')),
    dataset_version       TEXT NOT NULL,
    created_at            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    recall_at_5           REAL,
    mrr                   REAL,
    guardrail_catch_rate  REAL,
    citation_faithfulness REAL,
    refusal_accuracy      REAL,
    p95_latency_ms        REAL,
    cases_json            JSONB NOT NULL
);