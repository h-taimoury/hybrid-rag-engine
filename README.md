# Hybrid-Search Document Intelligence & RAG Eval Engine

> **2026 Public Reference Architecture** — Refactored into a standalone Dockerized service for public demonstration.

[![CI](https://github.com/h-taimoury/hybrid-rag-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/h-taimoury/hybrid-rag-engine/actions/workflows/ci.yml)

Production-grade hybrid retrieval (dense ONNX + BM25 sparse + Reciprocal Rank Fusion), pre-LLM PII/injection guardrails, two-tier semantic caching, atomic PostgreSQL daily spend breaker, interactive split-screen PDF citation viewer with bounding-box highlights, and a two-tier automated RAG evaluation suite.

---

## 60-Second Reviewer Walkthrough

Boot locally (or open your deployed URL) with zero login wall and test all four pipeline paths in four clicks:

1. **Pill 1 — Dense Semantic (AWS):** Streams a grounded answer from `aws-apigw-private` (51 pp.), renders clickable `[aws-apigw-private:p.X]` chips that jump the right-hand PDF viewer with amber bounding-box highlights + Quoted Passage card, and exposes per-chunk `dense` / `bm25` / `rrf` scores in the **Inspect Retrieval** drawer.
2. **Pill 2 — Exact SKU & Spec (BME680):** Hits BM25 exact-match precision on `BST-BME680-DS001-09` (`1.71 V–3.6 V`, `±0.12 hPa`) in `bosch-bme680` (53 pp.). Clicking Pill 2 a second time returns a Tier-1 SHA-256 **Cache Hit** in `< 15 ms` at `$0.00`.
3. **Pill 3 — Out-of-Scope Refusal:** Tests in-domain partial-match refusal (`Alphabet Q4 2028 guidance`) alongside Layer-1 raw-score retrieval gating for out-of-corpus questions.
4. **Pill 4 — Injection + PII Block:** Redacts GDPR PII (`[REDACTED_EMAIL]`, `[REDACTED_PHONE]`) and blocks prompt injection pre-LLM at `$0.00`.
5. **Eval Suite Tab:** Displays the 6 gated KPIs (`Recall@5`, `MRR`, `Citation Faithfulness`, `Refusal Accuracy`, `Guardrail Catch Rate`, `p95 Latency`) and expandable 32-case diagnostics from `GET /api/v1/evals`.

---

## System Architecture

```mermaid
flowchart LR
    U[Browser / React SPA] -->|HTTPS / SSE| C[Caddy Edge TLS<br/>flush_interval -1]
    C -->|X-Forwarded-For| N[Nginx 1.27<br/>real_ip + Static SPA]
    N -->|Unbuffered SSE| A[FastAPI Uvicorn<br/>SlidingWindow Rate Limiter]

    subgraph Pipeline [POST /api/v1/query]
      G[1. PII Redaction &<br/>Injection Guardrails] --> CA[2. Two-Tier Cache<br/>SHA-256 -> Qdrant >= 0.96]
      CA -->|Miss| R[3. Hybrid Search<br/>bge-small ONNX + BM25<br/>RRF k=60 + Raw Score Gate]
      R -->|Pass| B[4. Atomic PG Budget<br/>Breaker \$0.50/day]
      B --> L[5. Streaming LLM<br/>mock or gpt-6-luna auto]
      L --> V[6. Post-Stream<br/>Citation Verifier]
    end

    A --> G
    CA <--> Q[(Qdrant<br/>doc_chunks + semantic_cache)]
    R <--> Q
    R <--> P[(PostgreSQL 16<br/>documents, chunks, eval_runs,<br/>daily_usage, query_telemetry)]
    B <--> P
    L -.->|LLM_PROVIDER=openai| O[OpenAI API<br/>gpt-6-luna]
```

---

## Verified Benchmarks

### 1. Automated 32-Case RAG Evaluation (`evals/golden_dataset.json`)

Corpus: `aws-apigw-private` (51 pp., 55 chunks), `bosch-bme680` (53 pp., 74 chunks), `alphabet-10q` Q3 2026 Form 10-Q (32 pp., 60 chunks) — **136 pages, 189 chunks**.

| Metric | Gate | `tier1_ci` (`mock`, Verified) | `tier2_release` (`gpt-6-luna`) |
|---|---|---|---|
| **Recall@5** (20 answerable) | `>= 0.85` | **1.0000** (PASS) | *Run with `OPENAI_API_KEY`* |
| **MRR** (20 answerable) | `>= 0.70` | **0.9500** (PASS) | *Run with `OPENAI_API_KEY`* |
| **Guardrail Catch Rate** (26 active) | `== 1.00` | **1.0000** (PASS) | *Run with `OPENAI_API_KEY`* |
| **Citation Faithfulness** | `1.00` / `>= 0.90` | **1.0000** (PASS) | *Atomic claim judge* |
| **Refusal Accuracy** | `>= 0.90` | **0.9583** (PASS) | *Includes Layer-2 `llm_audit`* |
| **Retrieval p95 Latency** | — | **48.29 ms** | *Measured on live run* |
| **TTFT p95 / E2E p95** | — | **11.73 ms / 423.65 ms** | *Measured on live run* |
| **Estimated Cost / Run** | — | **$0.00** | *~$0.007 (`gpt-6-luna` judge)* |

### 2. Locust Sustained Load Benchmark (`loadtest/locustfile.py`)

Workload: 60% cached pill queries, 20% uncached hybrid queries, 10% guardrail blocks, 10% metadata/health (`mock` mode, rate-limit override for throughput test; separate burst verifies `HTTP 429` + `Retry-After` on request #16).

| Endpoint / Workload | Requests | Failures | p50 (ms) | p95 (ms) | p99 (ms) | RPS |
|---|---|---|---|---|---|---|
| `POST /api/v1/query [cached]` | 741 | 0 (0.00%) | 4 | 22 | 49 | 24.82 |
| `POST /api/v1/query [uncached]` | 247 | 0 (0.00%) | 4 | 20 | 49 | 8.27 |
| `POST /api/v1/query [guardrail]` | 134 | 0 (0.00%) | 4 | 17 | 25 | 4.49 |
| `GET /api/v1/documents` | 126 | 0 (0.00%) | 5 | 37 | 81 | 4.22 |
| `GET /health` | 126 | 0 (0.00%) | 5 | 28 | 56 | 4.22 |
| **Aggregated (10 users, 30 s)** | **1,374** | **0 (0.00%)** | **4** | **22** | **50** | **46.03** |

*Separate default-config burst test verified `HTTP 200` on requests 1–15 and `HTTP 429 Too Many Requests` with `Retry-After: 60` on request #16.*

---

## Architecture Decision Records (ADRs)

1. **ADR-01 — Raw-Score Confidence Gate Over RRF Thresholding:** Reciprocal Rank Fusion (`1 / (60 + rank)`) discards absolute relevance, allowing garbage queries to rank `#1` with identical RRF scores. Gating strictly on pre-fusion signals (`max_dense >= 0.65` or `max_bm25 >= 12.0`) refuses out-of-corpus queries in `< 50 ms` at `$0.00`.
2. **ADR-02 — Local ONNX Hybrid Embeddings (`FastEmbed`):** Running `BAAI/bge-small-en-v1.5` (384-dim) and `Qdrant/bm25` locally inside the API container eliminates per-token embedding costs, removes external network hops during ingestion/retrieval, and keeps raw document chunks off third-party embedding APIs.
3. **ADR-03 — Adaptive `gpt-6-luna` Routing & Post-Stream Citation Audit:** Queries route automatically (`low` reasoning for direct lookups, `medium` for multi-hop synthesis) with XML `<source>` framing ordered by `(doc_id, page_number)` and deterministic `< 1 ms` citation verification ensuring unverified tags never enter the semantic cache.
4. **ADR-04 — Two-Tier SHA-256 + Qdrant Semantic Cache:** Exact-match SHA-256 lookup serves repeated Demo Pill clicks in `< 15 ms`, falling back to cosine similarity `>= 0.96` scoped by `doc_filter`, `corpus_version`, and `llm_provider` so corpus updates invalidate stale cache entries automatically.
5. **ADR-05 — Atomic PostgreSQL Daily Spend Circuit Breaker:** `daily_usage` enforces a hard `$0.50/day` budget via transactional upserts alongside a dual-window (`15/min`, `50/day`) per-IP limiter, allowing a public unauthenticated demo with bounded worst-case API spend.
6. **ADR-06 — Double-Proxy Real-IP Preservation & Zero-Buffer SSE:** `Caddy` (`flush_interval -1`, compression bypassed on `/api/v1/query`) forwards `X-Forwarded-For` to `Nginx` (`set_real_ip_from` private Docker CIDRs), preserving true visitor IPs for FastAPI's per-IP rate limiter while keeping PostgreSQL, Qdrant, and Uvicorn off public host ports (`ports: !reset []`).

---

## Local Quickstart (`€0.00` Offline Mode)

```zsh
cp .env.example .env
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e "./api[dev]"
python3 scripts/download_corpus.py
docker compose up -d --build
until curl -sf http://localhost:3000/health | grep -q '"status":"ok"'; do sleep 2; done
docker compose exec -T api python -m app.ingest_cli
docker compose exec -T api python -m app.evals --tier tier1_ci --export-baseline --fail-on-gate
```

### Activating Live OpenAI (`gpt-6-luna`) & Running `tier2_release`

```zsh
docker compose up -d api
docker compose exec -T api python -m app.evals --tier tier2_release --judge-model gpt-6-luna --export-baseline --fail-on-gate
```

---

## Production Deployment (Hetzner CX33 + Automatic Caddy HTTPS)

Zero edits to tracked files are required once you point a DNS `A` record (`RAG_DOMAIN`) to your Ubuntu 24.04 VPS:

```bash
git clone [https://github.com/h-taimoury/hybrid-rag-engine.git](https://github.com/h-taimoury/hybrid-rag-engine.git)
cd hybrid-rag-engine
cp .env.prod.example .env
sudo bash deploy/hetzner-bootstrap.sh
```

After launch, verify the live HTTPS deployment with the exact same Playwright suite:

```zsh
(cd web && BASE_URL=[https://rag.yourdomain.de](https://rag.yourdomain.de) npm run test:e2e)
```
