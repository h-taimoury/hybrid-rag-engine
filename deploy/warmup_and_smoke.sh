#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${1:-http://localhost:3000}"
echo "==> Running post-deploy smoke & cache warmup against ${BASE_URL}"

echo "1. Checking /health..."
curl -fsS "${BASE_URL}/health" | grep -q '"status":"ok"'
echo "   OK: /health"

echo "2. Checking /api/v1/documents (3 PDFs expected)..."
DOCS_JSON="$(curl -fsS "${BASE_URL}/api/v1/documents")"
echo "${DOCS_JSON}" | grep -q '"alphabet-10q"'
echo "${DOCS_JSON}" | grep -q '"aws-apigw-private"'
echo "${DOCS_JSON}" | grep -q '"bosch-bme680"'
echo "   OK: 3 corpus documents indexed"

echo "3. Checking inline PDF HEAD endpoint..."
curl -fsSI "${BASE_URL}/api/v1/documents/bosch-bme680/pdf" | grep -iq 'content-type: application/pdf'
echo "   OK: PDF streaming headers valid"

echo "4. Checking /api/v1/evals..."
curl -fsS "${BASE_URL}/api/v1/evals" | grep -q '"recall_at_5"'
echo "   OK: Eval baseline available"

warm_query() {
  local label="$1"
  local payload="$2"
  echo "5. Warming ${label}..."
  curl -fsS -N -X POST "${BASE_URL}/api/v1/query" \
    -H "Content-Type: application/json" \
    -d "${payload}" > /dev/null
}

warm_query "Pill 1 (Dense Semantic AWS)" \
  '{"query":"How does Amazon API Gateway securely connect to private VPC workloads without exposing endpoints to the public internet?"}'

warm_query "Pill 2 (Exact SKU BME680)" \
  '{"query":"What are the exact supply voltage range, relative pressure accuracy, and document number for the BME680 sensor?"}'

warm_query "Pill 2 Repeat (Verify Tier-1 SHA-256 Cache Hit)" \
  '{"query":"What are the exact supply voltage range, relative pressure accuracy, and document number for the BME680 sensor?"}'

echo "==> Smoke test & Demo Pill cache warmup complete."
