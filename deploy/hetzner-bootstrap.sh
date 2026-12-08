#!/usr/bin/env bash
set -euo pipefail

# Ubuntu 24.04 Hetzner CX33 bootstrap for Hybrid RAG Engine + shared Caddy edge.
# Usage:
#   1. cp .env.prod.example .env && nano .env
#   2. sudo bash deploy/hetzner-bootstrap.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

if [[ ! -f .env ]]; then
  echo "ERROR: .env not found. Run: cp .env.prod.example .env && edit secrets first." >&2
  exit 1
fi

set -a
source .env
set +a

if [[ "${POSTGRES_PASSWORD:-}" == "" || "${POSTGRES_PASSWORD}" == "rag_dev_change_me" || "${POSTGRES_PASSWORD}" == "replace-with-strong-32-char-password" ]]; then
  echo "ERROR: Set a strong POSTGRES_PASSWORD in .env before deploying." >&2
  exit 1
fi

if [[ "${LLM_PROVIDER:-mock}" == "openai" && ( "${OPENAI_API_KEY:-}" == "" || "${OPENAI_API_KEY}" == sk-replace* ) ]]; then
  echo "ERROR: LLM_PROVIDER=openai requires a real OPENAI_API_KEY in .env." >&2
  exit 1
fi

if [[ "${RAG_DOMAIN:-rag.example.com}" == "rag.example.com" ]]; then
  echo "ERROR: Set your real RAG_DOMAIN and ACME_EMAIL in .env before deploying." >&2
  exit 1
fi

echo "==> Installing Docker Engine & UFW firewall (if missing)..."
if ! command -v docker >/dev/null 2>&1; then
  apt-get update -y
  apt-get install -y ca-certificates curl gnupg ufw python3 python3-pip
  install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  chmod a+r /etc/apt/keyrings/docker.asc
  echo \
    "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu \
    $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | tee /etc/apt/sources.list.d/docker.list >/dev/null
  apt-get update -y
  apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
fi

echo "==> Locking UFW firewall to SSH (22), HTTP (80), HTTPS (443)..."
ufw default deny incoming
ufw default allow outgoing
ufw allow 22/tcp
ufw allow 80/tcp
ufw allow 443/tcp
ufw allow 443/udp
ufw --force enable

echo "==> Ensuring shared Docker network edge_proxy exists..."
docker network inspect edge_proxy >/dev/null 2>&1 || docker network create edge_proxy

echo "==> Downloading & trimming 3-PDF corpus..."
python3 -m pip install --quiet --break-system-packages pymupdf >/dev/null 2>&1 || true
python3 scripts/download_corpus.py

echo "==> Building and starting production stack..."
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
docker compose -f deploy/docker-compose.caddy.yml up -d

echo "==> Waiting for API container health..."
until docker compose -f docker-compose.yml -f docker-compose.prod.yml exec -T api \
  python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)" >/dev/null 2>&1; do
  sleep 2
done

echo "==> Running idempotent corpus ingestion..."
docker compose -f docker-compose.yml -f docker-compose.prod.yml exec -T api python -m app.ingest_cli

echo "==> Running HTTPS smoke check & Demo Pill cache warmup..."
bash deploy/warmup_and_smoke.sh "https://${RAG_DOMAIN}"
