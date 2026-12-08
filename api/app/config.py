from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "hybrid-rag-engine"
    app_version: str = "0.5.0"
    app_env: str = "development"
    log_level: str = "INFO"
    cors_origins: str = "http://localhost:3000,http://localhost:8080"

    database_url: str = "postgresql://rag:rag_dev_change_me@postgres:5432/rag"
    qdrant_url: str = "http://qdrant:6333"

    llm_provider: Literal["mock", "openai"] = "mock"
    llm_model: str = "gpt-6-luna"
    llm_reasoning_effort: Literal["auto", "none", "low", "medium", "high"] = "auto"
    openai_api_key: str = ""
    dense_embed_model: str = "BAAI/bge-small-en-v1.5"
    sparse_embed_model: str = "Qdrant/bm25"

    evals_dir: str = ""
    pdfs_dir: str = ""

    rate_limit_per_min: int = 15
    rate_limit_per_day: int = 50
    daily_budget_usd: float = 0.50

    confidence_min_dense: float = 0.65
    confidence_min_bm25: float = 12.0
    semantic_cache_threshold: float = 0.96

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def has_openai_key(self) -> bool:
        key = self.openai_api_key.strip()
        return bool(key) and not key.startswith("sk-replace")

    @property
    def resolved_evals_dir(self) -> Path:
        if self.evals_dir.strip():
            return Path(self.evals_dir.strip())
        container_path = Path("/app/evals")
        if container_path.exists():
            return container_path
        return Path(__file__).resolve().parents[2] / "evals"

    @property
    def resolved_pdfs_dir(self) -> Path:
        if self.pdfs_dir.strip():
            return Path(self.pdfs_dir.strip())
        container_path = Path("/app/data/pdfs")
        if container_path.exists():
            return container_path
        return Path(__file__).resolve().parents[2] / "data" / "pdfs"


@lru_cache
def get_settings() -> Settings:
    return Settings()
