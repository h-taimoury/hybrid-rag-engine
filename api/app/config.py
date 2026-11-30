from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "hybrid-rag-engine"
    app_version: str = "0.1.0"
    app_env: str = "development"
    log_level: str = "INFO"
    cors_origins: str = "http://localhost:3000,http://localhost:8080"

    database_url: str = "postgresql://rag:rag_dev_change_me@postgres:5432/rag"
    qdrant_url: str = "http://qdrant:6333"

    llm_provider: str = "openai"
    llm_model: str = "gpt-4o-mini"
    openai_api_key: str = ""
    dense_embed_model: str = "BAAI/bge-small-en-v1.5"
    sparse_embed_model: str = "Qdrant/bm25"

    rate_limit_per_min: int = 15
    rate_limit_per_day: int = 50
    daily_budget_usd: float = 0.50

    confidence_min_dense: float = 0.65
    confidence_min_bm25: float = 12.0
    semantic_cache_threshold: float = 0.96

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
