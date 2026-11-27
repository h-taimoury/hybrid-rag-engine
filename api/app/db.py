import logging

import asyncpg
from qdrant_client import AsyncQdrantClient

from app.config import Settings

logger = logging.getLogger(__name__)


class DataClients:
    def __init__(self, settings: Settings):
        self._settings = settings
        self.pg_pool: asyncpg.Pool | None = None
        self.qdrant: AsyncQdrantClient | None = None

    async def startup(self) -> None:
        self.pg_pool = await asyncpg.create_pool(
            dsn=self._settings.database_url,
            min_size=2,
            max_size=10,
            command_timeout=10,
        )
        self.qdrant = AsyncQdrantClient(url=self._settings.qdrant_url, timeout=5.0)
        logger.info("Data clients initialized")

    async def shutdown(self) -> None:
        if self.pg_pool is not None:
            await self.pg_pool.close()
        if self.qdrant is not None:
            await self.qdrant.close()
        logger.info("Data clients closed")

    async def check_postgres(self) -> bool:
        if self.pg_pool is None:
            return False
        try:
            async with self.pg_pool.acquire() as conn:
                return await conn.fetchval("SELECT 1") == 1
        except Exception:
            logger.exception("Postgres healthcheck failed")
            return False

    async def check_qdrant(self) -> bool:
        if self.qdrant is None:
            return False
        try:
            await self.qdrant.get_collections()
            return True
        except Exception:
            logger.exception("Qdrant healthcheck failed")
            return False
