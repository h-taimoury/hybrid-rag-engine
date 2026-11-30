import asyncio
import logging
from pathlib import Path

from app.config import get_settings
from app.db import DataClients
from app.embeddings import LocalHybridEmbedder
from app.ingestion import CORPUS_MANIFEST, ingest_pdf
from app.logging_config import configure_logging


async def run_ingestion(pdf_dir: Path) -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    logger = logging.getLogger("app.ingest_cli")

    clients = DataClients(settings)
    await clients.startup()
    embedder = LocalHybridEmbedder(
        dense_model_name=settings.dense_embed_model,
        sparse_model_name=settings.sparse_embed_model,
    )

    try:
        assert clients.pg_pool is not None and clients.qdrant is not None
        for doc in CORPUS_MANIFEST:
            pdf_path = pdf_dir / doc["filename"]
            if not pdf_path.exists():
                raise FileNotFoundError(
                    f"Missing {pdf_path}. Run `python scripts/download_corpus.py` first."
                )
            res = await ingest_pdf(
                pg_pool=clients.pg_pool,
                qdrant=clients.qdrant,
                embedder=embedder,
                pdf_path=pdf_path,
                doc_id=doc["doc_id"],
                title=doc["title"],
            )
            logger.info("Ingestion result: %s", res)
    finally:
        await clients.shutdown()


if __name__ == "__main__":
    default_dir = Path("/app/data/pdfs")
    if not default_dir.exists():
        default_dir = Path(__file__).resolve().parent.parent.parent / "data" / "pdfs"
    asyncio.run(run_ingestion(default_dir))
