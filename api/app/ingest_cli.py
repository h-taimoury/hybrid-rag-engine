import asyncio
import json

from app.config import get_settings
from app.db import DataClients
from app.embeddings import LocalHybridEmbedder
from app.ingestion import CORPUS_MANIFEST, ingest_pdf


async def run_ingestion() -> list[dict[str, object]]:
    settings = get_settings()
    clients = DataClients(settings)
    await clients.startup()
    results: list[dict[str, object]] = []
    try:
        embedder = LocalHybridEmbedder(
            dense_model_name=settings.dense_embed_model,
            sparse_model_name=settings.sparse_embed_model,
        )
        embedder.load()
        pdf_dir = settings.resolved_pdfs_dir
        for item in CORPUS_MANIFEST:
            res = await ingest_pdf(
                pg_pool=clients.pg_pool,
                qdrant=clients.qdrant,
                embedder=embedder,
                pdf_path=pdf_dir / item["filename"],
                doc_id=item["doc_id"],
                title=item["title"],
            )
            results.append(res)
    finally:
        await clients.shutdown()
    return results


def main() -> None:
    results = asyncio.run(run_ingestion())
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
