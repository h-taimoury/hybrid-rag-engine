import asyncio
from dataclasses import dataclass

from fastembed import SparseTextEmbedding, TextEmbedding


@dataclass(slots=True)
class SparseVec:
    indices: list[int]
    values: list[float]


class LocalHybridEmbedder:
    """CPU ONNX dense + BM25 sparse embedder offloaded to worker threads."""

    def __init__(self, dense_model_name: str, sparse_model_name: str):
        self.dense_model_name = dense_model_name
        self.sparse_model_name = sparse_model_name
        self._dense: TextEmbedding | None = None
        self._sparse: SparseTextEmbedding | None = None

    def load(self) -> None:
        if self._dense is None:
            self._dense = TextEmbedding(model_name=self.dense_model_name)
        if self._sparse is None:
            self._sparse = SparseTextEmbedding(model_name=self.sparse_model_name)

    def _embed_dense_docs_sync(self, texts: list[str]) -> list[list[float]]:
        self.load()
        assert self._dense is not None
        return [vec.tolist() for vec in self._dense.embed(texts)]

    def _embed_sparse_docs_sync(self, texts: list[str]) -> list[SparseVec]:
        self.load()
        assert self._sparse is not None
        return [
            SparseVec(
                indices=[int(i) for i in svec.indices.tolist()],
                values=[float(v) for v in svec.values.tolist()],
            )
            for svec in self._sparse.embed(texts)
        ]

    def _embed_dense_query_sync(self, query: str) -> list[float]:
        self.load()
        assert self._dense is not None
        return next(iter(self._dense.query_embed([query]))).tolist()

    def _embed_sparse_query_sync(self, query: str) -> SparseVec:
        self.load()
        assert self._sparse is not None
        svec = next(iter(self._sparse.query_embed([query])))
        return SparseVec(
            indices=[int(i) for i in svec.indices.tolist()],
            values=[float(v) for v in svec.values.tolist()],
        )

    async def embed_documents(
        self, texts: list[str]
    ) -> tuple[list[list[float]], list[SparseVec]]:
        dense_task = asyncio.to_thread(self._embed_dense_docs_sync, texts)
        sparse_task = asyncio.to_thread(self._embed_sparse_docs_sync, texts)
        return await asyncio.gather(dense_task, sparse_task)

    async def embed_query(self, query: str) -> tuple[list[float], SparseVec]:
        dense_task = asyncio.to_thread(self._embed_dense_query_sync, query)
        sparse_task = asyncio.to_thread(self._embed_sparse_query_sync, query)
        return await asyncio.gather(dense_task, sparse_task)
