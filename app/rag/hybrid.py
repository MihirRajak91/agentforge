"""Source-scoped keyword and vector retrieval with reciprocal rank fusion."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Self

from langchain_core.embeddings import Embeddings

from app.rag.bm25 import BM25Index
from app.rag.fusion import DEFAULT_RRF_K, FusedHit, chunk_key, reciprocal_rank_fusion
from app.rag.store import VectorStore

DEFAULT_CANDIDATES = 10


class HybridRetriever:
    """Reuse one in-memory keyword index for a short batch of queries."""

    def __init__(
        self, store: VectorStore, embeddings: Embeddings, source: str, index: BM25Index
    ):
        self.store = store
        self.embeddings = embeddings
        self.source = source
        self.index = index
        if any(doc.metadata["source"] != source for doc in index.documents):
            raise ValueError("Keyword passages must belong to the selected source")
        self._documents = {chunk_key(doc): doc for doc in index.documents}

    @classmethod
    @asynccontextmanager
    async def open(
        cls, store: VectorStore, embeddings: Embeddings, source: str
    ) -> AsyncIterator[Self]:
        documents = await store.source_documents(source)
        with BM25Index(documents) as index:
            yield cls(store, embeddings, source, index)

    async def search(
        self,
        query: str,
        *,
        candidates: int = DEFAULT_CANDIDATES,
        limit: int = 3,
        k: int = DEFAULT_RRF_K,
    ) -> list[FusedHit]:
        if not query.strip():
            raise ValueError("Enter a nonempty query")
        if candidates < 1 or limit < 1:
            raise ValueError("Candidates and limit must be positive")
        if k < 0:
            raise ValueError("RRF k must be nonnegative")
        if not self._documents:
            return []

        vector = await self.embeddings.aembed_query(query)
        dense = await self.store.search(vector, source=self.source, limit=candidates)
        # Re-indexing during a batch can invalidate the keyword snapshot.
        if any(
            self._documents.get(chunk_key(hit.document)) != hit.document
            for hit in dense
        ):
            raise ValueError("Indexed passages changed. Reopen the hybrid retriever.")
        lexical = self.index.search(query, limit=candidates)
        return reciprocal_rank_fusion(lexical, dense, k=k)[:limit]
