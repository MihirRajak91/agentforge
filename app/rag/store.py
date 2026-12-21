"""PostgreSQL vector index isolated from the task database."""

import math
from dataclasses import dataclass

from langchain_core.documents import Document
from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Column,
    Index,
    Integer,
    MetaData,
    Table,
    Text,
    delete,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from app.rag.embeddings import DIMENSIONS, MODEL, REVISION

MODEL_ID = f"{MODEL}@{REVISION}"
metadata = MetaData()
chunks = Table(
    "document_chunks",
    metadata,
    Column("source", Text, primary_key=True),
    Column("chunk_index", Integer, primary_key=True),
    Column("model", Text, nullable=False),
    Column("content", Text, nullable=False),
    Column("metadata", JSONB, nullable=False),
    Column("embedding", Vector(DIMENSIONS), nullable=False),
)
Index(
    "ix_document_chunks_cosine",
    chunks.c.embedding,
    postgresql_using="hnsw",
    postgresql_ops={"embedding": "vector_cosine_ops"},
)


def vector_engine(database_url: str) -> AsyncEngine:
    """Reuse only local Compose login details, never the task database itself."""
    url = make_url(database_url)
    if url.host not in {"localhost", "127.0.0.1"} or url.query:
        raise ValueError("Expected a local Compose database URL without query options")
    return create_async_engine(
        url.set(host="127.0.0.1", port=5433, database="agentforge_vectors")
    )


def validate_vector(vector: list[float]) -> None:
    if (
        len(vector) != DIMENSIONS
        or not all(map(math.isfinite, vector))
        or not any(vector)
    ):
        raise ValueError(f"Expected a finite, nonzero {DIMENSIONS}-dimensional vector")


@dataclass(frozen=True)
class SearchHit:
    document: Document
    similarity: float


class VectorStore:
    def __init__(self, engine: AsyncEngine):
        self.engine = engine

    async def initialize(self) -> None:
        async with self.engine.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await conn.run_sync(metadata.create_all)

    async def replace_source(
        self, documents: list[Document], vectors: list[list[float]]
    ) -> None:
        """Atomically replace one source, including any stale tail chunks."""
        if not documents:
            raise ValueError("Expected at least one document chunk")
        source = documents[0].metadata["source"]
        rows = []
        for doc, vector in zip(documents, vectors, strict=True):
            if doc.metadata["source"] != source:
                raise ValueError("Index one source at a time")
            validate_vector(vector)
            rows.append(
                {
                    "source": source,
                    "chunk_index": doc.metadata["chunk_index"],
                    "model": MODEL_ID,
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "embedding": vector,
                }
            )
        async with self.engine.begin() as conn:
            await conn.execute(delete(chunks).where(chunks.c.source == source))
            await conn.execute(chunks.insert(), rows)

    async def source_documents(self, source: str) -> list[Document]:
        """Read the indexed text for one source and embedding revision, without vectors."""
        statement = (
            select(chunks.c.content, chunks.c.metadata)
            .where(chunks.c.source == source, chunks.c.model == MODEL_ID)
            .order_by(chunks.c.chunk_index)
        )
        async with self.engine.connect() as conn:
            rows = await conn.execute(statement)
            return [Document(page_content=text, metadata=meta) for text, meta in rows]

    async def search(
        self, vector: list[float], *, limit: int | None = 3, source: str | None = None
    ) -> list[SearchHit]:
        """Use limit=None to score every chunk of one source for comparison."""
        validate_vector(vector)
        if limit is None and source is None:
            raise ValueError("A full ranking requires a source")
        if limit is not None and limit < 1:
            raise ValueError("Limit must be positive")
        distance = chunks.c.embedding.cosine_distance(vector)
        statement = select(
            chunks.c.content, chunks.c.metadata, distance.label("distance")
        ).where(chunks.c.model == MODEL_ID)
        if source is not None:
            statement = statement.where(chunks.c.source == source)
        if limit is None:
            # Fetch all rows in source order, without an approximate nearest-neighbor scan.
            statement = statement.order_by(chunks.c.chunk_index)
        else:
            statement = statement.order_by(distance).limit(limit)
        async with self.engine.connect() as conn:
            rows = await conn.execute(statement)
            hits = [
                SearchHit(Document(page_content=content, metadata=meta), 1.0 - dist)
                for content, meta, dist in rows
            ]
        if limit is None:
            # Stable sort preserves source order when scores tie.
            hits.sort(key=lambda hit: hit.similarity, reverse=True)
        return hits
