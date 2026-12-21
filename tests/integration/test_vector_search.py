"""Opt in with AGENTFORGE_TEST_VECTORS=1 and the rag Compose profile."""

import os
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.schema import CreateSchema, DropSchema

from app.core.config import get_settings
from app.rag.embeddings import DIMENSIONS, LocalEmbeddings
from app.rag.hybrid import HybridRetriever
from app.rag.ingestion import LocalTextLoader, split_document
from app.rag.store import VectorStore, vector_engine


@pytest.mark.skipif(
    os.getenv("AGENTFORGE_TEST_VECTORS") != "1",
    reason="Requires the local pgvector service and model weights",
)
@pytest.mark.asyncio
async def test_local_retrieval_and_reindexing():
    [doc] = LocalTextLoader(Path("docs/examples/library.md")).load()
    chunks = split_document(doc)
    model = LocalEmbeddings()
    vectors = await model.aembed_documents([chunk.page_content for chunk in chunks])
    assert len(vectors) == 4
    assert all(len(vector) == DIMENSIONS for vector in vectors)

    # Use a unique schema so the test never replaces the user's indexed sources.
    schema = "test_vectors_" + uuid4().hex
    engine = vector_engine(get_settings().database_url)
    sandbox = engine.execution_options(schema_translate_map={None: schema})
    store = VectorStore(sandbox)
    async with engine.begin() as conn:
        await conn.execute(CreateSchema(schema))
    try:
        await store.initialize()
        await store.replace_source(chunks, vectors)
        await store.replace_source(chunks, vectors)
        assert await store.search(vectors[0], source="missing.md") == []
        [first] = await store.search(vectors[0], source=doc.metadata["source"], limit=1)
        assert first.document == chunks[0]
        questions = [
            "How can I reserve a study space?",
            "How many people attended the weekend trial?",
            "What is the deadline for returning a borrowed computer?",
            "What time is the monthly book discussion?",
        ]
        for expected, question in zip(chunks, questions, strict=True):
            query = await model.aembed_query(question)
            hits = await store.search(query, limit=10)
            assert len(hits) == 4
            assert hits[0].document == expected
            scores = [hit.similarity for hit in hits]
            assert scores == sorted(scores, reverse=True)
            ranked = await store.search(
                query, source=doc.metadata["source"], limit=None
            )
            assert ranked == hits
            print(
                f"{question} -> lines {expected.metadata['line_start']}-{expected.metadata['line_end']}, {scores[0]:.4f}"
            )

        # Duplicate primary keys fail after deletion. The old rows must survive.
        with pytest.raises(IntegrityError):
            await store.replace_source([chunks[0]] * 2, [vectors[0]] * 2)
        assert len(await store.search(vectors[0], limit=10)) == 4
        await store.replace_source(chunks[:1], vectors[:1])
        [hit] = await store.search(vectors[0])
        assert hit.similarity == pytest.approx(1.0, abs=1e-5)

        # Compare every chunk of a single source, even when scores tie.
        other = [chunk.model_copy(deep=True) for chunk in chunks]
        for chunk in other:
            chunk.metadata["source"] = "other.md"
        await store.replace_source(other, [vectors[0]] * len(other))
        assert await store.source_documents(doc.metadata["source"]) == chunks[:1]
        await store.replace_source(chunks, vectors)
        async with HybridRetriever.open(store, model, doc.metadata["source"]) as hybrid:
            [equipment] = await hybrid.search("book drop", candidates=2, limit=1)
            assert equipment.document == chunks[2]
            assert equipment.score == pytest.approx(1 / 61 + 1 / 62)
            [dense_only] = await hybrid.search(
                "borrowed computer", candidates=2, limit=1
            )
            assert dense_only.document == chunks[2]
            assert dense_only.score == pytest.approx(1 / 61)
        assert len(await store.search(vectors[0], source="other.md")) == 3
        ranked = await store.search(vectors[0], source="other.md", limit=None)
        assert [hit.document for hit in ranked] == other
        with pytest.raises(ValueError, match="requires a source"):
            await store.search(vectors[0], limit=None)
    finally:
        async with engine.begin() as conn:
            await conn.execute(DropSchema(schema, cascade=True))
        await engine.dispose()
