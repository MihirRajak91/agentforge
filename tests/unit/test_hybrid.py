from unittest.mock import AsyncMock, call

import pytest
from langchain_core.documents import Document

from app.rag.hybrid import HybridRetriever
from app.rag.store import SearchHit, VectorStore

pytestmark = pytest.mark.asyncio


def passage(i, text, source="sample.md"):
    return Document(
        page_content=text,
        metadata={"source": source, "chunk_index": i, "line_start": 1 + i},
    )


async def test_candidate_depth_changes_fusion_before_final_limit():
    keyword = passage(0, "Book drop")
    shared = passage(1, "The outdoor book drop is outside.")
    dense_only = passage(2, "Return slot")
    store = AsyncMock(spec=VectorStore)
    store.source_documents.return_value = [keyword, shared, dense_only]
    store.search.return_value = [SearchHit(shared, 0.9), SearchHit(dense_only, 0.8)]
    model = AsyncMock()
    model.aembed_query.return_value = [1.0]
    async with HybridRetriever.open(store, model, "sample.md") as retriever:
        [winner] = await retriever.search("book drop", candidates=2, limit=1, k=1)
        assert winner.document == shared
        assert winner.score == pytest.approx(1 / 3 + 1 / 2)
        store.search.return_value = [SearchHit(shared, 0.9)]
        tied = await retriever.search("book drop", candidates=1, limit=2, k=1)
        assert [hit.document for hit in tied] == [keyword, shared]
        assert [hit.score for hit in tied] == [0.5, 0.5]
    store.source_documents.assert_awaited_once_with("sample.md")
    assert store.search.await_args_list == [
        call([1.0], source="sample.md", limit=2),
        call([1.0], source="sample.md", limit=1),
    ]


async def test_either_retriever_can_supply_the_only_match():
    laptop = passage(0, "Laptop loans")
    store = AsyncMock(spec=VectorStore)
    store.source_documents.return_value = [laptop]
    store.search.side_effect = [[], [SearchHit(laptop, 0.7)]]
    async with HybridRetriever.open(store, AsyncMock(), "sample.md") as retriever:
        keyword = await retriever.search("laptop")
        dense = await retriever.search("computer")
    assert keyword == dense
    assert keyword[0].document.metadata["line_start"] == 1
    assert keyword[0].score == pytest.approx(1 / 61)


async def test_unindexed_source_skips_embedding_and_search():
    store = AsyncMock(spec=VectorStore)
    store.source_documents.return_value = []
    model = AsyncMock()
    async with HybridRetriever.open(store, model, "missing.md") as retriever:
        assert await retriever.search("laptop") == []
    model.aembed_query.assert_not_awaited()
    store.search.assert_not_awaited()


async def test_mixed_keyword_sources_are_rejected():
    store = AsyncMock(spec=VectorStore)
    store.source_documents.return_value = [passage(0, "Laptop", "other.md")]
    with pytest.raises(ValueError, match="selected source"):
        async with HybridRetriever.open(store, AsyncMock(), "sample.md"):
            pytest.fail("Mixed sources should not be searchable")


async def test_changed_dense_chunk_rejected_even_when_absent_from_keyword_hits():
    store = AsyncMock(spec=VectorStore)
    store.source_documents.return_value = [passage(0, "Laptop"), passage(1, "Desk")]
    store.search.return_value = [SearchHit(passage(1, "Changed"), 0.9)]
    async with HybridRetriever.open(store, AsyncMock(), "sample.md") as retriever:
        with pytest.raises(ValueError, match="Reopen"):
            await retriever.search("laptop")


@pytest.mark.parametrize(
    "options", [{"limit": 0}, {"candidates": 0}, {"k": -1}, {"query": " "}]
)
async def test_invalid_search_skips_embedding(options):
    store = AsyncMock(spec=VectorStore)
    store.source_documents.return_value = [passage(0, "Laptop")]
    model = AsyncMock()
    async with HybridRetriever.open(store, model, "sample.md") as retriever:
        with pytest.raises(ValueError):
            await retriever.search(**({"query": "laptop"} | options))
    model.aembed_query.assert_not_awaited()
