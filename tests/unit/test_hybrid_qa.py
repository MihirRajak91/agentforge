import json
from unittest.mock import AsyncMock, call

import httpx
import pytest
from langchain_core.documents import Document

from app.core.config import Settings
from app.core.exceptions import PermanentTaskError, RetryableTaskError
from app.llm.langchain_library import LangChainLibrary, QAMetrics
from app.rag import RetrievalMode
from app.rag.bm25 import BM25Index
from app.rag.qa import AnswerDraft, EvidenceReview
from app.rag.store import SearchHit, VectorStore

pytestmark = pytest.mark.asyncio

SOURCE = "loans.md"
QUOTE = "Laptop loans last seven days."
USAGE = {
    "model": "fake",
    "prompt_tokens": 4,
    "completion_tokens": 1,
    "total_tokens": 5,
    "latency_ms": 1,
    "cost": 0.0,
    "finish_reason": "stop",
}


@pytest.fixture
def resources(monkeypatch):
    engine = AsyncMock()
    embeddings = AsyncMock()
    embeddings.aembed_query.side_effect = [[1], [2]]
    docs = [
        Document(
            page_content=text,
            metadata={"source": SOURCE, "chunk_index": i, "line_start": 10 + i},
        )
        for i, text in enumerate(["Sunday hours", "Study rooms", "Book club", QUOTE])
    ]
    store = AsyncMock(spec=VectorStore)
    store.source_documents.return_value = docs
    # Dense search alone always puts the correct chunk outside the first three.
    store.search.return_value = [
        SearchHit(doc, 0.9 - i * 0.1) for i, doc in enumerate(docs)
    ]
    monkeypatch.setattr("app.rag.qa._embeddings", lambda: embeddings)
    monkeypatch.setattr("app.rag.qa.vector_engine", lambda _: engine)
    monkeypatch.setattr("app.rag.qa.VectorStore", lambda _: store)
    return engine, store, embeddings


@pytest.mark.parametrize("trace", [False, True])
async def test_hybrid_retry_reuses_index_and_cites_promoted_passage(resources, trace):
    engine, store, embeddings = resources
    question = "How long can I borrow a computer?"
    miss = EvidenceReview(sufficient=False, evidence=[], suggested_query="laptop")
    evidence = [{"passage": 1, "quote": QUOTE}]
    review = EvidenceReview(sufficient=True, evidence=evidence, suggested_query=None)
    draft = AnswerDraft(answer="Seven days.", evidence=evidence)
    metrics = QAMetrics() if trace else None
    async with httpx.AsyncClient() as http:
        library = LangChainLibrary(http, Settings(database_url="unused"))
        library._structured = AsyncMock(
            side_effect=[(r, USAGE) for r in (miss, review, draft)]
        )
        result = await library.answer(
            question, source=SOURCE, retrieval=RetrievalMode.HYBRID, metrics=metrics
        )

    store.source_documents.assert_awaited_once_with(SOURCE)
    assert embeddings.aembed_query.await_args_list == [call(question), call("laptop")]
    assert store.search.await_args_list == [
        call([1], source=SOURCE, limit=10),
        call([2], source=SOURCE, limit=10),
    ]
    inputs = [
        json.loads(c.args[1]["request"]) for c in library._structured.await_args_list
    ]
    assert all(p["question"] == question for p in inputs)
    assert [len(p["passages"]) for p in inputs] == [3, 3, 1]
    assert all(p["text"] != QUOTE for p in inputs[0]["passages"])
    assert inputs[1]["passages"][0] == {"passage": 1, "text": QUOTE}
    assert result["citations"] == [
        {"source": SOURCE, "line_start": 13, "line_end": 13, "quote": QUOTE}
    ]
    assert result["usage"]["total_tokens"] == 15
    if trace:
        assert len(metrics.search_ms) == 2
        assert len(metrics.calls) == 3
    engine.dispose.assert_awaited_once()


async def test_hybrid_retry_with_reordered_passages_skips_second_review(resources):
    engine, store, _ = resources
    store.search.return_value = store.search.return_value[:3]
    miss = EvidenceReview(sufficient=False, evidence=[], suggested_query="rooms")
    metrics = QAMetrics()
    async with httpx.AsyncClient() as http:
        library = LangChainLibrary(http, Settings(database_url="unused"))
        library._structured = AsyncMock(return_value=(miss, USAGE))
        result = await library.answer(
            "Capacity?", source=SOURCE, retrieval=RetrievalMode.HYBRID, metrics=metrics
        )
    assert not result["answered"]
    assert result["usage"] == USAGE
    assert len(metrics.search_ms) == 2
    library._structured.assert_awaited_once()
    engine.dispose.assert_awaited_once()


@pytest.mark.parametrize("missing", [False, True])
async def test_hybrid_failure_closes_index_and_engine(resources, monkeypatch, missing):
    engine, store, embeddings = resources
    closed = []
    close = BM25Index.__exit__

    def track_close(index, *exc):
        close(index, *exc)
        closed.append(index)

    monkeypatch.setattr(BM25Index, "__exit__", track_close)
    if missing:
        store.source_documents.return_value = []
    async with httpx.AsyncClient() as http:
        library = LangChainLibrary(http, Settings(database_url="unused"))
        library._structured = AsyncMock(side_effect=RetryableTaskError("timeout"))
        with pytest.raises(PermanentTaskError if missing else RetryableTaskError):
            await library.answer(
                "Loan period?", source=SOURCE, retrieval=RetrievalMode.HYBRID
            )
    if missing:
        embeddings.aembed_query.assert_not_awaited()
        library._structured.assert_not_awaited()
    assert len(closed) == 1
    engine.dispose.assert_awaited_once()
