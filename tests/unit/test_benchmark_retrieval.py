import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from app.rag.bm25 import BM25Index
from app.rag.hybrid import HybridRetriever
from app.rag.ingestion import LocalTextLoader, split_document
from app.rag.qa import LIBRARY_SOURCE
from app.rag.store import SearchHit, VectorStore
from scripts.benchmark_retrieval import (
    CASES,
    METHODS,
    Case,
    measure,
    rank_of,
    report,
    summarize,
    target_chunk,
)


@pytest.fixture
def chunks():
    [doc] = LocalTextLoader(Path(LIBRARY_SOURCE)).load()
    return split_document(doc)


def test_ranks_include_fourth_place_and_count_absent_as_zero():
    rows = [
        {"bm25": {"rank": rank, "ms": i}}
        for i, rank in enumerate([1, 2, 3, 4, None], 1)
    ]
    result = summarize(rows, "bm25")
    assert result["hit1"] == 1
    assert result["hit3"] == 3
    assert result["mrr"] == pytest.approx((1 + 1 / 2 + 1 / 3 + 1 / 4) / 5)
    assert result["ms"] == 3


def test_target_requires_one_matching_source_line(chunks):
    case = Case("loan", 13, "seven days")
    target = target_chunk(case, chunks)
    assert target == (LIBRARY_SOURCE, 2)
    assert rank_of([], target) is None
    other = chunks[2].model_copy(deep=True)
    other.metadata["source"] = "other.md"
    assert rank_of([SearchHit(other, 1), SearchHit(chunks[2], 0.9)], target) == 2
    with pytest.raises(ValueError, match="one reference"):
        target_chunk(Case("loan", 11, "seven days"), chunks)
    with pytest.raises(ValueError, match="one reference"):
        target_chunk(case, [*chunks, chunks[2]])


@pytest.mark.asyncio
async def test_all_methods_use_same_queries_and_independent_timing_runs(chunks):
    model = AsyncMock()
    model.aembed_query.return_value = [1]
    store = AsyncMock(spec=VectorStore)
    store.source_documents.return_value = chunks
    store.search.return_value = [
        SearchHit(chunks[i], 1 - rank / 10) for rank, i in enumerate([3, 2, 0, 1])
    ]
    case = Case("book drop", 13, "book drop")
    async with HybridRetriever.open(store, model, LIBRARY_SOURCE) as retriever:
        data = await measure(retriever, [case])
    [row] = data["rows"]
    assert [row[m]["rank"] for m in METHODS] == [1, 2, 1]
    assert all(row[m]["ms"] >= 0 for m in METHODS)
    # Both dense and hybrid embed their own queries after a separate warm-up.
    assert [c.args[0] for c in model.aembed_query.await_args_list] == (
        ["library hours"] * 2 + ["book drop"] * (2 * data["repeats"])
    )
    assert store.search.await_count == model.aembed_query.await_count
    store.source_documents.assert_awaited_once_with(LIBRARY_SOURCE)


@pytest.mark.asyncio
async def test_stale_source_stops_before_timing(chunks):
    store = AsyncMock(spec=VectorStore)
    store.source_documents.return_value = chunks[:-1]
    async with HybridRetriever.open(store, AsyncMock(), LIBRARY_SOURCE) as retriever:
        with pytest.raises(ValueError, match="Re-index"):
            await measure(retriever)
    store.search.assert_not_awaited()


def test_saved_run_replays_and_matches_local_keyword_ranks(chunks, capsys):
    data = json.loads(
        Path("docs/examples/retrieval-benchmark.json").read_text(encoding="utf-8")
    )
    assert len({case.query for case in CASES}) == 16
    with BM25Index(chunks) as index:
        for case, row in zip(CASES, data["rows"], strict=True):
            assert (row["query"], row["line"]) == (case.query, case.line)
            hits = index.search(case.query, limit=len(chunks))
            assert rank_of(hits, target_chunk(case, chunks)) == row["bm25"]["rank"]
    report(data)
    output = capsys.readouterr().out
    assert "16 queries" in output
    assert "14/16" in output and "0.9115" in output
