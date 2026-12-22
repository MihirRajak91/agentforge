import json
from pathlib import Path
from unittest.mock import AsyncMock, Mock, call

import pytest
from langchain_core.documents import Document

from app.rag.fusion import FusedHit
from app.rag.multi_query import candidate_pool, search
from scripts.benchmark_multi_query import CASES, METHODS, report


def hit(index):
    doc = Document(
        page_content=str(index), metadata={"source": "test", "chunk_index": index}
    )
    return FusedHit(doc, 0.01)


@pytest.mark.asyncio
async def test_merge_then_rerank_before_cutoff():
    retriever = AsyncMock()
    retriever.search.side_effect = [[hit(1), hit(2)], [hit(3), hit(2)]]
    encoder = Mock()
    encoder.rerank.side_effect = lambda question, hits: hits[::-1]
    result = await search(retriever, encoder, "original", "focused", depth=2, limit=1)
    assert retriever.search.await_args_list == [
        call(q, candidates=2, limit=2) for q in ("original", "focused")
    ]
    question, pool = encoder.rerank.call_args.args
    assert question == "original"
    assert [h.document.page_content for h in pool] == ["2", "1", "3"]
    assert pool[0].score == pytest.approx(2 / 62)
    assert result == [pool[2]]


@pytest.mark.asyncio
@pytest.mark.parametrize("rewrite", ["", " original "])
async def test_redundant_rewrite_uses_one_search(rewrite):
    retriever = AsyncMock()
    retriever.search.return_value = [hit(1)]
    assert await candidate_pool(retriever, "original", rewrite) == [hit(1)]
    retriever.search.assert_awaited_once_with("original", candidates=10, limit=10)


def test_saved_benchmark_preserves_candidate_membership(capsys):
    data = json.loads(Path("docs/examples/multi-query.json").read_text())
    for row, (target, question) in zip(data["rows"], CASES, strict=True):
        assert (row["target"], row["question"]) == (target, question)
        for method in METHODS:
            result = row[method]
            assert (result["before"] is None) == (result["after"] is None)
        assert bool(row["multi10"]["before"]) == any(
            row[m]["before"] for m in ("original10", "rewrite10")
        )
    report(data)
    assert "multi10" in capsys.readouterr().out
