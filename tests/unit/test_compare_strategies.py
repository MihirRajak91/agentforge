import json
from pathlib import Path
from unittest.mock import AsyncMock, Mock, call

import pytest

from app.rag.fusion import FusedHit
from app.rag.ingestion import LocalTextLoader, split_document
from app.rag.qa import LIBRARY_SOURCE
from scripts.benchmark_retrieval import CASES, Case
from scripts.compare_strategies import measure, report


@pytest.mark.asyncio
async def test_original_question_scores_each_full_pool(monkeypatch):
    [doc] = LocalTextLoader(Path(LIBRARY_SOURCE)).load()
    retriever = AsyncMock()
    chunks = retriever.index.documents = split_document(doc)
    hits = [FusedHit(chunk, 1) for chunk in chunks]
    retriever.search.side_effect = [hits[:2], hits, hits, hits]
    encoder = Mock()
    encoder.rerank.side_effect = lambda question, pool: pool[::-1]
    monkeypatch.setattr("scripts.compare_strategies.CrossEncoder", lambda: encoder)
    case = Case("I like books. When does the reading club meet?", 17, "first Thursday")
    first, second = (await measure(retriever, [case]))["rows"]
    assert retriever.search.await_args_list == [
        call(query, candidates=depth, k=60, limit=4)
        for depth in (2, 10)
        for query in (case.query, "When does the reading club meet?")
    ]
    assert encoder.rerank.call_args_list == [
        call(case.query, pool) for pool in (hits[:2], hits, hits, hits)
    ]
    assert first["hybrid"] is first["rerank"] is None
    assert first["rewrite"] == second["hybrid"] == 4
    assert first["both"] == second["rerank"] == 1


def test_saved_controls_match_previous_experiments(capsys):
    def load(name):
        return json.loads(Path(f"docs/examples/{name}-comparison.json").read_text())

    data = load("strategy")
    previous = load("query")["rows"]
    reranked = load("reranking")["rows"]
    assert len(data["rows"]) == 2 * len(CASES)
    for row, old in zip(data["rows"], previous, strict=True):
        for key in ("depth", "question", "focused"):
            assert row[key] == old[key]
        assert row["hybrid"] == old["original"]["rank"]
        assert row["rewrite"] == old["rewrite"]["rank"]
        assert (row["rewrite"] is None) == (row["both"] is None)
        assert (row["hybrid"] is None) == (row["rerank"] is None)
    deep = [r for r in data["rows"] if r["depth"] == 10]
    for row, control in zip(deep, reranked, strict=True):
        assert row["question"] == control["query"]
        assert row["rerank"] == control["reranked"]
    report(data)
    assert "Depth 10 per method" in capsys.readouterr().out
