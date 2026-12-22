import json
from pathlib import Path
from unittest.mock import AsyncMock, call

import pytest

from app.rag.ingestion import LocalTextLoader, split_document
from app.rag.qa import LIBRARY_SOURCE
from scripts.benchmark_retrieval import CASES, Case
from scripts.compare_queries import focus_query, measure, report


@pytest.mark.parametrize(
    "query",
    [
        "book drop",
        "How long may I borrow a laptop?",
        "I borrowed a laptop. When should I return it?",
        "I borrowed two books. Where can I return them?",
        "I need a room. When can I book one?",
        "Where is the library? When does it close?",
    ],
)
def test_preserve_queries_without_a_clear_standalone_question(query):
    assert focus_query(query) == query


@pytest.mark.asyncio
async def test_paired_search_only_changes_query_text():
    [doc] = LocalTextLoader(Path(LIBRARY_SOURCE)).load()
    retriever = AsyncMock()
    retriever.index.documents = split_document(doc)
    retriever.search.return_value = []
    case = Case(
        "I like reading. Where should I return a laptop?", 13, "technology desk"
    )
    data = await measure(retriever, [case])
    assert retriever.search.await_args_list == [
        call(query, candidates=depth, k=60, limit=4)
        for depth in (2, 10)
        for query in (case.query, "Where should I return a laptop?")
    ]
    assert all(r["question"] == case.query for r in data["rows"])


def test_replay_matches_baseline_and_shows_both_kinds_of_recovery(capsys):
    examples = Path("docs/examples")
    data = json.loads((examples / "query-comparison.json").read_text(encoding="utf-8"))
    baseline = json.loads(
        (examples / "retrieval-tuning.json").read_text(encoding="utf-8")
    )
    for depth in (2, 10):
        rows = [r for r in data["rows"] if r["depth"] == depth]
        [control] = [
            r
            for r in baseline["rows"]
            if r["candidates"] == depth and r["rrf_k"] == data["rrf_k"]
        ]
        assert [r["question"] for r in rows] == [c.query for c in CASES]
        assert [r["focused"] for r in rows] == [focus_query(c.query) for c in CASES]
        assert [r["original"]["rank"] for r in rows] == control["ranks"]
        assert [r["original"]["worst"] for r in rows] == control["worst_ranks"]
    report(data)
    output = capsys.readouterr().out
    assert "- -> 1 | How long may I borrow a laptop?" in output
    assert "4 -> 1 | How long may I borrow a laptop?" in output
