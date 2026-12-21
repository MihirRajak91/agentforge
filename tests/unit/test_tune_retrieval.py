import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from app.rag.fusion import DEFAULT_RRF_K, FusedHit, chunk_key
from app.rag.hybrid import DEFAULT_CANDIDATES, HybridRetriever
from app.rag.ingestion import LocalTextLoader, split_document
from app.rag.qa import LIBRARY_SOURCE
from scripts.benchmark_retrieval import CASES, summarize_ranks
from scripts.tune_retrieval import GRID, REPEATS, measure, report, target_ranks


@pytest.fixture
def chunks():
    [doc] = LocalTextLoader(Path(LIBRARY_SOURCE)).load()
    return split_document(doc)


def test_only_ties_crossing_the_cutoff_can_cost_a_hit(chunks):
    hits = [
        FusedHit(doc, score)
        for doc, score in zip(chunks, [0.2, 0.2, 0.1, 0.1], strict=True)
    ]
    assert target_ranks(hits, chunk_key(chunks[0])) == (1, 2)
    assert target_ranks(hits, chunk_key(chunks[2])) == (3, 4)
    assert target_ranks(hits, chunk_key(chunks[3])) == (4, 4)
    assert target_ranks(hits[:2], chunk_key(chunks[2])) == (None, None)
    hits[-1] = FusedHit(chunks[3], 0.099999999)
    assert target_ranks(hits, chunk_key(chunks[2])) == (3, 3)


@pytest.mark.asyncio
async def test_each_setting_runs_full_search_after_warmup(chunks):
    retriever = AsyncMock(spec=HybridRetriever)
    retriever.index = AsyncMock()
    retriever.index.documents = chunks
    retriever.search.return_value = []
    data = await measure(retriever, CASES[:1])
    warmup, *runs = retriever.search.await_args_list
    assert warmup.args == ("library hours",)
    assert all(call.args == (CASES[0].query,) for call in runs)
    assert all(call.kwargs["limit"] == len(chunks) for call in runs)
    settings = [(call.kwargs["candidates"], call.kwargs["k"]) for call in runs]
    assert sorted(settings) == sorted(GRID * REPEATS)
    assert all(row["ranks"] == row["worst_ranks"] == [None] for row in data["rows"])


@pytest.mark.asyncio
async def test_changed_tie_with_same_rank_stops_the_sweep(chunks):
    retriever = AsyncMock(spec=HybridRetriever)
    retriever.index = AsyncMock()
    retriever.index.documents = chunks
    first = FusedHit(chunks[0], 1)
    retriever.search.side_effect = [
        [],
        *([[first]] * len(GRID)),
        [first, FusedHit(chunks[1], 1)],
    ]
    with pytest.raises(ValueError, match="Unstable rank or tie"):
        await measure(retriever, CASES[:1])


def test_saved_default_matches_step_six_and_exposes_cutoff_tie(capsys):
    examples = Path("docs/examples")
    data = json.loads((examples / "retrieval-tuning.json").read_text(encoding="utf-8"))
    baseline = json.loads(
        (examples / "retrieval-benchmark.json").read_text(encoding="utf-8")
    )
    assert data["queries"] == [row["query"] for row in baseline["rows"]]
    rows = {(row["candidates"], row["rrf_k"]): row for row in data["rows"]}
    assert set(rows) == set(GRID)
    default = rows[DEFAULT_CANDIDATES, DEFAULT_RRF_K]
    assert default["ranks"] == [row["hybrid"]["rank"] for row in baseline["rows"]]
    assert summarize_ranks(default["ranks"])["hit3"] == 15
    assert summarize_ranks(default["worst_ranks"])["hit3"] == 14
    report(data)
    output = capsys.readouterr().out
    assert "Safe@3" in output and "15/16" in output and "14/16" in output
