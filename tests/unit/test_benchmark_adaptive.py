import json
from pathlib import Path
from unittest.mock import Mock, call

import pytest
from langchain_core.documents import Document

from app.rag.fusion import FusedHit
from scripts.benchmark_adaptive import MODES, THRESHOLD, report, rerank

QUESTION = "I use gzip. How do I wait?"
HITS = [FusedHit(Document(page_content=str(i)), 1) for i in range(4)]


@pytest.mark.parametrize("gap", [0, 0.99, 1, 2])
def test_boundary_and_actual_calls(gap):
    encoder = Mock()
    encoder.score.side_effect = [[-gap, 4, 0, 3], [10, 0, 0, 0]]
    ordered, measured, second = rerank(encoder, QUESTION, HITS, "adaptive")
    assert measured == gap
    assert second == (gap < 1)
    queries = [QUESTION, "How do I wait?"] if second else [QUESTION]
    assert encoder.score.call_args_list == [
        call(q, ["0", "1", "2", "3"]) for q in queries
    ]
    assert ordered[0] == HITS[0 if second else 1]


@pytest.mark.parametrize(
    "question,size", [(QUESTION, 0), (QUESTION, 3), ("How do I wait?", 4)]
)
def test_skip_when_no_cutoff_or_no_new_wording(question, size):
    encoder = Mock()
    encoder.score.return_value = [0] * size
    ordered, _, second = rerank(encoder, question, HITS[:size], "adaptive")
    assert ordered == HITS[:size]
    assert not second
    assert encoder.score.call_count == int(size > 0)


@pytest.mark.parametrize("values", [[], [0, 1, 2, float("nan")]])
def test_invalid_second_pass(values):
    encoder = Mock()
    encoder.score.side_effect = [[1] * 4, values]
    with pytest.raises(ValueError, match="finite"):
        rerank(encoder, QUESTION, HITS, "adaptive")


def test_replay_matches_fixed_pool_scores(capsys):
    examples = Path("docs/examples")
    data = json.loads((examples / "adaptive-reranking.json").read_text())
    previous = json.loads((examples / "reranker-debug.json").read_text())
    assert data["threshold"] == THRESHOLD
    for row, old in zip(data["rows"], previous["rows"], strict=True):
        assert row["question"] == old["question"]
        assert row["chunks"] == [p["chunk"] for p in old["passages"]]
        scores = sorted((p["original"] for p in old["passages"]), reverse=True)
        assert row["gap"] == pytest.approx(scores[2] - scores[3], abs=1e-5)
        assert row["once"]["rank"] == old["ranks"]["original"]
        assert row["twice"]["rank"] == old["ranks"]["mean"]
        expected = "twice" if row["gap"] < THRESHOLD else "once"
        for field in ("second", "rank"):
            assert row["adaptive"][field] == row[expected][field]
        assert all(len(row[m]["ms"]) == 3 for m in MODES)
    report(data)
    assert "Mean rerank ms" in capsys.readouterr().out
