import json
from pathlib import Path
from unittest.mock import Mock, call

import pytest
from langchain_core.documents import Document

from app.rag.fusion import FusedHit
from scripts.debug_reranker import SLEEP, diagnose, report


def test_same_candidates_and_stable_tie_on_mean():
    hits = [
        FusedHit(
            Document(page_content=name, metadata={"symbol": name, "chunk_index": i}), 1
        )
        for i, name in enumerate(["first", "second"])
    ]
    encoder = Mock()
    encoder.score.side_effect = [[-1, 3], [4, 0]]
    question = "I use gzip. How do I wait?"
    row = diagnose(encoder, hits, "first", question)
    assert encoder.score.call_args_list == [
        call(q, ["first", "second"]) for q in (question, "How do I wait?")
    ]
    assert row["ranks"] == {"original": 2, "focused": 1, "mean": 1}
    assert [p["mean"] for p in row["passages"]] == [1.5, 1.5]


@pytest.mark.parametrize("scores", [[], [float("nan")]])
def test_rejects_missing_or_invalid_logits(scores):
    encoder = Mock()
    encoder.score.return_value = scores
    with pytest.raises(ValueError, match="finite"):
        diagnose(encoder, [FusedHit(Document(page_content="text"), 1)], "x", "q")


def test_replay_matches_step_six_and_control_pool(capsys):
    root = Path("docs/examples")
    data = json.loads((root / "reranker-debug.json").read_text())
    previous = json.loads((root / "multi-query.json").read_text())
    for row, old in zip(data["rows"], previous["rows"], strict=True):
        assert row["target"] == old["target"]
        assert row["ranks"]["original"] == old["original10"]["after"]
        assert len(row["passages"]) == old["original10"]["pool"]
    sleep = next(r for r in data["rows"] if r["target"] == SLEEP)
    control = data["sleep_controls"]["without_gzip"]
    assert control["question"] == sleep["question"].replace(" gzip ", " ")
    assert [p["chunk"] for p in control["passages"]] == [
        p["chunk"] for p in sleep["passages"]
    ]
    report(data)
    assert "mean Hit@1 11 Hit@3 12" in capsys.readouterr().out
