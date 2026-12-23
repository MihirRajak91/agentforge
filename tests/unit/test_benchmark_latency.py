import json

import pytest

from scripts.benchmark_correctness import examples, library_references
from scripts.benchmark_latency import EXAMPLES, load_report, summarize, usage_totals


def test_reference_check_detects_changed_source_and_requires_abstention_reason():
    label = {
        "case": "loan",
        "question": "How long?",
        "answer": "One week.",
        "evidence": "seven days",
        "line": 1,
    }
    assert library_references([label], ["Loans last seven days."]) == {
        ("loan", "How long?"): "One week."
    }
    with pytest.raises(ValueError, match="Review the reference"):
        library_references([label], ["Loans last fourteen days."])
    with pytest.raises(ValueError, match="abstention"):
        library_references(
            [{"case": "fee", "question": "How much?", "answer": None}], []
        )


def test_answer_key_preserves_all_saved_correctness_inputs():
    saved = json.loads(
        (EXAMPLES / "answer-correctness.json").read_text(encoding="utf-8")
    )
    for case, row in zip(examples(), saved["rows"], strict=True):
        assert case.items() <= row.items()


def test_graph_elapsed_includes_overhead_and_excludes_offline_calls():
    usage = {"latency_ms": 100, "total_tokens": 40, "cost": 0.005}
    pair = {"case": "loan", "question": "How long?", "answer": "A week"}
    graph = [
        {
            **pair,
            "elapsed_ms": 240,
            "search_ms": [10, 15],
            "calls": [["evaluate_evidence", usage], ["evaluate_evidence", usage]],
        }
    ]
    judge = {
        **pair,
        "group": "library",
        "status": "scored",
        "usage": {**usage, "latency_ms": 800, "cost": None},
    }
    result = summarize(graph, {"relevance": {"rows": [judge, {"group": "controlled"}]}})
    online = result["graph"]
    assert online["elapsed_ms"] == 240
    assert online["search_ms"] == 25
    assert online["model_ms"] == 200
    assert online["cost"] == 0.01
    assert online["stages"]["evaluate_evidence"]["tokens"] == 80
    assert result["offline"]["relevance"]["model_ms"] == 800
    assert result["offline"]["relevance"]["cost"] is None
    assert usage_totals([usage, judge["usage"]])["cost"] is None


def test_refuse_comparisons_with_different_answers_or_missing_metrics():
    graph = json.loads((EXAMPLES / "rag-benchmark.json").read_text(encoding="utf-8"))
    judge = json.loads((EXAMPLES / "answer-relevance.json").read_text(encoding="utf-8"))
    row = next(r for r in judge["rows"] if r["group"] == "library" and r["usage"])
    row["usage"] = None
    with pytest.raises(ValueError, match="Missing"):
        summarize(graph, {"relevance": judge})
    row["answer"] = "other answer"
    with pytest.raises(ValueError, match="same questions and answers"):
        summarize(graph, {"relevance": judge})


def test_saved_run_separates_retrieval_judges_and_earlier_errors():
    data = load_report()
    graph = data["graph"]
    assert (graph["requests"], graph["searches"], graph["calls"]) == (6, 10, 13)
    assert graph["prior_errors"] == 1
    assert graph["median_ms"] == pytest.approx(12207.82, abs=0.01)
    assert graph["p95_ms"] == pytest.approx(29352.14, abs=0.01)
    assert graph["tokens"] == 13192
    assert sum(item["tokens"] for item in data["offline"].values()) == 6610
