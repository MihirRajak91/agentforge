import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from langchain_core.documents import Document

from app.core.exceptions import RetryableTaskError
from app.rag.qa import LIBRARY_SOURCE, unanswered
from app.rag.store import SearchHit
from scripts.benchmark_rag import CASES, BenchmarkMetrics, benchmark, report, summarize


def test_reference_facts_still_match_the_library():
    lines = Path(LIBRARY_SOURCE).read_text(encoding="utf-8").splitlines()
    for case in CASES:
        if case.line is not None:
            assert case.matches(lines[case.line - 1]), case.name


def test_saved_comparison_matches_reference_and_discloses_rerun(capsys):
    rows = json.loads(
        Path("docs/examples/rag-benchmark.json").read_text(encoding="utf-8")
    )
    for case, row in zip(CASES, rows, strict=True):
        assert row["question"] == case.question
        assert (
            case.correct({**row, "answered": bool(row["citations"])}) == row["correct"]
        )
    assert report(rows) == 0
    output = capsys.readouterr().out
    assert "Completed pairs 6/6" in output
    assert "Errors excluded 1" in output
    assert "loan rerun" in output


def test_answer_needs_correct_fact_and_supporting_citation():
    case = next(c for c in CASES if c.name == "loan")
    citation = {
        "source": LIBRARY_SOURCE,
        "line_start": 13,
        "line_end": 13,
        "quote": "Laptop loans last seven days.",
    }
    result = {"answered": True, "answer": "One week.", "citations": [citation]}
    assert case.correct(result)
    assert not case.correct(result | {"answer": "17 days."})
    assert not case.correct(unanswered())
    for change in (
        {"source": "other.md"},
        {"line_start": 14},
        {"quote": "Laptop loans"},
    ):
        assert not case.correct(result | {"citations": [citation | change]})
    missing = next(c for c in CASES if c.name == "fee")
    assert missing.correct(unanswered())
    assert not missing.correct(result)


def test_retrieval_requires_the_target_fact():
    case = next(c for c in CASES if c.name == "loan")
    metrics = BenchmarkMetrics(case)
    for text in ["Laptop loans.", "Laptop loans last seven days."]:
        doc = Document(page_content=text, metadata={"line_start": 11, "line_end": 13})
        metrics.record("retrieve", {"hits": [SearchHit(doc, 0.9)], "search_ms": 1})
    assert metrics.found == [False, True]
    metrics.reset()
    assert metrics.found == []


def test_shared_first_pass_counts_drafting_only_when_it_happened():
    review = ["evaluate_evidence", {"total_tokens": 10, "latency_ms": 100}]
    draft = ["draft_answer", {"total_tokens": 5, "latency_ms": 50}]
    direct = {
        "expected_line": 5,
        "found": [True],
        "correct": True,
        "search_ms": [2],
        "calls": [review, draft],
    }
    recovery = {
        "expected_line": 13,
        "found": [False, True],
        "correct": True,
        "search_ms": [2, 4],
        "calls": [review, review, draft],
    }
    duplicate = {
        "expected_line": None,
        "found": [],
        "correct": True,
        "search_ms": [2, 4],
        "calls": [review],
    }
    rows = [direct, recovery, duplicate, {"error": "timeout"}]
    single = summarize(rows, retry=False)
    bounded = summarize(rows, retry=True)
    assert single["Correct outcomes"] == "2/3"
    assert bounded["Correct outcomes"] == "3/3"
    assert single["Correct cited answers"] == "1/2"
    assert bounded["Correct cited answers"] == "2/2"
    assert single["Correct abstentions"] == bounded["Correct abstentions"] == "1/1"
    assert single["Passages recovered"] == "0/1"
    assert bounded["Passages recovered"] == "1/1"
    assert (single["Searches"], bounded["Searches"]) == (3, 5)
    assert (single["Model calls"], bounded["Model calls"]) == (4, 6)
    assert (single["Total tokens"], bounded["Total tokens"]) == (35, 50)
    assert single["Mean search + model ms"] == round((152 + 102 + 102) / 3)
    assert bounded["Mean search + model ms"] == round((152 + 256 + 106) / 3)
    recovery["correct"] = False
    assert summarize(rows, retry=True)["Passages recovered"] == "1/1"
    assert summarize(rows, retry=True)["Correct cited answers"] == "1/2"


@pytest.mark.asyncio
async def test_failed_request_is_excluded_and_reported(capsys):
    library = AsyncMock()
    library.answer.side_effect = RetryableTaskError("timeout")
    rows = await benchmark(library, CASES[:1])
    assert report(rows) == 1
    output = capsys.readouterr().out
    assert "timeout" in output and "Errors excluded 1" in output
    assert "Correct abstentions" not in output
