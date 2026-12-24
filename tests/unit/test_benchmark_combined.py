import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.exceptions import RetryableTaskError
from app.rag.qa import AnswerDraft, EvidenceReview
from app.rag.store import SearchHit
from scripts import benchmark_combined as demo
from scripts.combined_graph import GroundedAnswer

LOAN = demo.CASES[2]
QUOTE = "Laptop loans last seven days."
USAGE = {
    "model": "test",
    "prompt_tokens": 10,
    "completion_tokens": 2,
    "total_tokens": 12,
    "latency_ms": 5,
    "cost": 0,
    "finish_reason": "stop",
}
REFUSAL = {
    "sufficient": False,
    "suggested_query": "laptop loan duration",
    "answer": "",
    "evidence": [],
}
SUPPORTED = {
    "sufficient": True,
    "suggested_query": None,
    "answer": "Seven days.",
    "evidence": [{"passage": 2, "quote": QUOTE}],
}


def hits(*indices):
    docs = demo.documents()
    return [SearchHit(docs[i], 1.0) for i in indices]


@pytest.mark.parametrize(
    "invalid",
    [
        {**REFUSAL, "answer": "A guess"},
        {**REFUSAL, "evidence": SUPPORTED["evidence"]},
        {**SUPPORTED, "suggested_query": "another search"},
        {**SUPPORTED, "answer": " "},
        {**SUPPORTED, "evidence": []},
    ],
)
def test_reject_conflicting_generation_fields(invalid):
    with pytest.raises(ValidationError):
        GroundedAnswer.model_validate(invalid)


@pytest.mark.asyncio
async def test_combined_retry_uses_original_question_and_new_numbering():
    library = AsyncMock()
    library._structured.side_effect = [
        (GroundedAnswer(**REFUSAL), USAGE),
        (GroundedAnswer(**SUPPORTED), USAGE),
    ]
    search = AsyncMock(side_effect=[hits(0, 1, 3), hits(1, 2, 0)])
    result = await demo.run_arm(library, LOAN, "combined", search)
    assert result["correct"] and result["citations"][0]["line_start"] == 13
    assert result["context"] == [1, 2, 0]
    assert len(result["calls"]) == len(result["searches"]) == 2
    payload = json.loads(library._structured.await_args.args[1]["request"])
    assert payload["question"] == LOAN.question
    assert payload["previous_searches"] == [LOAN.question, REFUSAL["suggested_query"]]
    assert set(payload) == {"question", "previous_searches", "passages"}
    library._draft_answer.assert_not_called()
    library._evaluate_evidence.assert_not_called()


@pytest.mark.asyncio
async def test_separate_records_only_drafting_context():
    library = AsyncMock()
    library._evaluate_evidence.return_value = (
        EvidenceReview(
            sufficient=True, evidence=SUPPORTED["evidence"], suggested_query=None
        ),
        USAGE,
    )
    library._draft_answer.return_value = (
        AnswerDraft(answer="Seven days.", evidence=[{"passage": 1, "quote": QUOTE}]),
        USAGE,
    )
    result = await demo.run_arm(
        library, LOAN, "separate", AsyncMock(return_value=hits(1, 2, 0))
    )
    assert result["correct"] and result["context"] == [2]
    assert len(result["calls"]) == 2


@pytest.mark.asyncio
async def test_bad_quote_is_an_error_not_a_refusal():
    library = AsyncMock()
    invalid = GroundedAnswer(
        **{**SUPPORTED, "evidence": [{"passage": 1, "quote": QUOTE}]}
    )
    library._structured.return_value = invalid, USAGE
    result = await demo.run_arm(
        library, LOAN, "combined", AsyncMock(return_value=hits(0, 2, 1))
    )
    assert "does not match" in result["error"]
    assert "correct" not in result and "answer" not in result
    assert len(result["calls"]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("second", "calls"), [((1, 0, 3), 1), ((1, 2, 3), 2)])
async def test_duplicate_evidence_and_two_search_cap(second, calls):
    library = AsyncMock()
    library._structured.side_effect = [
        (GroundedAnswer(**REFUSAL), USAGE),
        (GroundedAnswer(**{**REFUSAL, "suggested_query": "different query"}), USAGE),
    ]
    search = AsyncMock(side_effect=[hits(0, 1, 3), hits(*second)])
    result = await demo.run_arm(library, demo.CASES[-1], "combined", search)
    assert result["correct"] and not result["answered"]
    assert result["citations"] == [] and result["context"] == []
    assert search.await_count == 2 and library._structured.await_count == calls


@pytest.mark.asyncio
async def test_pair_only_equal_first_search_and_keep_prior_failures(monkeypatch):
    monkeypatch.setattr(demo, "CASES", [demo.CASES[-1]])
    library = AsyncMock()
    library._structured.side_effect = [
        RetryableTaskError("timeout"),
        (GroundedAnswer(**REFUSAL), USAGE),
    ]
    library._evaluate_evidence.return_value = (
        EvidenceReview(sufficient=False, evidence=[], suggested_query=None),
        USAGE,
    )
    search = AsyncMock(return_value=hits(0, 1, 3))
    first = await demo.benchmark(library, search, demo.documents())
    assert demo.paired(first["rows"]) == []
    data = await demo.benchmark(library, search, demo.documents(), first)
    [row] = demo.paired(data["rows"])
    library._evaluate_evidence.assert_awaited_once()
    assert row["combined"]["prior_errors"][0]["error"] == "timeout"
    row["combined"]["searches"][0]["chunks"].reverse()
    with pytest.raises(ValueError, match="Different first retrieval"):
        demo.paired(data["rows"])


def saved_run(filename="combined-generation.json"):
    return json.loads((Path("docs/examples") / filename).read_text(encoding="utf-8"))


def test_resumed_comparison_preserves_runs_and_surfaces_judge_disagreement(capsys):
    original = saved_run()
    data = saved_run("combined-generation-judged.json")
    rows = demo.paired(data["rows"])
    assert len(rows) == 6
    for arm, calls, tokens, score in [
        ("separate", 13, 11909, 2 / 3),
        ("combined", 10, 7804, 1.0),
    ]:
        for old, row in zip(original["rows"], rows, strict=True):
            run = row[arm]
            if "error" in old[arm]:
                assert run["prior_errors"][-1]["error"] == old[arm]["error"]
            else:
                assert {k: v for k, v in run.items() if k != "faithfulness"} == old[arm]
            assert ("faithfulness" in run) == run["answered"]
        stats = demo.summarize(rows, arm)
        assert (stats["calls"], stats["tokens"]) == (calls, tokens)
        assert stats["cited"] == (3, 4) and stats["abstained"] == (2, 2)
        assert (stats["judged"], stats["faithfulness"]) == (3, score)
    assert (
        rows[0]["separate"]["answer"] == rows[0]["combined"]["answer"] == "15 minutes"
    )
    assert demo.report(data) == 0
    output = capsys.readouterr().out
    assert "contradicted extracted claim" in output
    assert "before the relevant deadline" in output
    assert "within 5s 2/6" in output


def test_pair_summary_excludes_incomplete_results_and_checks_inspected_quotes():
    data = saved_run()
    rows = demo.paired(data["rows"])
    assert len(rows) == 5
    cases = {c.name: c for c in demo.CASES}
    for arm, calls, tokens in [("separate", 11, 10197), ("combined", 8, 5888)]:
        stats = demo.summarize(rows, arm)
        assert (stats["calls"], stats["tokens"]) == (calls, tokens)
        assert stats["cited"] == (3, 4) and stats["abstained"] == (1, 1)
        assert stats["judged"] == 0 and stats["faithfulness"] is None
        for row in rows:
            run = row[arm]
            assert run["correct"] == cases[row["case"]].correct(run)
            for citation in run["citations"]:
                assert any(
                    citation["quote"] in data["chunks"][i] for i in run["context"]
                )


def test_latency_target_counts_graph_time_and_groups_by_searches():
    rows = demo.paired(saved_run()["rows"])
    first, second = rows[0]["combined"], rows[2]["combined"]
    first["elapsed_ms"] = 5000
    second["elapsed_ms"] = 5001
    second["prior_errors"] = [{"elapsed_ms": 9000}]
    second["faithfulness"] = {"status": "scored", "score": 1, "usage": USAGE}
    stats = demo.summarize([rows[0], rows[2]], "combined")
    assert stats["within_target"] == 1
    assert stats["by_searches"] == {1: (1, 5), 2: (1, 5.001)}
    assert stats["elapsed_ms"] == 10001
    assert stats["search_ms"] == sum(
        s["ms"] for run in [first, second] for s in run["searches"]
    )
    assert stats["calls"] == 3


@pytest.mark.asyncio
async def test_offline_judge_uses_writer_passages_and_skips_abstentions(monkeypatch):
    data = saved_run()
    judge = AsyncMock(return_value={"status": "scored", "score": 1.0})
    monkeypatch.setattr(demo, "evaluate", judge)
    monkeypatch.setattr(demo, "get_settings", lambda: Settings(database_url="unused"))
    await demo.judge_answers(data, None)
    assert judge.await_count == 6
    assert [demo.indices(call.args[-1]) for call in judge.await_args_list[:2]] == [
        [0],
        [0, 1, 2],
    ]
    await demo.judge_answers(data, None)
    assert judge.await_count == 6
    stats = demo.summarize(demo.paired(data["rows"]), "combined")
    assert (stats["judged"], stats["faithfulness"], stats["calls"]) == (3, 1.0, 8)
