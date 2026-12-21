import asyncio
from unittest.mock import AsyncMock, call

import pytest
from langchain_core.documents import Document

from app.core.exceptions import PermanentTaskError, RetryableTaskError
from app.rag.graph import QAContext, combined_usage, qa_graph
from app.rag.qa import NO_ANSWER, AnswerDraft, EvidenceReview
from app.rag.store import SearchHit

pytestmark = pytest.mark.asyncio

USAGE = {
    "model": "fake",
    "prompt_tokens": 3,
    "completion_tokens": 1,
    "total_tokens": 4,
    "latency_ms": 10,
    "cost": 0.0,
    "finish_reason": "stop",
}


def reviewer(quote="Seven days.", passage=1):
    review = EvidenceReview(
        sufficient=True,
        evidence=[{"passage": passage, "quote": quote}],
        suggested_query=None,
    )
    return AsyncMock(return_value=(review, USAGE))


def insufficient(suggestion):
    return EvidenceReview(sufficient=False, evidence=[], suggested_query=suggestion)


def hit(source, text):
    return SearchHit(
        Document(page_content=text, metadata={"source": source, "line_start": 3}),
        similarity=0.98,
    )


async def test_first_search_uses_question_and_records_one_attempt():
    question = "Can I take a computer home for a week?"
    search = AsyncMock(return_value=[hit("loans.md", "Seven days.")])
    generate = AsyncMock(return_value=(AnswerDraft(answer="", evidence=[]), USAGE))
    states = [
        state
        async for state in qa_graph.astream(
            {"question": question, "source": "loans.md"},
            context=QAContext(search, reviewer(), generate),
            stream_mode="values",
        )
    ]
    search.assert_awaited_once_with(question, "loans.md")
    assert states[-1]["search_query"] == question
    assert states[-1]["query_history"] == [question]
    assert "query_history" not in states[-1]["result"]


async def test_second_search_recovers_answer_to_original_question():
    question = "Can I take a computer home for a week?"
    query = "laptop borrowing duration"
    first = [hit("loans.md", "Bring a library card.")]
    second = [first[0], hit("loans.md", "Seven days.")]
    search = AsyncMock(side_effect=[first, second])
    review = EvidenceReview(
        sufficient=True,
        evidence=[{"passage": 2, "quote": "Seven days."}],
        suggested_query=None,
    )
    evaluate = AsyncMock(
        side_effect=[
            (insufficient(query), USAGE | {"cost": 0.25}),
            (review, USAGE | {"model": "other", "cost": 0.5}),
        ]
    )
    draft = AnswerDraft(
        answer="Yes.", evidence=[{"passage": 1, "quote": "Seven days."}]
    )
    generate = AsyncMock(return_value=(draft, USAGE))
    output = await qa_graph.ainvoke(
        {"question": question, "source": "loans.md"},
        context=QAContext(search, evaluate, generate),
    )
    assert search.await_args_list == [
        call(question, "loans.md"),
        call(query, "loans.md"),
    ]
    assert evaluate.await_args_list == [
        call(question, first, [question]),
        call(question, second, [question, query]),
    ]
    generate.assert_awaited_once_with(question, [second[1]])
    result = output["result"]
    assert result["answered"]
    assert result["citations"][0]["quote"] == "Seven days."
    assert result["usage"] == {
        "model": "fake + other",
        "prompt_tokens": 9,
        "completion_tokens": 3,
        "total_tokens": 12,
        "latency_ms": 30,
        "cost": 0.75,
        "finish_reason": "stop",
    }


async def test_concurrent_runs_have_independent_context_and_state():
    async def answer(source, text):
        search = AsyncMock(return_value=[hit(source, text)])
        draft = AnswerDraft(answer=text, evidence=[{"passage": 1, "quote": text}])
        generate = AsyncMock(return_value=(draft, USAGE))
        output = await qa_graph.ainvoke(
            {"question": "How long?", "source": source},
            context=QAContext(search, reviewer(text), generate),
        )
        search.assert_awaited_once_with("How long?", source)
        generate.assert_awaited_once_with("How long?", search.return_value)
        assert set(output) == {"result"}
        result = output["result"]
        assert result["answer"] == text
        assert result["usage"]["total_tokens"] == 8
        assert result["citations"][0]["source"] == source

    await asyncio.gather(
        answer("loans.md", "Seven days."), answer("rooms.md", "Two hours.")
    )


@pytest.mark.parametrize("sufficient", [False, True])
async def test_high_similarity_cannot_override_missing_evidence(sufficient):
    search = AsyncMock(return_value=[hit("loans.md", "Seven days.")])
    evaluate = AsyncMock(
        return_value=(
            EvidenceReview(sufficient=sufficient, evidence=[], suggested_query=None),
            USAGE,
        )
    )
    generate = AsyncMock()
    output = await qa_graph.ainvoke(
        {"question": "Late fees?", "source": "loans.md"},
        context=QAContext(search, evaluate, generate),
    )
    generate.assert_not_awaited()
    assert output["result"] == {
        "answered": False,
        "answer": NO_ANSWER,
        "citations": [],
        "usage": USAGE,
    }


async def test_sufficient_review_ignores_suggestion():
    search = AsyncMock(return_value=[hit("loans.md", "Seven days.")])
    review = EvidenceReview(
        sufficient=True,
        evidence=[{"passage": 1, "quote": "Seven days."}],
        suggested_query="loan period",
    )
    evaluate = AsyncMock(return_value=(review, USAGE))
    generate = AsyncMock(return_value=(AnswerDraft(answer="", evidence=[]), USAGE))
    await qa_graph.ainvoke(
        {"question": "How long?", "source": "loans.md"},
        context=QAContext(search, evaluate, generate),
    )
    search.assert_awaited_once()
    generate.assert_awaited_once_with("How long?", search.return_value)


@pytest.mark.parametrize("suggestion", [None, "Late fees?", "  LATE   fees? "])
async def test_missing_or_repeated_suggestion_stops_after_first_review(suggestion):
    search = AsyncMock(return_value=[hit("loans.md", "Seven days.")])
    evaluate = AsyncMock(return_value=(insufficient(suggestion), USAGE))
    generate = AsyncMock()
    output = await qa_graph.ainvoke(
        {"question": "Late fees?", "source": "loans.md"},
        context=QAContext(search, evaluate, generate),
    )
    search.assert_awaited_once()
    evaluate.assert_awaited_once()
    generate.assert_not_awaited()
    assert output["result"]["usage"] == USAGE
    assert not output["result"]["answered"]


@pytest.mark.parametrize(
    "texts",
    [
        ("A", "B", "C"),
        ("B", "C", "A"),
        ("C", "A"),
        ("A", "A", "B"),
    ],
    ids=["same", "reordered", "subset", "duplicates"],
)
async def test_search_without_new_passage_text_skips_second_review(texts):
    question = "Late fees?"
    query = "overdue charges"
    first = [hit("loans.md", text) for text in ("A", "B", "C")]
    second = [
        SearchHit(
            Document(
                page_content=text, metadata={"source": "loans.md", "line_start": i}
            ),
            0.5,
        )
        for i, text in enumerate(texts, 1)
    ]
    search = AsyncMock(side_effect=[first, second])
    evaluate = AsyncMock(return_value=(insufficient(query), USAGE))
    generate = AsyncMock()
    states = [
        state
        async for state in qa_graph.astream(
            {"question": question, "source": "loans.md"},
            context=QAContext(search, evaluate, generate),
            stream_mode="values",
        )
    ]
    final = states[-1]
    assert final["query_history"] == [question, query]
    assert final["hits"] == second
    evaluate.assert_awaited_once_with(question, first, [question])
    generate.assert_not_awaited()
    assert final["result"] == {
        "answered": False,
        "answer": NO_ANSWER,
        "citations": [],
        "usage": USAGE,
    }


async def test_second_miss_stops_even_with_a_fresh_suggestion():
    question = "Late fees?"
    suggestion = "overdue charges"
    search = AsyncMock(
        side_effect=[
            [hit("loans.md", "Seven days.")],
            [hit("loans.md", "Return at the desk.")],
        ]
    )
    evaluate = AsyncMock(
        side_effect=[
            (insufficient(suggestion), USAGE | {"cost": None}),
            (insufficient("penalty amount"), USAGE),
        ]
    )
    generate = AsyncMock()
    states = [
        state
        async for state in qa_graph.astream(
            {"question": question, "source": "loans.md"},
            context=QAContext(search, evaluate, generate),
            stream_mode="values",
        )
    ]
    final = states[-1]
    assert search.await_count == evaluate.await_count == 2
    generate.assert_not_awaited()
    assert final["question"] == question
    assert final["search_query"] == suggestion
    assert final["query_history"] == [question, suggestion]
    assert final["result"]["usage"]["total_tokens"] == 8
    assert final["result"]["usage"]["cost"] is None
    assert not final["result"]["answered"]
    assert "suggested_query" not in final["result"]


async def test_invented_quote_fails_validation():
    search = AsyncMock(return_value=[hit("loans.md", "Seven days.")])
    draft = AnswerDraft(
        answer="Four days.", evidence=[{"passage": 1, "quote": "Four days."}]
    )
    generate = AsyncMock(return_value=(draft, USAGE))
    with pytest.raises(PermanentTaskError, match="Quoted evidence"):
        await qa_graph.ainvoke(
            {"question": "How long?", "source": "loans.md"},
            context=QAContext(search, reviewer(), generate),
        )
    generate.assert_awaited_once()


async def test_transient_failure_left_to_worker_retry_policy():
    search = AsyncMock(return_value=[hit("loans.md", "Seven days.")])
    generate = AsyncMock(side_effect=RetryableTaskError("timeout"))
    with pytest.raises(RetryableTaskError, match="timeout"):
        await qa_graph.ainvoke(
            {"question": "How long?", "source": "loans.md"},
            context=QAContext(search, reviewer(), generate),
        )
    generate.assert_awaited_once()


@pytest.mark.parametrize("quote,passage", [("Five days.", 1), ("Seven days.", 2)])
async def test_invalid_evaluation_cannot_trigger_drafting(quote, passage):
    search = AsyncMock(return_value=[hit("loans.md", "Seven days.")])
    generate = AsyncMock()
    with pytest.raises(PermanentTaskError):
        await qa_graph.ainvoke(
            {"question": "How long?", "source": "loans.md"},
            context=QAContext(search, reviewer(quote, passage), generate),
        )
    generate.assert_not_awaited()


async def test_only_approved_passages_reach_drafting_and_citation_validation():
    selected = hit("loans.md", "Seven days.")
    search = AsyncMock(return_value=[hit("loans.md", "Unrelated."), selected])
    draft = AnswerDraft(
        answer="One week.", evidence=[{"passage": 1, "quote": "Seven days."}]
    )
    generate = AsyncMock(return_value=(draft, USAGE))
    output = await qa_graph.ainvoke(
        {"question": "How long?", "source": "loans.md"},
        context=QAContext(search, reviewer(passage=2), generate),
    )
    generate.assert_awaited_once_with("How long?", [selected])
    assert output["result"]["citations"][0]["quote"] == "Seven days."


async def test_review_failure_propagates_without_drafting_or_retrying():
    search = AsyncMock(return_value=[hit("loans.md", "Seven days.")])
    evaluate = AsyncMock(side_effect=RetryableTaskError("timeout"))
    generate = AsyncMock()
    with pytest.raises(RetryableTaskError):
        await qa_graph.ainvoke(
            {"question": "How long?", "source": "loans.md"},
            context=QAContext(search, evaluate, generate),
        )
    evaluate.assert_awaited_once()
    generate.assert_not_awaited()


async def test_combined_usage_preserves_unknown_cost_and_model_switch():
    total = combined_usage(USAGE, USAGE | {"cost": None, "model": "second"})
    assert total["cost"] is None
    assert total["model"] == "fake + second"
    assert total["latency_ms"] == 20
    assert (
        total["prompt_tokens"] + total["completion_tokens"]
        == total["total_tokens"]
        == 8
    )
