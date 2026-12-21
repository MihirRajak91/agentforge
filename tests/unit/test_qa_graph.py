import asyncio
from unittest.mock import AsyncMock

import pytest
from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from app.core.exceptions import PermanentTaskError, RetryableTaskError
from app.rag.graph import (
    QAContext,
    QAState,
    combined_usage,
    draft_answer,
    evaluate_evidence,
    qa_graph,
    retrieve,
)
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


async def test_alternate_query_changes_search_but_preserves_original_question():
    question = "Can I take a computer home for a week?"
    query = "laptop borrowing duration"
    state = QAState(
        question=question,
        source="loans.md",
        search_query=query,
        query_history=[question],
    )
    search = AsyncMock(return_value=[hit("loans.md", "Seven days.")])
    evaluate = reviewer()
    generate = AsyncMock(return_value=(AnswerDraft(answer="", evidence=[]), USAGE))
    # Seed a previous search in a test graph without exposing internal state
    # through the production graph's question-only input.
    graph = StateGraph(QAState, context_schema=QAContext)
    graph.add_node(retrieve)
    graph.add_node(evaluate_evidence)
    graph.add_node(draft_answer)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "evaluate_evidence")
    graph.add_edge("evaluate_evidence", "draft_answer")
    graph.add_edge("draft_answer", END)
    output = await graph.compile().ainvoke(
        state, context=QAContext(search, evaluate, generate)
    )
    search.assert_awaited_once_with(query, "loans.md")
    assert output["query_history"] == [question, query]
    assert state["query_history"] == [question]
    evaluate.assert_awaited_once_with(question, search.return_value, [question, query])
    generate.assert_awaited_once_with(question, search.return_value)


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


@pytest.mark.parametrize("sufficient", [False, True])
async def test_suggestion_is_separate_from_completed_searches(sufficient):
    question = "How long can I borrow a laptop?"
    suggestion = "laptop loan period"
    search = AsyncMock(return_value=[hit("loans.md", "Seven days.")])
    evidence = [{"passage": 1, "quote": "Seven days."}] if sufficient else []
    review = EvidenceReview(
        sufficient=sufficient, evidence=evidence, suggested_query=suggestion
    )
    evaluate = AsyncMock(return_value=(review, USAGE))
    generate = AsyncMock(return_value=(AnswerDraft(answer="", evidence=[]), USAGE))
    states = [
        state
        async for state in qa_graph.astream(
            {"question": question, "source": "loans.md"},
            context=QAContext(search, evaluate, generate),
            stream_mode="values",
        )
    ]
    final = states[-1]
    search.assert_awaited_once_with(question, "loans.md")
    assert final["question"] == final["search_query"] == question
    assert final["query_history"] == [question]
    assert final["suggested_query"] == (None if sufficient else suggestion)
    assert "suggested_query" not in final["result"]
    if sufficient:
        generate.assert_awaited_once_with(question, search.return_value)
    else:
        generate.assert_not_awaited()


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
