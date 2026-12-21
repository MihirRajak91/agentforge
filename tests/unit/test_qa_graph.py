import asyncio
from unittest.mock import AsyncMock

import pytest
from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from app.core.exceptions import PermanentTaskError, RetryableTaskError
from app.rag.graph import QAContext, QAState, draft_answer, qa_graph, retrieve
from app.rag.qa import NO_ANSWER, AnswerDraft
from app.rag.store import SearchHit

pytestmark = pytest.mark.asyncio


def hit(source, text):
    return SearchHit(
        Document(page_content=text, metadata={"source": source, "line_start": 3}),
        similarity=0.98,
    )


async def test_first_search_uses_question_and_records_one_attempt():
    question = "Can I take a computer home for a week?"
    search = AsyncMock(return_value=[hit("loans.md", "Seven days.")])
    generate = AsyncMock(return_value=(AnswerDraft(answer="", evidence=[]), {}))
    states = [
        state
        async for state in qa_graph.astream(
            {"question": question, "source": "loans.md"},
            context=QAContext(search, generate),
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
    generate = AsyncMock(return_value=(AnswerDraft(answer="", evidence=[]), {}))
    # Seed a previous search in a test graph without exposing internal state
    # through the production graph's question-only input.
    graph = StateGraph(QAState, context_schema=QAContext)
    graph.add_node(retrieve)
    graph.add_node(draft_answer)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "draft_answer")
    graph.add_edge("draft_answer", END)
    output = await graph.compile().ainvoke(state, context=QAContext(search, generate))
    search.assert_awaited_once_with(query, "loans.md")
    assert output["query_history"] == [question, query]
    assert state["query_history"] == [question]
    generate.assert_awaited_once_with(question, search.return_value)


async def test_concurrent_runs_have_independent_context_and_state():
    async def answer(source, text):
        search = AsyncMock(return_value=[hit(source, text)])
        draft = AnswerDraft(answer=text, evidence=[{"passage": 1, "quote": text}])
        generate = AsyncMock(return_value=(draft, {"total_tokens": len(text)}))
        output = await qa_graph.ainvoke(
            {"question": "How long?", "source": source},
            context=QAContext(search, generate),
        )
        search.assert_awaited_once_with("How long?", source)
        generate.assert_awaited_once_with("How long?", search.return_value)
        assert set(output) == {"result"}
        result = output["result"]
        assert result["answer"] == text
        assert result["usage"]["total_tokens"] == len(text)
        assert result["citations"][0]["source"] == source

    await asyncio.gather(
        answer("loans.md", "Seven days."), answer("rooms.md", "Two hours.")
    )


async def test_high_similarity_cannot_override_missing_evidence():
    search = AsyncMock(return_value=[hit("loans.md", "Seven days.")])
    draft = AnswerDraft(answer="A $5 fee applies.", evidence=[])
    generate = AsyncMock(return_value=(draft, {"total_tokens": 14}))
    output = await qa_graph.ainvoke(
        {"question": "Late fees?", "source": "loans.md"},
        context=QAContext(search, generate),
    )
    assert output["result"] == {
        "answered": False,
        "answer": NO_ANSWER,
        "citations": [],
        "usage": {"total_tokens": 14},
    }


async def test_invented_quote_fails_validation():
    search = AsyncMock(return_value=[hit("loans.md", "Seven days.")])
    draft = AnswerDraft(
        answer="Four days.", evidence=[{"passage": 1, "quote": "Four days."}]
    )
    generate = AsyncMock(return_value=(draft, {}))
    with pytest.raises(PermanentTaskError, match="Quoted evidence"):
        await qa_graph.ainvoke(
            {"question": "How long?", "source": "loans.md"},
            context=QAContext(search, generate),
        )
    generate.assert_awaited_once()


async def test_transient_failure_left_to_worker_retry_policy():
    search = AsyncMock(return_value=[hit("loans.md", "Seven days.")])
    generate = AsyncMock(side_effect=RetryableTaskError("timeout"))
    with pytest.raises(RetryableTaskError, match="timeout"):
        await qa_graph.ainvoke(
            {"question": "How long?", "source": "loans.md"},
            context=QAContext(search, generate),
        )
    generate.assert_awaited_once()
