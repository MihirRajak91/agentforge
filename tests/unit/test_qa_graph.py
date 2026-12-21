import asyncio
from unittest.mock import AsyncMock

import pytest
from langchain_core.documents import Document

from app.core.exceptions import PermanentTaskError, RetryableTaskError
from app.rag.graph import QAContext, qa_graph
from app.rag.qa import NO_ANSWER, AnswerDraft
from app.rag.store import SearchHit

pytestmark = pytest.mark.asyncio


def hit(source, text):
    return SearchHit(
        Document(page_content=text, metadata={"source": source, "line_start": 3}),
        similarity=0.98,
    )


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
