from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from langchain_core.documents import Document

from app.core.config import Settings
from app.llm.langchain_library import LangChainLibrary
from app.rag.qa import AnswerDraft, EvidenceReview
from app.rag.store import SearchHit
from scripts.ask import ask


def usage(model, tokens, ms, cost):
    return {
        "model": model,
        "prompt_tokens": tokens - 1,
        "completion_tokens": 1,
        "total_tokens": tokens,
        "finish_reason": "stop",
        "latency_ms": ms,
        "cost": cost,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("trace", [True, False])
async def test_cli_displays_individual_calls_and_totals(monkeypatch, capsys, trace):
    monkeypatch.setattr(
        "scripts.ask.get_settings", lambda: Settings(database_url="unused")
    )
    first = SearchHit(Document(page_content="Unrelated passage."), 0.9)
    quote = "Seven days."
    second = SearchHit(
        Document(page_content=quote, metadata={"source": "loans.md", "line_start": 13}),
        0.8,
    )
    monkeypatch.setattr(
        "app.llm.langchain_library.retrieve", AsyncMock(side_effect=[[first], [second]])
    )
    miss = EvidenceReview(sufficient=False, evidence=[], suggested_query="loan period")
    evidence = [{"passage": 1, "quote": quote}]
    match = EvidenceReview(sufficient=True, evidence=evidence, suggested_query=None)
    draft = AnswerDraft(answer="One week.", evidence=evidence)
    requests = AsyncMock(
        side_effect=[
            (miss, usage("a", 10, 20, 0.0)),
            (match, usage("b", 12, 30, None)),
            (draft, usage("a", 8, 10, 0.0)),
        ]
    )
    monkeypatch.setattr(LangChainLibrary, "_structured", requests)

    await ask("How long?", Path("loans.md"), trace=trace)
    output = capsys.readouterr().out
    assert requests.await_count == 3
    assert "One week." in output and "loans.md:13" in output
    assert "Unrelated passage." not in output
    if trace:
        assert "Searches 2 | Model calls 3" in output
        assert (
            "Call 1 evaluate_evidence | a | 9 in + 1 out = 10 tokens | 20 ms | cost $0"
            in output
        )
        assert (
            "Call 2 evaluate_evidence | b | 11 in + 1 out = 12 tokens | 30 ms | cost unknown"
            in output
        )
        assert "Call 3 draft_answer | a | 7 in + 1 out = 8 tokens | 10 ms" in output
        assert (
            "Model total | 27 in + 3 out = 30 tokens | 60 ms | cost unknown" in output
        )
        assert "Retrieval total" in output and "Graph elapsed" in output
    else:
        assert "a + b | 30 tokens" in output
        assert "Model calls" not in output
        assert "loan period" not in output
