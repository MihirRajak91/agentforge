import json
import sqlite3
from contextlib import closing
from functools import partial
from pathlib import Path
from unittest.mock import AsyncMock, call

import pytest
from langchain_core.documents import Document

from app.core.config import Settings
from app.core.exceptions import RetryableTaskError
from app.llm.langchain_library import LangChainLibrary
from app.rag.conversation import converse
from app.rag.qa import AnswerDraft, EvidenceReview
from app.rag.store import SearchHit
from scripts.ask import ask

pytestmark = pytest.mark.asyncio
LOAN = "How long can I borrow a laptop?"
FOLLOW_UP = "Where do I return it?"
RETURN = "Where do I return the laptop?"


@pytest.fixture
def chat(tmp_path):
    return partial(
        converse, database=tmp_path / "chat.db", source="library.md", thread_id="one"
    )


async def test_reopen_checkpoint_and_isolate_thread_and_source(chat):
    answer = AsyncMock(return_value={"answered": True})
    await chat(LOAN, answer=answer)
    for scope in ({"thread_id": "two"}, {"source": "other.md"}):
        reply = await chat(FOLLOW_UP, answer=answer, **scope)
        assert reply == {"resolved_question": None, "result": None}
    resumed = await chat(FOLLOW_UP, answer=answer)
    assert resumed["resolved_question"] == RETURN
    assert answer.await_args_list == [call(LOAN), call(RETURN)]


async def test_blank_thread_does_not_create_a_shared_checkpoint(chat):
    answer = AsyncMock()
    with pytest.raises(ValueError, match="thread ID"):
        await chat(LOAN, answer=answer, thread_id="  ")
    answer.assert_not_awaited()


async def test_new_subject_and_explicit_constraints_replace_old_topic(chat):
    answer = AsyncMock(return_value={"answered": True})
    await chat(LOAN, answer=answer)
    await chat("Can I collect a room key?", answer=answer)
    await chat("Where can I return it on Sunday?", answer=answer)
    answer.assert_awaited_with("Where can I return the room key on Sunday?")


@pytest.mark.parametrize(
    ("question", "answered"),
    [
        ("Can I borrow a laptop and a charger?", True),
        ("When does the library open?", True),
        ("What is the cost of a reservation?", False),
    ],
)
async def test_unclear_or_unanswered_turn_clears_old_subject(chat, question, answered):
    answer = AsyncMock(side_effect=[{"answered": True}, {"answered": answered}])
    await chat(LOAN, answer=answer)
    await chat(question, answer=answer)
    assert (await chat(FOLLOW_UP, answer=answer))["result"] is None
    assert answer.await_count == 2


async def test_failed_turn_does_not_replace_completed_subject(chat):
    answer = AsyncMock(
        side_effect=[
            {"answered": True},
            RetryableTaskError("timeout"),
            {"answered": True},
        ]
    )
    await chat(LOAN, answer=answer)
    with pytest.raises(RetryableTaskError):
        await chat("Can I collect a room key?", answer=answer)
    await chat(FOLLOW_UP, answer=answer)
    answer.assert_awaited_with(RETURN)


async def test_cli_retrieves_again_and_resets_per_question_state(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(
        "scripts.ask.get_settings", lambda: Settings(database_url="unused")
    )
    source = Path("library.md")
    quotes = ["Laptop loans last seven days.", "Return it to the technology desk."]
    document = Document(
        page_content=" ".join(quotes),
        metadata={"source": str(source), "line_start": 13},
    )
    search = AsyncMock(return_value=[SearchHit(document, 0.9)])
    monkeypatch.setattr("app.llm.langchain_library.retrieve", search)
    usage = {
        "model": "fake",
        "prompt_tokens": 3,
        "completion_tokens": 1,
        "total_tokens": 4,
        "latency_ms": 1,
        "cost": 0,
        "finish_reason": "stop",
    }
    calls = []
    for quote in quotes:
        evidence = [{"passage": 1, "quote": quote}]
        review = EvidenceReview(
            sufficient=True, evidence=evidence, suggested_query=None
        )
        draft = AnswerDraft(answer=quote, evidence=evidence)
        calls.extend([(review, usage), (draft, usage)])
    structured = AsyncMock(side_effect=calls)
    monkeypatch.setattr(LangChainLibrary, "_structured", structured)

    await ask(LOAN, source, thread_id="one")
    capsys.readouterr()
    await ask(FOLLOW_UP, source, thread_id="one", trace=True)
    output = capsys.readouterr().out
    assert f"Resolved question {RETURN}" in output
    assert "library.md:13" in output and quotes[1] in output and quotes[0] not in output
    assert "Searches 1 | Model calls 2" in output
    assert "Model total | 6 in + 2 out = 8 tokens" in output
    assert [c.args[1] for c in search.await_args_list] == [LOAN, RETURN]
    review_input = json.loads(structured.await_args_list[2].args[1]["request"])
    assert review_input["previous_searches"] == [RETURN]
    # The nested QA graph should never persist retrieved passages or drafts.
    with closing(
        sqlite3.connect(tmp_path / ".agentforge" / "conversations.sqlite3")
    ) as db:
        assert db.execute(
            "SELECT DISTINCT checkpoint_ns FROM checkpoints"
        ).fetchall() == [("",)]
    await ask(FOLLOW_UP, source, thread_id="two")
    assert "Which item" in capsys.readouterr().out
    assert search.await_count == 2
