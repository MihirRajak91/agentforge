import json
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.exceptions import RetryableTaskError
from app.llm.openrouter import OpenRouterClient
from app.rag.qa import NO_ANSWER
from app.rag.relevance import AnswerRelevance, evaluate
from scripts import benchmark_relevance as demo

FULL = {
    "on_topic": True,
    "addresses_intent": True,
    "preserves_constraints": True,
    "missing_information": [],
    "reasoning": "The answer specifies the return type.",
}


@pytest.mark.parametrize(
    ("changes", "label"),
    [
        ({}, "fully_relevant"),
        (
            {"preserves_constraints": False, "missing_information": ["last run"]},
            "partially_relevant",
        ),
        ({"missing_information": ["second requested detail"]}, "partially_relevant"),
        (
            {"addresses_intent": False, "missing_information": ["path"]},
            "partially_relevant",
        ),
        (
            {
                "on_topic": False,
                "addresses_intent": False,
                "missing_information": ["path"],
            },
            "irrelevant",
        ),
    ],
)
def test_relevance_labels(changes, label):
    assert AnswerRelevance.model_validate({**FULL, **changes}).label == label


@pytest.mark.parametrize(
    "changes",
    [
        {"on_topic": False},
        {"preserves_constraints": False},
        {"missing_information": ["  "]},
        {"reasoning": " "},
        {"addresses_intent": "true"},
    ],
)
def test_inconsistent_or_malformed_review(changes):
    with pytest.raises(ValidationError):
        AnswerRelevance.model_validate({**FULL, **changes})


@pytest.mark.asyncio
async def test_judge_sees_only_question_and_answer():
    def respond(request):
        body = json.loads(request.content)
        assert body["response_format"]["json_schema"]["strict"]
        assert json.loads(body["messages"][1]["content"]) == {
            "question": demo.RETURN,
            "answer": demo.GENERAL,
        }
        return httpx.Response(
            200,
            json={
                "model": "test:free",
                "usage": {
                    "prompt_tokens": 2,
                    "completion_tokens": 3,
                    "total_tokens": 5,
                },
                "choices": [
                    {"message": {"content": json.dumps(FULL)}, "finish_reason": "stop"}
                ],
            },
        )

    settings = Settings(database_url="unused", openrouter_api_key="fake")
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        result = await evaluate(
            OpenRouterClient(http, settings), demo.RETURN, demo.GENERAL
        )
    assert result["label"] == "fully_relevant"
    assert result["review"] == FULL
    assert result["usage"]["total_tokens"] == 5
    assert result["usage"]["cost"] is None
    assert "content" not in result["usage"]


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [None, "  ", NO_ANSWER])
async def test_abstention_skips_judge(answer):
    client = AsyncMock()
    result = await evaluate(client, demo.PRIVATE, answer)
    client.extract.assert_not_called()
    assert result["status"] == "abstained" and result["label"] is None


@pytest.mark.asyncio
async def test_separate_refusals_from_judge_failures_and_retry(monkeypatch, capsys):
    cases = [
        c
        for c in demo.examples()
        if c["case"] in ("return-type", "justified-refusal", "unnecessary-refusal")
    ]
    monkeypatch.setattr(demo, "examples", lambda: cases)
    client = AsyncMock()
    client.extract.side_effect = RetryableTaskError("timeout")
    data = await demo.benchmark(client)
    assert data["rows"][0]["label"] is None
    assert demo.report(data) == 1
    output = capsys.readouterr().out
    assert "Judged 0" in output
    assert "Correct abstentions 1/1" in output
    assert "Unnecessary refusals 1/2" in output
    judge = AsyncMock(return_value={"status": "scored", "label": "fully_relevant"})
    monkeypatch.setattr(demo, "evaluate", judge)
    retried = await demo.benchmark(client, data)
    judge.assert_awaited_once_with(client, demo.RETURN, demo.GENERAL)
    assert retried["rows"][0]["prior_errors"] == ["timeout"]
    assert retried["rows"][1:] == data["rows"][1:]
    data["rows"][0]["question"] = "changed"
    with pytest.raises(ValueError, match="Cannot retry"):
        await demo.benchmark(client, data)
    judge.assert_awaited_once()
