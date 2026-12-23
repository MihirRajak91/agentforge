import json
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.exceptions import RetryableTaskError
from app.llm.openrouter import OpenRouterClient
from app.rag.correctness import AnswerCorrectness, duration_days, evaluate
from app.rag.qa import NO_ANSWER
from scripts import benchmark_correctness as demo

PARTIAL = {
    "verdict": "partial",
    "missing_facts": ["protective sleeve"],
    "contradictory_facts": [],
    "reasoning": "The kit also contains a protective sleeve.",
}


@pytest.mark.parametrize(
    "changes",
    [
        {"verdict": "correct"},
        {"contradictory_facts": ["no sleeve"]},
        {"missing_facts": []},
        {"verdict": "incorrect", "missing_facts": []},
        {"missing_facts": ["  "]},
        {"reasoning": ""},
    ],
)
def test_reject_inconsistent_or_empty_review(changes):
    with pytest.raises(ValidationError):
        AnswerCorrectness.model_validate({**PARTIAL, **changes})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answer", "reference", "verdict"),
    [
        ("One week.", "seven days", "correct"),
        ("14 DAYS", "2 weeks", "correct"),
        ("14 days", "one week", "incorrect"),
        ("zero days", "1 week", "incorrect"),
    ],
)
async def test_complete_duration_locally(answer, reference, verdict):
    client = AsyncMock()
    result = await evaluate(client, demo.LOAN, answer, reference)
    client.extract.assert_not_called()
    assert result["method"] == "duration" and result["usage"] is None
    assert result["verdict"] == verdict
    assert result["review"]["contradictory_facts"] == (
        [answer] if verdict == "incorrect" else []
    )


@pytest.mark.parametrize(
    "text",
    [
        "up to 7 days",
        "7 business days",
        "not seven days",
        "7 days or 14 days",
        "7.5 days",
        "one month",
        "seven days with a renewal",
    ],
)
def test_no_shortcut_for_qualifiers_or_ambiguous_units(text):
    assert duration_days(text) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answer", "reference", "status"),
    [
        (NO_ANSWER, None, "correct_abstention"),
        (" ", "seven days", "unnecessary_refusal"),
        (None, "seven days", "unnecessary_refusal"),
        ("a guessed value", None, "expected_abstention"),
    ],
)
async def test_abstention_outcomes_do_not_get_content_verdicts(
    answer, reference, status
):
    client = AsyncMock()
    result = await evaluate(client, "Question", answer, reference)
    assert result["status"] == status
    assert result["verdict"] is result["usage"] is None
    client.extract.assert_not_called()


@pytest.mark.asyncio
async def test_only_explicit_null_is_an_abstention_label():
    with pytest.raises(ValueError, match="None"):
        await evaluate(AsyncMock(), "Question", None, " ")


@pytest.mark.asyncio
async def test_semantic_judge_gets_three_inputs_and_retains_usage():
    _, question, answer, reference, _ = demo.CONTROLS[-1]

    def respond(request):
        body = json.loads(request.content)
        assert body["response_format"]["json_schema"]["strict"]
        assert json.loads(body["messages"][1]["content"]) == {
            "question": question,
            "answer": answer,
            "reference": reference,
        }
        return httpx.Response(
            200,
            json={
                "model": "test:free",
                "usage": {
                    "prompt_tokens": 6,
                    "completion_tokens": 3,
                    "total_tokens": 9,
                    "cost": 0,
                },
                "choices": [
                    {
                        "message": {"content": json.dumps(PARTIAL)},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    settings = Settings(database_url="unused", openrouter_api_key="fake")
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        result = await evaluate(
            OpenRouterClient(http, settings), question, answer, reference
        )
    assert result["method"] == "judge" and result["verdict"] == "partial"
    assert result["review"] == PARTIAL
    assert result["usage"]["total_tokens"] == 9 and result["usage"]["cost"] == 0
    assert "content" not in result["usage"]


@pytest.mark.asyncio
async def test_retry_excludes_error_from_matches_and_rejects_new_reference(
    monkeypatch, capsys
):
    cases = [c for c in demo.examples() if c["case"] in ("outdated", "same-duration")]
    monkeypatch.setattr(demo, "examples", lambda: cases)
    client = AsyncMock()
    client.extract.side_effect = RetryableTaskError("timeout")
    data = await demo.benchmark(client)
    assert demo.report(data) == 1
    output = capsys.readouterr().out
    assert "matched 1/1 completed" in output
    assert "incorrect 0 | errors 1" in output
    cases[0]["reference"] = "Changed policy"
    with pytest.raises(ValueError, match="Cannot retry"):
        await demo.benchmark(client, data)
    client.extract.assert_awaited_once()
