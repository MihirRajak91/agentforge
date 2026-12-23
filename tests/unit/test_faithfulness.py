import json
from unittest.mock import AsyncMock

import httpx
import pytest
from langchain_core.documents import Document

from app.core.config import Settings
from app.llm.openrouter import OpenRouterClient
from app.rag.faithfulness import evaluate
from app.rag.qa import NO_ANSWER
from app.rag.store import SearchHit
from scripts import benchmark_faithfulness as demo

pytestmark = pytest.mark.asyncio
HITS = [SearchHit(Document(page_content="The loan lasts seven days."), 0.5)]
QUOTE = {"passage": 1, "quote": "seven days"}
YES = {"claim_id": 1, "label": "supported", "evidence": [QUOTE]}
MISSING = {"claim_id": 2, "label": "insufficient", "evidence": []}


async def run(responses):
    payloads = []

    def handle(request):
        payloads.append(json.loads(request.content))
        response = responses[len(payloads) - 1]
        if isinstance(response, int):
            return httpx.Response(response)
        message = {"content": json.dumps(response)}
        return httpx.Response(
            200,
            json={
                "model": "test:free",
                "usage": {
                    "prompt_tokens": 2,
                    "completion_tokens": 3,
                    "total_tokens": 5,
                    "cost": 0 if len(payloads) == 1 else None,
                },
                "choices": [{"message": message, "finish_reason": "stop"}],
            },
        )

    settings = Settings(database_url="unused", openrouter_api_key="fake")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        result = await evaluate(
            OpenRouterClient(http, settings), "How long?", "One week. No fees.", HITS
        )
    return result, payloads


async def test_isolate_extraction_align_out_of_order_verdicts_and_sum_usage():
    claims = ["The loan lasts a week.", "There are no fees."]
    result, (first, second) = await run(
        [{"claims": claims}, {"verdicts": [MISSING, YES]}]
    )
    assert json.loads(first["messages"][1]["content"]) == {
        "question": "How long?",
        "answer": "One week. No fees.",
    }
    verification = json.loads(second["messages"][1]["content"])
    assert verification["passages"] == [
        {"passage": 1, "text": HITS[0].document.page_content}
    ]
    assert [c["claim"] for c in verification["claims"]] == claims
    assert result["score"] == 0.5
    assert result["claims"][0] == {"claim": claims[0], **YES}
    assert result["usage"]["total_tokens"] == 10
    assert result["usage"]["latency_ms"] == sum(
        c["latency_ms"] for c in result["calls"]
    )
    assert result["usage"]["cost"] is None


@pytest.mark.parametrize("answer", [None, "  ", NO_ANSWER])
async def test_abstentions_skip_judge(answer):
    client = AsyncMock()
    result = await evaluate(client, "Question", answer, HITS)
    client.extract.assert_not_called()
    assert result["status"] == "abstained"
    assert result["score"] is result["usage"] is None


async def test_no_claims_has_no_score():
    result, calls = await run([{"claims": []}])
    assert result["status"] == "no_claims" and result["score"] is None
    assert len(calls) == 1


async def test_contradiction_counts_as_zero():
    result, _ = await run(
        [
            {"claims": ["The loan lasts one day."]},
            {"verdicts": [{**YES, "label": "contradicted"}]},
        ]
    )
    assert result["status"] == "scored" and result["score"] == 0


@pytest.mark.parametrize(
    "verdicts",
    [
        [YES],
        [YES, YES],
        [YES, {**MISSING, "claim_id": 3}],
        [{**YES, "evidence": []}, MISSING],
        [YES, {**MISSING, "evidence": [QUOTE]}],
        [{**YES, "evidence": [{**QUOTE, "passage": 2}]}, MISSING],
        [{**YES, "evidence": [{**QUOTE, "quote": "twelve days"}]}, MISSING],
    ],
)
async def test_reject_invalid_judgment_instead_of_partial_score(verdicts):
    result, _ = await run([{"claims": ["one", "two"]}, {"verdicts": verdicts}])
    assert result["score"] is None and result["status"] == "error"
    assert result["usage"]["total_tokens"] == 10


async def test_failed_verification_preserves_extraction_usage():
    result, _ = await run([{"claims": ["one"]}, 429])
    assert result["status"] == "error" and result["score"] is None
    assert result["usage"]["total_tokens"] == 5
    assert result["usage"]["cost"] == 0


async def test_retry_only_failed_example_and_reject_changed_context(monkeypatch):
    failed = {
        "status": "error",
        "score": None,
        "error": "timeout",
        "calls": [],
        "usage": None,
    }
    success = {"status": "scored", "score": 1.0}
    judge = AsyncMock(
        side_effect=[failed, success, success, {"status": "abstained"}, success]
    )
    monkeypatch.setattr(demo, "evaluate", judge)
    previous = await demo.benchmark(None)
    data = await demo.benchmark(None, previous)
    assert judge.await_count == 5
    assert data["rows"][0]["score"] == 1
    assert data["rows"][0]["prior_errors"][0]["error"] == "timeout"
    assert data["rows"][1:] == previous["rows"][1:]
    previous["passages"] = ["changed"]
    with pytest.raises(ValueError, match="Cannot retry"):
        await demo.benchmark(None, previous)
    assert judge.await_count == 5
