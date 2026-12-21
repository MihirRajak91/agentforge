import json
from unittest.mock import AsyncMock, call

import httpx
import pytest
from langchain_core.documents import Document

from app.core.config import Settings
from app.core.exceptions import PermanentTaskError, RetryableTaskError
from app.llm.langchain_library import LangChainLibrary, QAMetrics
from app.rag.store import SearchHit

pytestmark = pytest.mark.asyncio
VISITORS = {"count": 400, "comparison": "greater_than"}
REPORT = {
    "decision": "Keep Sunday hours",
    "trial_duration_weeks": 6,
    "visitors": VISITORS,
    "primary_audience": "students",
    "extension_until": "end of June",
}


def tool_call(name="minimum_visitors", args=None):
    return {
        "type": "function",
        "id": "call-1",
        "function": {
            "name": name,
            "arguments": json.dumps(args if args is not None else VISITORS),
        },
    }


def completion(content=None, calls=None, finish="stop"):
    message = {"role": "assistant", "content": content}
    if calls is not None:
        message["tool_calls"] = calls
        finish = "tool_calls"
    return httpx.Response(
        200,
        json={
            "id": "test-1",
            "object": "chat.completion",
            "created": 1,
            "system_fingerprint": None,
            "model": "fake:free",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {
                "prompt_tokens": 3,
                "completion_tokens": 7,
                "total_tokens": 10,
                "cost": 0,
            },
        },
    )


async def run_workflow(response, requests, *, extract=False, model="openrouter/free"):
    def handle(request):
        assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
        requests.append(json.loads(request.content))
        if isinstance(response, Exception):
            raise response
        return response

    settings = Settings(
        database_url="unused",
        openrouter_api_key="fake",
        openrouter_model=model,
        openrouter_base_url="https://openrouter.ai/api/v1",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        library = LangChainLibrary(http, settings)
        method = library.extract if extract else library.attendance
        result = await method("Over 400 visitors.")
        assert not http.is_closed
        return result


async def test_extract():
    requests = []
    result = await run_workflow(completion(json.dumps(REPORT)), requests, extract=True)
    assert result["report"] == REPORT
    assert result["usage"]["total_tokens"] == 10
    assert result["usage"]["model"] == "fake:free"
    assert result["usage"]["cost"] == 0
    [payload] = requests
    assert payload["model"] == "openrouter/free"
    assert payload["response_format"]["type"] == "json_schema"
    assert payload["response_format"]["json_schema"]["strict"]
    assert payload["messages"][-1]["content"] == "Over 400 visitors."


@pytest.mark.parametrize(
    "supported,new_passage",
    [(True, False), (False, False), (False, True)],
    ids=["first-answer", "repeated-passages", "new-passage"],
)
@pytest.mark.parametrize("trace", [False, True])
async def test_question_answering(monkeypatch, supported, new_passage, trace):
    quote = "Laptop loans last seven days."
    doc = Document(
        page_content=quote, metadata={"source": "loans.md", "line_start": 13}
    )
    first = [SearchHit(doc, 0.9)]
    second = first.copy()
    if new_passage:
        second.append(SearchHit(Document(page_content="Return at the desk."), 0.6))
    retrieval = AsyncMock(side_effect=[first, second])
    monkeypatch.setattr("app.llm.langchain_library.retrieve", retrieval)
    question = "How long?" if supported else "Late fee?"
    suggestion = None if supported else "overdue laptop charges"
    draft = {
        "answer": "Seven days." if supported else "",
        "evidence": [{"passage": 1, "quote": quote}] if supported else [],
    }
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1 or not supported:
            return completion(
                json.dumps(
                    {
                        "sufficient": supported,
                        "evidence": draft["evidence"],
                        "suggested_query": suggestion if len(requests) == 1 else None,
                    }
                )
            )
        return completion(json.dumps(draft))

    settings = Settings(
        database_url="unused",
        openrouter_api_key="fake",
        openrouter_model="openrouter/free",
        openrouter_base_url="https://openrouter.ai/api/v1",
    )
    steps = []
    suggestions = []
    metrics = QAMetrics() if trace else None
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        result = await LangChainLibrary(http, settings).answer(
            question,
            source="loans.md",
            on_step=steps.append if trace else None,
            on_suggestion=suggestions.append if trace else None,
            metrics=metrics,
        )
    if trace:
        expected = ["retrieve", "evaluate_evidence"]
        if supported:
            expected.extend(["draft_answer", "verify_citations"])
        else:
            expected.append("retrieve")
            if new_passage:
                expected.append("evaluate_evidence")
            expected.append("abstain")
        assert steps == expected
        assert len(metrics.search_ms) == retrieval.await_count
        assert all(ms >= 0 for ms in metrics.search_ms)
        assert [node for node, _ in metrics.calls] == [
            name for name in steps if name in {"evaluate_evidence", "draft_answer"}
        ]
        assert len(metrics.calls) == len(requests)
        assert all(call_usage["total_tokens"] == 10 for _, call_usage in metrics.calls)
        assert sum(u["latency_ms"] for _, u in metrics.calls) == pytest.approx(
            result["usage"]["latency_ms"]
        )
        assert (
            metrics.elapsed_ms >= sum(metrics.search_ms) + result["usage"]["latency_ms"]
        )
    assert suggestions == ([suggestion] if trace and not supported else [])
    assert set(result) == {"answered", "answer", "citations", "usage"}
    searches = [question] if supported else [question, suggestion]
    assert retrieval.await_args_list == [
        call("unused", q, "loans.md") for q in searches
    ]
    assert len(requests) == (2 if supported or new_passage else 1)
    assert all(quote in payload["messages"][-1]["content"] for payload in requests)
    assert requests[0]["response_format"]["json_schema"]["name"] == "EvidenceReview"
    review_input = json.loads(requests[0]["messages"][-1]["content"])
    assert review_input["previous_searches"] == [question]
    assert result["answered"] == supported
    assert result["usage"]["total_tokens"] == 10 * len(requests)
    if supported:
        assert "previous_searches" not in json.loads(
            requests[1]["messages"][-1]["content"]
        )
        assert result["citations"][0]["line_start"] == 13
    else:
        if new_passage:
            retry_input = json.loads(requests[1]["messages"][-1]["content"])
            assert retry_input["question"] == question
            assert retry_input["previous_searches"] == searches
        assert result["citations"] == []


async def test_metrics_only_are_scoped_to_one_run(monkeypatch):
    passage = SearchHit(Document(page_content="Private passage."), 0.8)
    monkeypatch.setattr(
        "app.llm.langchain_library.retrieve", AsyncMock(return_value=[passage])
    )
    response = json.dumps(
        {"sufficient": False, "evidence": [], "suggested_query": None}
    )
    settings = Settings(
        database_url="unused",
        openrouter_api_key="fake",
        openrouter_model="openrouter/free",
    )
    metrics = QAMetrics()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: completion(response))
    ) as http:
        library = LangChainLibrary(http, settings)
        for question in ("Late fees?", "Replacement costs?"):
            result = await library.answer(question, metrics=metrics)
            assert len(metrics.search_ms) == 1
            assert metrics.calls == [("evaluate_evidence", result["usage"])]
            assert "Private passage." not in repr(metrics)
            assert question not in repr(metrics)


async def test_unindexed_source_skips_openrouter(monkeypatch):
    monkeypatch.setattr(
        "app.llm.langchain_library.retrieve", AsyncMock(return_value=[])
    )
    settings = Settings(database_url="unused", openrouter_api_key=None)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: pytest.fail("Unexpected model call"))
    ) as http:
        with pytest.raises(PermanentTaskError, match="No indexed passages"):
            await LangChainLibrary(http, settings).answer(
                "How long?", source="unknown.md"
            )


async def test_attendance_one_request():
    requests = []
    result = await run_workflow(completion(calls=[tool_call()]), requests)
    [payload] = requests
    assert payload["tool_choice"] == "required"
    assert payload["tools"][0]["function"]["name"] == "minimum_visitors"
    assert result["arguments"] == VISITORS
    assert result["minimum"] == 401


@pytest.mark.parametrize(
    "calls",
    [
        [],
        [tool_call(), tool_call()],
        [tool_call("unknown")],
        [tool_call(args=VISITORS | {"extra": 42})],
        [tool_call(args=VISITORS | {"count": "400"})],
        [tool_call(args=VISITORS | {"comparison": "maybe"})],
    ],
)
async def test_rejected_tool_calls(calls):
    with pytest.raises(PermanentTaskError):
        await run_workflow(completion(calls=calls), [])


@pytest.mark.parametrize(
    "content,finish",
    [
        (json.dumps(REPORT)[:-1], "stop"),
        (json.dumps(REPORT), "length"),
        ("{}", "stop"),
    ],
)
async def test_rejected_extraction(content, finish):
    with pytest.raises(PermanentTaskError):
        await run_workflow(completion(content, finish=finish), [], extract=True)


@pytest.mark.parametrize(
    "status,error",
    [(401, PermanentTaskError), (429, RetryableTaskError), (503, RetryableTaskError)],
)
async def test_no_sdk_retry(status, error):
    requests = []
    with pytest.raises(error):
        await run_workflow(
            httpx.Response(status, json={"error": {"message": "test", "code": status}}),
            requests,
        )
    assert len(requests) == 1


async def test_timeout():
    with pytest.raises(RetryableTaskError):
        await run_workflow(httpx.ReadTimeout("timeout"), [])


async def test_reject_paid_model():
    requests = []
    with pytest.raises(PermanentTaskError):
        await run_workflow(completion(), requests, model="paid")
    assert not requests
