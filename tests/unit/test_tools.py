import json
from unittest.mock import Mock

import httpx
import pytest

from app.core.config import Settings
from app.core.exceptions import PermanentTaskError
from app.llm.extraction import VisitorCount
from app.llm.openrouter import OpenRouterClient
from app.llm.prompts import ChatRequest, Message
from app.llm.tools import minimum_visitors

ARGS = {"count": 400, "comparison": "greater_than"}
ARGS_JSON = json.dumps(ARGS)


def tool_call(name="minimum_visitors", arguments=ARGS_JSON):
    return {
        "id": "call_1",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


@pytest.mark.parametrize(
    "comparison,minimum", [("exact", 400), ("at_least", 400), ("greater_than", 401)]
)
def test_minimum(comparison, minimum):
    assert minimum_visitors(VisitorCount(count=400, comparison=comparison)) == minimum


async def run_exchange(calls, sent, repeat=False):
    def respond(request):
        sent.append(json.loads(request.content))
        use_tool = len(sent) == 1 or repeat
        message = (
            {"role": "assistant", "content": None, "tool_calls": calls}
            if use_tool
            else {"role": "assistant", "content": "At least 401."}
        )
        return httpx.Response(
            200,
            json={
                "model": "fake",
                "choices": [
                    {
                        "message": message,
                        "finish_reason": "tool_calls" if use_tool else "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 3,
                    "total_tokens": 8,
                    "cost": 0,
                },
            },
        )

    settings = Settings(
        database_url="unused",
        openrouter_api_key="fake",
        openrouter_model="openrouter/free",
        openrouter_base_url="https://openrouter.ai/api/v1",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client = OpenRouterClient(http, settings)
        return await client.ask_attendance(
            ChatRequest(messages=[Message(role="user", content="Over 400 visitors.")])
        )


@pytest.mark.asyncio
async def test_exchange():
    sent = []
    result = await run_exchange([tool_call()], sent)
    first, second = sent
    assert first["tool_choice"] == "required"
    assert second["tool_choice"] == "none"
    assert first["tools"] == second["tools"]
    assert (
        first["tools"][0]["function"]["parameters"] == VisitorCount.model_json_schema()
    )
    assert first["model"] == second["model"] == "openrouter/free"
    assert second["messages"][:-2] == first["messages"]
    assert second["messages"][-2]["tool_calls"] == [tool_call()]
    reply = second["messages"][-1]
    assert reply["role"] == "tool"
    assert reply["tool_call_id"] == "call_1"
    assert json.loads(reply["content"]) == {"minimum_visitors": 401}
    assert result.minimum == 401
    assert result.answer.content == "At least 401."
    assert result.first_turn.total_tokens + result.answer.total_tokens == 16


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "calls",
    [
        [],
        [tool_call(), tool_call()],
        [tool_call(name="unexpected")],
        [tool_call(arguments="bad json")],
        [tool_call(arguments=json.dumps(ARGS | {"count": "400"}))],
        [tool_call(arguments=json.dumps(ARGS | {"count": -2}))],
        [tool_call(arguments=json.dumps(ARGS | {"other": True}))],
        [tool_call(arguments=json.dumps(ARGS | {"comparison": "almost"}))],
        [tool_call() | {"id": " "}],
    ],
)
async def test_reject_before_execution(monkeypatch, calls):
    sent = []
    execute = Mock()
    monkeypatch.setattr("app.llm.openrouter.minimum_visitors", execute)
    with pytest.raises(PermanentTaskError):
        await run_exchange(calls, sent)
    execute.assert_not_called()
    assert len(sent) == 1


@pytest.mark.asyncio
async def test_repeated_call_is_rejected(monkeypatch):
    sent = []
    execute = Mock(wraps=minimum_visitors)
    monkeypatch.setattr("app.llm.openrouter.minimum_visitors", execute)
    with pytest.raises(PermanentTaskError):
        await run_exchange([tool_call()], sent, repeat=True)
    execute.assert_called_once()
    assert len(sent) == 2
