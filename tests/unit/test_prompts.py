import json

import httpx
import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.llm.openrouter import OpenRouterClient
from app.llm.prompts import ChatRequest, summary_messages
from scripts.compare_prompts import cases


def test_experiment_changes_one_variable():
    baseline, few, warmer, narrower = [request for _, request in cases()]
    assert baseline.messages == warmer.messages == narrower.messages
    assert baseline.top_p == warmer.top_p == few.top_p
    assert baseline.temperature == narrower.temperature == few.temperature
    assert baseline.temperature < warmer.temperature
    assert baseline.top_p > narrower.top_p
    assert [m.role for m in few.messages] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    assert [few.messages[0], few.messages[-1]] == baseline.messages


@pytest.mark.parametrize(
    "options", [{"temperature": -1}, {"temperature": 3}, {"top_p": 0}, {"top_p": 1.1}]
)
def test_invalid_sampling(options):
    with pytest.raises(ValidationError):
        ChatRequest(messages=summary_messages("Report"), **options)


@pytest.mark.asyncio
async def test_chat_and_original_generate():
    payloads = []

    def respond(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "model": "fake",
                "choices": [
                    {"finish_reason": "stop", "message": {"content": "Summary"}}
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "total_tokens": 12,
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
        await client.generate("Hello")
        for _, request in cases():
            await client.chat(request, pin_free_model=True)
            assert payloads[-1]["model"].endswith(":free")
            for key, value in request.model_dump().items():
                assert payloads[-1][key] == value
    assert payloads[0] == {
        "model": "openrouter/free",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 2048,
    }
