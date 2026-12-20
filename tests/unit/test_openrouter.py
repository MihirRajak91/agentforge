import httpx
import pytest

from app.core.config import Settings
from app.core.exceptions import PermanentTaskError, RetryableTaskError
from app.llm.openrouter import OpenRouterClient

pytestmark = pytest.mark.asyncio


async def generate(handler):
    settings = Settings(
        database_url="unused",
        openrouter_api_key="fake",
        openrouter_model="openrouter/free",
        openrouter_base_url="https://openrouter.ai/api/v1",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        return await OpenRouterClient(http, settings).generate("Hello")


@pytest.mark.parametrize("cost", [None, 0.0])
async def test_usage(cost):
    def respond(request):
        assert request.headers["Authorization"] == "Bearer fake"
        usage = {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
        if cost is not None:
            usage["cost"] = cost
        return httpx.Response(
            200,
            json={
                "model": "fake",
                "usage": usage,
                "choices": [{"message": {"content": "Hi"}, "finish_reason": "stop"}],
            },
        )

    result = await generate(respond)
    assert result.content == "Hi"
    assert result.cost == cost


@pytest.mark.parametrize(
    "status,error",
    [(401, PermanentTaskError), (429, RetryableTaskError), (503, RetryableTaskError)],
)
async def test_status(status, error):
    with pytest.raises(error):
        await generate(lambda request: httpx.Response(status))


async def test_timeout():
    def timeout(request):
        raise httpx.ReadTimeout("timeout")

    with pytest.raises(RetryableTaskError):
        await generate(timeout)


@pytest.mark.parametrize(
    "content,reason", [(None, "stop"), ("   ", "stop"), ("partial", "length")]
)
async def test_incomplete(content, reason):
    with pytest.raises(PermanentTaskError):
        await generate(
            lambda request: httpx.Response(
                200,
                json={
                    "model": "fake",
                    "usage": {
                        "prompt_tokens": 2,
                        "completion_tokens": 1,
                        "total_tokens": 3,
                    },
                    "choices": [
                        {"message": {"content": content}, "finish_reason": reason}
                    ],
                },
            )
        )
