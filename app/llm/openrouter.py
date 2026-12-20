import asyncio
from time import perf_counter

import httpx

from app.core.config import Settings
from app.core.exceptions import PermanentTaskError, RetryableTaskError
from app.llm.schemas import LLMResponse


class OpenRouterClient:
    def __init__(self, http: httpx.AsyncClient, settings: Settings):
        self.http = http
        self.settings = settings

    async def generate(self, prompt: str) -> LLMResponse:
        key = self.settings.openrouter_api_key
        url = self.settings.openrouter_base_url.rstrip("/")
        if not key or url != "https://openrouter.ai/api/v1":
            raise PermanentTaskError("Check OpenRouter credentials and endpoint")
        if self.settings.openrouter_model != "openrouter/free":
            raise PermanentTaskError("Only openrouter/free is enabled")

        start = perf_counter()
        try:
            async with asyncio.timeout(self.settings.llm_timeout):
                response = await self.http.post(
                    f"{url}/chat/completions",
                    headers={"Authorization": f"Bearer {key.get_secret_value()}"},
                    json={
                        "model": self.settings.openrouter_model,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 2048,
                    },
                    timeout=self.settings.llm_timeout,
                )
        except (TimeoutError, httpx.TransportError) as exc:
            raise RetryableTaskError("OpenRouter connection failed") from exc

        status = response.status_code
        if status in (408, 429) or status >= 500:
            raise RetryableTaskError(f"OpenRouter HTTP {status}")
        if not response.is_success:
            raise PermanentTaskError(f"OpenRouter HTTP {status}")

        try:
            data = response.json()
            choice = data["choices"][0]
            if choice["finish_reason"] != "stop":
                raise PermanentTaskError("OpenRouter did not finish the answer")
            usage = data["usage"]
            return LLMResponse(
                content=choice["message"]["content"],
                model=data["model"],
                prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"],
                total_tokens=usage["total_tokens"],
                finish_reason=choice["finish_reason"],
                latency_ms=(perf_counter() - start) * 1000,
                cost=usage.get("cost"),
            )
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            raise PermanentTaskError("Invalid OpenRouter response") from exc
