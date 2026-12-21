import asyncio
import json
from time import perf_counter

import httpx
from pydantic import BaseModel, ValidationError

from app.core.config import Settings
from app.core.exceptions import PermanentTaskError, RetryableTaskError
from app.llm.prompts import ChatRequest, Message
from app.llm.schemas import LLMResponse, LLMUsage
from app.llm.tools import (
    AttendanceCall,
    AttendanceResult,
    attendance_tool,
    minimum_visitors,
)


def free_router_credentials(settings: Settings) -> tuple[str, str]:
    key = settings.openrouter_api_key
    url = settings.openrouter_base_url.rstrip("/")
    if not key or url != "https://openrouter.ai/api/v1":
        raise PermanentTaskError("Check OpenRouter credentials and endpoint")
    if settings.openrouter_model != "openrouter/free":
        raise PermanentTaskError("Only openrouter/free is enabled")
    return url, key.get_secret_value()


class OpenRouterClient:
    def __init__(self, http: httpx.AsyncClient, settings: Settings):
        self.http = http
        self.settings = settings

    async def generate(self, prompt: str) -> LLMResponse:
        return await self.chat(
            ChatRequest(messages=[Message(role="user", content=prompt)])
        )

    async def chat(
        self, request: ChatRequest, *, pin_free_model: bool = False
    ) -> LLMResponse:
        return await self._send(request, pin_free_model=pin_free_model)

    async def extract[T: BaseModel](
        self, request: ChatRequest, output_model: type[T]
    ) -> tuple[T, LLMResponse]:
        response = await self._send(request, output_model=output_model)
        try:
            parsed = output_model.model_validate_json(response.content)
        except ValidationError as exc:
            raise PermanentTaskError("Invalid structured output") from exc
        return parsed, response

    async def _send(
        self,
        request: ChatRequest,
        *,
        pin_free_model: bool = False,
        output_model: type[BaseModel] | None = None,
    ) -> LLMResponse:
        payload = request.model_dump(exclude_none=True)
        payload["model"] = (
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"
            if pin_free_model
            else self.settings.openrouter_model
        )
        payload["max_tokens"] = 2048
        if output_model is not None:
            payload["provider"] = {"require_parameters": True}
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": output_model.__name__,
                    "strict": True,
                    "schema": output_model.model_json_schema(),
                },
            }

        message, usage = await self._post(payload, expected="stop")
        return self._answer(message, usage)

    async def ask_attendance(self, request: ChatRequest) -> AttendanceResult:
        """Allow exactly one validated tool call, then request a final answer."""
        payload = request.model_dump(exclude_none=True)
        payload.update(
            model=self.settings.openrouter_model,
            tools=[attendance_tool()],
            tool_choice="required",
            provider={"require_parameters": True},
            max_tokens=2048,
        )
        message, first = await self._post(payload, expected="tool_calls")
        calls = message.get("tool_calls")
        if not isinstance(calls, list) or len(calls) != 1:
            raise PermanentTaskError("Expected exactly one tool call")
        try:
            call = AttendanceCall.model_validate(calls[0])
        except ValidationError as exc:
            raise PermanentTaskError("Invalid attendance tool call") from exc

        arguments = call.function.arguments
        minimum = minimum_visitors(arguments)
        payload["messages"].extend(
            [
                message,
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps({"minimum_visitors": minimum}),
                },
            ]
        )
        payload["tool_choice"] = "none"
        message, second = await self._post(payload, expected="stop")
        return AttendanceResult(
            arguments=arguments,
            minimum=minimum,
            first_turn=first,
            answer=self._answer(message, second),
        )

    @staticmethod
    def _answer(message: dict, usage: LLMUsage) -> LLMResponse:
        try:
            return LLMResponse(content=message.get("content"), **usage.model_dump())
        except ValidationError as exc:
            raise PermanentTaskError("Invalid OpenRouter response") from exc

    async def _post(self, payload: dict, *, expected: str) -> tuple[dict, LLMUsage]:
        url, key = free_router_credentials(self.settings)

        start = perf_counter()
        try:
            async with asyncio.timeout(self.settings.llm_timeout):
                response = await self.http.post(
                    f"{url}/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json=payload,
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
            if choice["finish_reason"] != expected:
                raise PermanentTaskError(
                    f"Expected OpenRouter finish reason {expected}"
                )
            message = choice["message"]
            if (
                not isinstance(message, dict)
                or message.get("role", "assistant") != "assistant"
            ):
                raise PermanentTaskError("Invalid assistant message")
            if expected == "stop" and message.get("tool_calls"):
                raise PermanentTaskError("Unexpected tool call")
            usage = data["usage"]
            return message, LLMUsage(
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
