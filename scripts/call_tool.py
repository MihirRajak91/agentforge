"""Run one attendance tool call and a follow-up answer via OpenRouter."""

import asyncio
import json

import httpx

from app.core.config import get_settings
from app.core.exceptions import TaskExecutionError
from app.llm.openrouter import OpenRouterClient
from app.llm.prompts import ChatRequest, Message
from scripts.compare_prompts import REPORT


async def main():
    request = ChatRequest(
        messages=[
            Message(
                role="system",
                content=(
                    "Use minimum_visitors once with the original number. "
                    "'Over' means greater_than, not at_least. After the tool result, "
                    "answer in one sentence with the minimum in digits and explain why."
                ),
            ),
            Message(
                role="user",
                content=f"{REPORT}\nWhat is the minimum possible attendance?",
            ),
        ]
    )
    async with httpx.AsyncClient() as http:
        result = await OpenRouterClient(http, get_settings()).ask_attendance(request)
    print(json.dumps(result.model_dump(), indent=2))
    if (result.arguments.count, result.arguments.comparison, result.minimum) != (
        400,
        "greater_than",
        401,
    ):
        raise SystemExit("Tool inputs or result disagree with the sample report")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except TaskExecutionError as exc:
        raise SystemExit(str(exc)) from None
