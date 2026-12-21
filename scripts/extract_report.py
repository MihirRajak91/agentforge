"""Run one structured extraction on the Day 2 library report."""

import asyncio
import json

import httpx

from app.core.config import get_settings
from app.core.exceptions import TaskExecutionError
from app.llm.extraction import LibraryReport
from app.llm.openrouter import OpenRouterClient
from app.llm.prompts import ChatRequest, Message
from scripts.compare_prompts import REPORT


def check_sample(report: LibraryReport) -> None:
    """Check known facts specific to the Day 2 sample, beyond JSON structure."""
    if report.visitors.count != 400 or report.visitors.comparison != "greater_than":
        raise ValueError("The sample states strictly more than 400 visitors")
    if report.trial_duration_weeks != 6:
        raise ValueError("The sample describes a six-week trial")


async def main():
    request = ChatRequest(
        messages=[
            Message(
                role="system",
                content=(
                    "Extract the library decision and trial facts into JSON. "
                    "Preserve the attendance comparison and the stated number. "
                    "For example, 'over 20' means greater_than 20, "
                    "whereas '20 or more' means at_least 20. "
                    "Keep the deadline as written without adding a year."
                ),
            ),
            Message(role="user", content=REPORT),
        ]
    )
    async with httpx.AsyncClient() as http:
        client = OpenRouterClient(http, get_settings())
        report, response = await client.extract(request, LibraryReport)

    print(REPORT)
    print(json.dumps(report.model_dump(), indent=2))
    print(json.dumps(response.model_dump(exclude={"content"})))
    check_sample(report)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (TaskExecutionError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
