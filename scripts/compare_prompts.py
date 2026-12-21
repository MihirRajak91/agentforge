"""Run a small free-only prompt comparison with uv run python -m scripts.compare_prompts."""

import argparse
import asyncio
import json

import httpx

from app.core.config import get_settings
from app.core.exceptions import TaskExecutionError
from app.llm.openrouter import OpenRouterClient
from app.llm.prompts import ChatRequest, summary_messages

REPORT = (
    "The library ran a six-week trial of Sunday opening hours. "
    "Over 400 visitors used the new hours, mostly students. "
    "The board voted to keep Sunday hours through the end of June."
)


def cases():
    for name, examples, temperature, top_p in [
        ("zero-shot", False, 0.2, 1.0),
        ("few-shot", True, 0.2, 1.0),
        ("higher-temperature", False, 0.9, 1.0),
        ("lower-top-p", False, 0.2, 0.8),
    ]:
        yield (
            name,
            ChatRequest(
                messages=summary_messages(REPORT, examples=examples),
                temperature=temperature,
                top_p=top_p,
            ),
        )


async def main(router: bool):
    failed = False
    async with httpx.AsyncClient() as http:
        client = OpenRouterClient(http, get_settings())
        for name, request in cases():
            row = {
                "case": name,
                "temperature": request.temperature,
                "top_p": request.top_p,
            }
            try:
                result = await client.chat(request, pin_free_model=not router)
                row.update(result.model_dump(), words=len(result.content.split()))
            except TaskExecutionError as exc:
                row["error"] = str(exc)
                failed = True
            print(json.dumps(row), flush=True)
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--router", action="store_true", help="Allow different free models across cases"
    )
    raise SystemExit(asyncio.run(main(parser.parse_args().router)))
