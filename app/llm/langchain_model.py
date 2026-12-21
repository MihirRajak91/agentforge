"""Free OpenRouter model shared by HTTP streams and background workflows."""

from collections.abc import Iterator
from contextlib import contextmanager

import httpx
from langchain_openrouter import ChatOpenRouter
from openrouter import OpenRouter

from app.core.config import Settings
from app.llm.openrouter import free_router_credentials


@contextmanager
def openrouter_model(
    http: httpx.AsyncClient, settings: Settings
) -> Iterator[ChatOpenRouter]:
    """Borrow the caller's async session. Never silently retry a partial answer."""
    url, key = free_router_credentials(settings)
    with OpenRouter(
        api_key=key,
        server_url=url,
        async_client=http,
        retry_config=None,
        timeout_ms=int(settings.llm_timeout * 1000),
    ) as sdk:
        yield ChatOpenRouter(
            client=sdk,
            api_key=settings.openrouter_api_key,
            model=settings.openrouter_model,
            max_tokens=2048,
            openrouter_provider={"require_parameters": True},
            max_retries=0,
            stream_usage=True,
        )
