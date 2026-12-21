"""Interactive answers over SSE. No task or database transaction is created."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, HTTPException
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langchain_core.exceptions import IncompleteStreamError
from langchain_openrouter import ChatOpenRouter
from openrouter.errors import OpenRouterError
from pydantic import BaseModel, ConfigDict, Field

from app.core.config import Settings, get_settings
from app.core.exceptions import PermanentTaskError
from app.llm.langchain_model import openrouter_model
from app.llm.streaming import StreamMetrics

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/llm", tags=["LLM"])
SettingsDep = Annotated[Settings, Depends(get_settings)]


class StreamRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    prompt: str = Field(min_length=1, max_length=16000)


async def stream_http() -> AsyncIterator[httpx.AsyncClient]:
    # FastAPI closes request-scoped dependencies after the stream ends or disconnects.
    async with httpx.AsyncClient() as http:
        yield http


async def get_stream_model(
    settings: SettingsDep, http: Annotated[httpx.AsyncClient, Depends(stream_http)]
) -> AsyncIterator[ChatOpenRouter]:
    try:
        with openrouter_model(http, settings) as model:
            yield model
    except PermanentTaskError:
        raise HTTPException(503, "Free model is not configured") from None


@router.post("/stream", response_class=EventSourceResponse)
async def stream_answer(
    payload: StreamRequest,
    settings: SettingsDep,
    model: Annotated[ChatOpenRouter, Depends(get_stream_model)],
) -> AsyncIterator[ServerSentEvent]:
    """Read delta events until done or error. A partial answer is never replayed."""
    metrics = StreamMetrics()
    deadline = asyncio.get_running_loop().time() + settings.llm_timeout
    error = None
    try:
        chunks = model.astream(payload.prompt, config={"callbacks": [metrics]})
        async with aclosing(chunks):
            while True:
                # Keep one deadline across reads without timing out an SSE write.
                async with asyncio.timeout_at(deadline):
                    chunk = await anext(chunks, None)
                if chunk is None:
                    break
                if chunk.text:
                    yield ServerSentEvent(event="delta", data={"text": chunk.text})
        if metrics.finish_reason != "stop" or metrics.ttft_ms is None:
            error = "incomplete_answer"
    except TimeoutError, httpx.TimeoutException:
        error = "timeout"
    except OpenRouterError as exc:
        error = "rate_limited" if exc.status_code == 429 else "provider_error"
    except IncompleteStreamError:
        error = "incomplete_answer"
    except (httpx.HTTPError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        # Keep upstream bodies, prompts and credentials out of events and logs.
        logger.warning("Stream failed (%s)", type(exc).__name__)
        error = "stream_failed"

    data = metrics.snapshot()
    if error:
        yield ServerSentEvent(event="error", data={"code": error, **data})
    else:
        yield ServerSentEvent(event="done", data=data)
