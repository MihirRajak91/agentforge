"""LangChain workflows for library reports, using the worker's HTTP session."""

import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, field
from functools import partial
from time import perf_counter

import httpx
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from openrouter.errors import OpenRouterError
from pydantic import BaseModel

from app.core.config import Settings
from app.core.exceptions import PermanentTaskError, RetryableTaskError
from app.llm.extraction import LibraryReport, VisitorCount
from app.llm.langchain_model import openrouter_model
from app.llm.schemas import LLMUsage
from app.llm.tools import minimum_visitors
from app.rag import RetrievalMode
from app.rag.graph import QAContext, Question, qa_graph
from app.rag.preferences import AnswerPreferences
from app.rag.qa import (
    EVALUATION_PROMPT,
    LIBRARY_SOURCE,
    QA_PROMPT,
    AnswerDraft,
    EvidenceReview,
    Passages,
    hybrid_search,
    prompt_input,
    retrieve,
)

_COUNTS = (
    "Preserve the original number. 'Over 20' means greater_than 20, "
    "whereas '20 or more' means at_least 20."
)
REPORT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Extract the library trial facts as JSON. Keep the deadline as written. "
            + _COUNTS,
        ),
        ("human", "{text}"),
    ]
)
ATTENDANCE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "Call minimum_visitors once for this report. " + _COUNTS),
        ("human", "{text}"),
    ]
)


@tool("minimum_visitors", args_schema=VisitorCount, return_direct=True)
def attendance_tool(count: int, comparison: str) -> int:
    """Calculate minimum possible attendance from the reported count and comparison."""
    return minimum_visitors(VisitorCount(count=count, comparison=comparison))


def usage(message: AIMessage, start: float, expected: str) -> dict:
    meta = message.response_metadata
    tokens = message.usage_metadata
    if meta.get("finish_reason") != expected:
        raise PermanentTaskError(
            f"Expected {expected}, got {meta.get('finish_reason')} from {meta.get('model_name')}"
        )
    if not tokens:
        raise PermanentTaskError("Missing token usage")
    if message.invalid_tool_calls:
        raise PermanentTaskError("Malformed tool call")
    return LLMUsage(
        model=meta.get("model_name"),
        prompt_tokens=tokens["input_tokens"],
        completion_tokens=tokens["output_tokens"],
        total_tokens=tokens["total_tokens"],
        finish_reason=expected,
        latency_ms=(perf_counter() - start) * 1000,
        cost=meta.get("cost"),
    ).model_dump()


@dataclass
class QAMetrics:
    """One graph run's measurements. Use separate instances for concurrent runs."""

    search_ms: list[float] = field(default_factory=list)
    calls: list[tuple[str, dict]] = field(default_factory=list)
    elapsed_ms: float = 0.0

    def reset(self) -> None:
        self.search_ms.clear()
        self.calls.clear()
        self.elapsed_ms = 0.0

    def record(self, node: str, changes: dict) -> None:
        if "search_ms" in changes:
            self.search_ms.append(changes["search_ms"])
        # Streamed updates contain only this call. The final result holds the sum.
        if "usage" in changes:
            self.calls.append((node, changes["usage"].copy()))


class LangChainLibrary:
    def __init__(self, http: httpx.AsyncClient, settings: Settings):
        self.http = http
        self.settings = settings

    @asynccontextmanager
    async def _model(self):
        with openrouter_model(self.http, self.settings) as model:
            try:
                async with asyncio.timeout(self.settings.llm_timeout):
                    yield model
            except TimeoutError, httpx.TransportError:
                raise RetryableTaskError("OpenRouter connection failed") from None
            except OpenRouterError as exc:
                status = exc.status_code
                if status in (408, 429) or status >= 500:
                    raise RetryableTaskError(f"OpenRouter HTTP {status}") from None
                raise PermanentTaskError(
                    f"Invalid OpenRouter response (HTTP {status})"
                ) from None
            except ValueError, TypeError, KeyError:
                raise PermanentTaskError("Invalid LangChain response") from None

    async def _structured[T: BaseModel](
        self, prompt: ChatPromptTemplate, inputs: dict[str, str], schema: type[T]
    ) -> tuple[T, dict]:
        async with self._model() as model:
            chain = prompt | model.with_structured_output(
                schema, method="json_schema", strict=True, include_raw=True
            )
            start = perf_counter()
            result = await chain.ainvoke(inputs)
            raw = result["raw"]
            metadata = usage(raw, start, "stop")
            if result["parsing_error"] or raw.tool_calls:
                raise PermanentTaskError("Invalid structured output")
            # Reject partial JSON that a lenient parser might have repaired.
            return schema.model_validate_json(raw.content), metadata

    async def extract(self, text: str) -> dict:
        report, metadata = await self._structured(
            REPORT_PROMPT, {"text": text}, LibraryReport
        )
        return {"report": report.model_dump(), "usage": metadata}

    async def _evaluate_evidence(
        self, question: str, hits: Passages, query_history: list[str]
    ) -> tuple[EvidenceReview, dict]:
        return await self._structured(
            EVALUATION_PROMPT,
            prompt_input(question, hits, query_history=query_history),
            EvidenceReview,
        )

    async def _draft_answer(
        self,
        question: str,
        hits: Passages,
        *,
        preferences: AnswerPreferences | None = None,
    ) -> tuple[AnswerDraft, dict]:
        prompt = QA_PROMPT
        if preferences is not None:
            prompt = prompt.partial(format_instructions=preferences.instructions())
        return await self._structured(prompt, prompt_input(question, hits), AnswerDraft)

    async def answer(
        self,
        question: str,
        *,
        source: str = LIBRARY_SOURCE,
        retrieval: RetrievalMode = RetrievalMode.DENSE,
        preferences: AnswerPreferences | None = None,
        on_step: Callable[[str], None] | None = None,
        on_suggestion: Callable[[str], None] | None = None,
        metrics: QAMetrics | None = None,
    ) -> dict:
        inputs = Question(question=question, source=source)
        database_url = self.settings.database_url
        session = (
            hybrid_search(database_url)
            if RetrievalMode(retrieval) == RetrievalMode.HYBRID
            else nullcontext(partial(retrieve, database_url))
        )
        async with session as search:
            draft = partial(self._draft_answer, preferences=preferences)
            context = QAContext(search, self._evaluate_evidence, draft)
            return await self._run_graph(
                inputs, context, on_step, on_suggestion, metrics
            )

    @staticmethod
    async def _run_graph(
        inputs: Question,
        context: QAContext,
        on_step: Callable[[str], None] | None,
        on_suggestion: Callable[[str], None] | None,
        metrics: QAMetrics | None,
    ) -> dict:
        if on_step is None and on_suggestion is None and metrics is None:
            output = await qa_graph.ainvoke(inputs, context=context)
            return output["result"]

        result = None
        if metrics is not None:
            metrics.reset()
        start = perf_counter()
        async for update in qa_graph.astream(
            inputs, context=context, stream_mode="updates"
        ):
            for node, changes in update.items():
                if metrics is not None:
                    metrics.record(node, changes)
                if on_step is not None:
                    on_step(node)
                if on_suggestion is not None and changes.get("suggested_query"):
                    on_suggestion(changes["suggested_query"])
                if "result" in changes:
                    result = changes["result"]
        if metrics is not None:
            metrics.elapsed_ms = (perf_counter() - start) * 1000
        if result is None:
            raise PermanentTaskError("Graph ended without an answer")
        return result

    async def attendance(self, text: str) -> dict:
        async with self._model() as model:
            chain = ATTENDANCE_PROMPT | model.bind_tools(
                [attendance_tool], tool_choice="required"
            )
            start = perf_counter()
            message = await chain.ainvoke({"text": text})
            metadata = usage(message, start, "tool_calls")
            if len(message.tool_calls) != 1:
                raise PermanentTaskError("Expected exactly one attendance tool call")
            call = message.tool_calls[0]
            if (
                call["name"] != attendance_tool.name
                or not (call.get("id") or "").strip()
            ):
                raise PermanentTaskError("Invalid attendance tool call")
            args = VisitorCount.model_validate(call["args"])
            minimum = await attendance_tool.ainvoke(args.model_dump())
            return {
                "arguments": args.model_dump(),
                "minimum": minimum,
                "usage": metadata,
            }
