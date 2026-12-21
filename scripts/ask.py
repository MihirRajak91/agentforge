"""Answer a question using one indexed source and the free OpenRouter model."""

import argparse
import asyncio
from pathlib import Path

import httpx
from sqlalchemy.exc import SQLAlchemyError

from app.core.config import get_settings
from app.core.exceptions import TaskExecutionError
from app.llm.langchain_library import LangChainLibrary, QAMetrics
from app.rag import RetrievalMode
from app.rag.qa import LIBRARY_SOURCE


def show_step(name: str) -> None:
    print(f"Completed {name}", flush=True)


def show_suggestion(query: str) -> None:
    print(f"Suggested search {query!r}", flush=True)


def format_usage(usage: dict) -> str:
    cost = "unknown" if usage["cost"] is None else f"${usage['cost']}"
    return (
        f"{usage['prompt_tokens']} in + {usage['completion_tokens']} out "
        f"= {usage['total_tokens']} tokens | {usage['latency_ms']:.0f} ms | cost {cost}"
    )


def show_metrics(metrics: QAMetrics, total: dict) -> None:
    print(f"\nSearches {len(metrics.search_ms)} | Model calls {len(metrics.calls)}")
    for index, ms in enumerate(metrics.search_ms, 1):
        print(f"  Search {index} | {ms:.0f} ms")
    for index, (node, usage) in enumerate(metrics.calls, 1):
        print(f"  Call {index} {node} | {usage['model']} | {format_usage(usage)}")
    print(f"Model total | {format_usage(total)}")
    print(
        f"Retrieval total {sum(metrics.search_ms):.0f} ms | Graph elapsed {metrics.elapsed_ms:.0f} ms"
    )


async def ask(
    question: str,
    source: Path,
    *,
    trace: bool = False,
    retrieval: RetrievalMode = RetrievalMode.DENSE,
):
    metrics = QAMetrics() if trace else None
    if trace:
        print(f"Retrieval {retrieval}", flush=True)
    async with httpx.AsyncClient() as http:
        result = await LangChainLibrary(http, get_settings()).answer(
            question,
            source=source.as_posix(),
            retrieval=retrieval,
            on_step=show_step if trace else None,
            on_suggestion=show_suggestion if trace else None,
            metrics=metrics,
        )
    print(result["answer"])
    for citation in result["citations"]:
        start, end = citation["line_start"], citation["line_end"]
        lines = str(start) if start == end else f"{start}-{end}"
        print(f"\n{citation['source']}:{lines}\n> {citation['quote']}")
    usage = result["usage"]
    if metrics is not None:
        show_metrics(metrics, usage)
        return
    print(
        f"\n{usage['model']} | {usage['total_tokens']} tokens | reported cost {usage['cost']}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument(
        "--retrieval",
        type=RetrievalMode,
        choices=list(RetrievalMode),
        default=RetrievalMode.DENSE,
        help="Search strategy for the entire run (default dense)",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Print completed nodes, search suggestions, timings and per-call usage",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(LIBRARY_SOURCE),
        help="Indexed source path. Its top passages will be sent to OpenRouter.",
    )
    args = parser.parse_args()
    if not args.question.strip():
        parser.error("Enter a question")
    try:
        asyncio.run(
            ask(args.question, args.source, trace=args.trace, retrieval=args.retrieval)
        )
    except TaskExecutionError as exc:
        raise SystemExit(str(exc)) from None
    except SQLAlchemyError, OSError:
        raise SystemExit(
            "Check the local pgvector service, model cache and document index."
        ) from None
