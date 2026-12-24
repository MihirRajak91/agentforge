"""Answer a question using one indexed source and the free OpenRouter model."""

import argparse
import asyncio
import sqlite3
from functools import partial
from pathlib import Path
from typing import get_args

import httpx
from sqlalchemy.exc import SQLAlchemyError

from app.core.config import get_settings
from app.core.exceptions import TaskExecutionError
from app.llm.langchain_library import LangChainLibrary, QAMetrics
from app.rag import RetrievalMode
from app.rag.conversation import converse
from app.rag.overrides import effective_preferences
from app.rag.preferences import AnswerPreferences, Language, Length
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
    thread_id: str | None = None,
    user_id: str | None = None,
    language: Language | None = None,
    length: Length | None = None,
):
    effective = None
    if user_id is not None or language is not None or length is not None:
        effective = await effective_preferences(
            user_id, AnswerPreferences(language=language, length=length)
        )
    metrics = QAMetrics() if trace else None
    if trace:
        print(f"Retrieval {retrieval}", flush=True)
        if effective is not None:
            print(f"Effective preferences {effective.model_dump_json()}", flush=True)
    async with httpx.AsyncClient() as http:
        answer = partial(
            LangChainLibrary(http, get_settings()).answer,
            source=source.as_posix(),
            retrieval=retrieval,
            preferences=effective,
            on_step=show_step if trace else None,
            on_suggestion=show_suggestion if trace else None,
            metrics=metrics,
        )
        if thread_id is None:
            result = await answer(question)
        else:
            reply = await converse(
                question,
                thread_id=thread_id,
                user_id=user_id,
                source=source.as_posix(),
                database=Path.home() / ".agentforge" / "conversations.sqlite3",
                answer=answer,
            )
            result = reply["result"]
            if result is None:
                print("Which item do you mean? Please name it in your question.")
                return
            if trace:
                print(f"Resolved question {reply['resolved_question']}")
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
        "--language",
        choices=get_args(Language),
        help="Answer language for this question only",
    )
    parser.add_argument(
        "--length",
        choices=get_args(Length),
        help="Answer length for this question only",
    )
    parser.add_argument(
        "--user",
        help="Local profile for preferences and thread history. No authentication.",
    )
    parser.add_argument(
        "--thread",
        help="Resume a local conversation by ID. Saves questions and replies in ~/.agentforge.",
    )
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
    if args.thread is not None and not args.thread.strip():
        parser.error("Enter a nonempty thread ID")
    try:
        asyncio.run(
            ask(
                args.question,
                args.source,
                trace=args.trace,
                retrieval=args.retrieval,
                thread_id=args.thread,
                user_id=args.user,
                language=args.language,
                length=args.length,
            )
        )
    except TaskExecutionError as exc:
        raise SystemExit(str(exc)) from None
    except ValueError as exc:
        parser.error(str(exc))
    except sqlite3.Error:
        raise SystemExit("Check the local memory databases in ~/.agentforge.") from None
    except SQLAlchemyError, OSError:
        raise SystemExit(
            "Check the local pgvector service, model cache and document index."
        ) from None
