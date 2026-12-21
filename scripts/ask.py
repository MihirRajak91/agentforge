"""Answer a question using one indexed source and the free OpenRouter model."""

import argparse
import asyncio
from pathlib import Path

import httpx
from sqlalchemy.exc import SQLAlchemyError

from app.core.config import get_settings
from app.core.exceptions import TaskExecutionError
from app.llm.langchain_library import LangChainLibrary
from app.rag.qa import LIBRARY_SOURCE


def show_step(name: str) -> None:
    print(f"Completed {name}", flush=True)


def show_suggestion(query: str) -> None:
    print(f"Suggested search {query!r}", flush=True)


async def ask(question: str, source: Path, *, trace: bool = False):
    async with httpx.AsyncClient() as http:
        result = await LangChainLibrary(http, get_settings()).answer(
            question,
            source=source.as_posix(),
            on_step=show_step if trace else None,
            on_suggestion=show_suggestion if trace else None,
        )
    print(result["answer"])
    for citation in result["citations"]:
        start, end = citation["line_start"], citation["line_end"]
        lines = str(start) if start == end else f"{start}-{end}"
        print(f"\n{citation['source']}:{lines}\n> {citation['quote']}")
    usage = result["usage"]
    print(
        f"\n{usage['model']} | {usage['total_tokens']} tokens | reported cost {usage['cost']}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Print completed nodes and suggested searches",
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
        asyncio.run(ask(args.question, args.source, trace=args.trace))
    except TaskExecutionError as exc:
        raise SystemExit(str(exc)) from None
    except SQLAlchemyError, OSError:
        raise SystemExit(
            "Check the local pgvector service, model cache and document index."
        ) from None
