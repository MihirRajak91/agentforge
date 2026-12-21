"""Compare stopping after one search with allowing one retry on the sample library."""

import argparse
import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import httpx
from sqlalchemy.exc import SQLAlchemyError

from app.core.config import get_settings
from app.core.exceptions import TaskExecutionError
from app.llm.langchain_library import LangChainLibrary, QAMetrics
from app.rag.qa import LIBRARY_SOURCE, retrieve


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    line: int | None = None
    pattern: str = ""

    def matches(self, text: str) -> bool:
        return bool(re.search(self.pattern, text, re.IGNORECASE))

    def correct(self, result: dict) -> bool:
        if self.line is None:
            return not result["answered"] and not result["citations"]
        return (
            result["answered"]
            and self.matches(result["answer"])
            and any(
                cite["source"] == LIBRARY_SOURCE
                and cite["line_start"] <= self.line <= cite["line_end"]
                and self.matches(cite["quote"])
                for cite in result["citations"]
            )
        )


CASES = (
    Case(
        "expiry",
        "How many minutes before an unclaimed reservation expires?",
        5,
        r"\b(?:15|fifteen)[ -]minutes?\b",
    ),
    Case(
        "selection",
        "How does the reading club choose its next book?",
        17,
        r"\b(?:show of hands|raising (?:their )?hands)\b",
    ),
    Case(
        "loan",
        "I am visiting the library on Sunday for reading club. How long may I borrow a laptop?",
        13,
        r"\b(?:(?:7|seven)[ -]days?|(?:a|one|1) week)\b",
    ),
    Case(
        "return",
        "I am coming in for the Sunday opening hours to book a study room. Where should I return a laptop?",
        13,
        r"\btechnology desk\b",
    ),
    Case("fee", "How much does the library charge for an overdue laptop?"),
    Case("capacity", "What is the maximum number of people per study room?"),
)


class BenchmarkMetrics(QAMetrics):
    """Track whether each search found the reference fact, independently of the LLM."""

    def __init__(self, case: Case):
        super().__init__()
        self.case = case
        self.found: list[bool] = []

    def reset(self) -> None:
        super().reset()
        self.found.clear()

    def record(self, node: str, changes: dict) -> None:
        super().record(node, changes)
        line = self.case.line
        if node == "retrieve" and line is not None:
            self.found.append(
                any(
                    hit.document.metadata["line_start"]
                    <= line
                    <= hit.document.metadata["line_end"]
                    and self.case.matches(hit.document.page_content)
                    for hit in changes["hits"]
                )
            )


async def benchmark(library: LangChainLibrary, cases=CASES) -> list[dict]:
    rows = []
    for case in cases:
        metrics = BenchmarkMetrics(case)
        suggestions = []
        try:
            result = await library.answer(
                case.question, metrics=metrics, on_suggestion=suggestions.append
            )
        except TaskExecutionError as exc:
            row = {"case": case.name, "error": str(exc)}
        else:
            row = {
                "case": case.name,
                "question": case.question,
                "expected_line": case.line,
                "found": metrics.found,
                "correct": case.correct(result),
                "answer": result["answer"],
                "citations": result["citations"],
                "suggestions": suggestions,
                "search_ms": metrics.search_ms,
                "calls": metrics.calls,
                "elapsed_ms": metrics.elapsed_ms,
            }
        status = row.get("error") or ("pass" if row["correct"] else "miss")
        print(f"{case.name:<12} {status}", flush=True)
        rows.append(row)
    return rows


def summarize(rows: list[dict], *, retry: bool) -> dict:
    """Pair each run with its own first pass so the free router cannot change it."""
    answered = abstained = recovered = searches = calls = tokens = 0
    answerable = missing = initial_misses = 0
    times = []
    for row in rows:
        if "error" in row:
            continue
        # A retry is only reachable after the first review would have abstained.
        stop_early = not retry and len(row["search_ms"]) > 1
        search_ms = row["search_ms"][:1] if stop_early else row["search_ms"]
        requests = row["calls"][:1] if stop_early else row["calls"]
        if row["expected_line"] is None:
            missing += 1
            abstained += stop_early or row["correct"]
        else:
            answerable += 1
            answered += not stop_early and row["correct"]
            if not row["found"][0]:
                initial_misses += 1
                recovered += retry and any(row["found"][1:])
        searches += len(search_ms)
        calls += len(requests)
        tokens += sum(u["total_tokens"] for _, u in requests)
        times.append(sum(search_ms) + sum(u["latency_ms"] for _, u in requests))

    def ratio(count: int, total: int) -> str:
        return f"{count}/{total}" if total else "n/a"

    return {
        "Correct outcomes": ratio(answered + abstained, len(times)),
        "Correct cited answers": ratio(answered, answerable),
        "Correct abstentions": ratio(abstained, missing),
        "Passages recovered": ratio(recovered, initial_misses),
        "Searches": searches,
        "Model calls": calls,
        "Total tokens": tokens,
        "Mean search + model ms": round(mean(times)) if times else "n/a",
    }


def report(rows: list[dict]) -> int:
    errors = sum("error" in row for row in rows)
    prior_errors = sum(len(row.get("prior_errors", [])) for row in rows)
    print(
        f"\nCompleted pairs {len(rows) - errors}/{len(rows)} | Errors excluded {errors + prior_errors}"
    )
    for row in rows:
        for error in row.get("prior_errors", []):
            print(f"  {row['case']} rerun after {error}")
    if errors < len(rows):
        baseline = summarize(rows, retry=False)
        bounded = summarize(rows, retry=True)
        print(f"{'Metric':<26}{'One search*':>14}{'Up to two':>14}")
        for label, value in baseline.items():
            print(f"{label:<26}{value:>14}{bounded[label]:>14}")
        print("* Derived from the same first pass. Times exclude orchestration.")
    return int(bool(errors) or not rows)


async def collect() -> list[dict]:
    settings = get_settings()
    # Warm the local embedding model outside the timed runs.
    if not await retrieve(settings.database_url, "Library services", LIBRARY_SOURCE):
        raise SystemExit("Index docs/examples/library.md first.")
    async with httpx.AsyncClient() as http:
        return await benchmark(LangChainLibrary(http, settings))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save", type=Path, help="Save the live run as JSON")
    group.add_argument("--replay", type=Path, help="Summarize a saved run offline")
    args = parser.parse_args()
    if args.replay:
        raise SystemExit(report(json.loads(args.replay.read_text(encoding="utf-8"))))
    try:
        rows = asyncio.run(collect())
    except SQLAlchemyError, OSError:
        raise SystemExit("Check the pgvector service and local model cache.") from None
    if args.save:
        args.save.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    raise SystemExit(report(rows))
