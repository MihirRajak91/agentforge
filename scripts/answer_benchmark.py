"""Run or replay an answer evaluation with the free OpenRouter client."""

import argparse
import asyncio
import json
from pathlib import Path

import httpx

from app.core.config import get_settings
from app.llm.openrouter import OpenRouterClient


async def run_cases(cases, rubric, judge, previous):
    """On retry, preserve successful reviews and only judge unchanged failed cases."""
    if previous is not None:
        saved = previous["rows"]
        if (
            previous["rubric"] != rubric
            or len(saved) != len(cases)
            or any(
                {key: old[key] for key in case} != case
                for case, old in zip(cases, saved, strict=True)
            )
        ):
            raise ValueError("Cannot retry after changing the rubric or examples")
    rows = []
    for i, case in enumerate(cases):
        old = previous["rows"][i] if previous is not None else None
        if old is not None and old["status"] != "error":
            rows.append(old)
            continue
        result = await judge(case)
        if old is not None:
            result["prior_errors"] = [*old.get("prior_errors", []), old["error"]]
        rows.append({**case, **result})
        print(case["case"], result["status"], flush=True)
    return {"rubric": rubric, "rows": rows}


def show_usage(usage):
    if usage:
        cost = "unknown" if usage["cost"] is None else f"${usage['cost']:.6f}"
        print(
            f"  {usage['total_tokens']} tokens | {usage['latency_ms']:.0f} ms | cost {cost}"
        )


async def live(benchmark, previous):
    settings = get_settings().model_copy(update={"llm_timeout": 60.0})
    async with httpx.AsyncClient() as http:
        return await benchmark(OpenRouterClient(http, settings), previous)


def run_cli(description, benchmark, report):
    parser = argparse.ArgumentParser(description=description)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--live", action="store_true", help="Use free OpenRouter for the sample cases"
    )
    group.add_argument("--replay", type=Path)
    group.add_argument(
        "--retry-errors",
        type=Path,
        help="Rerun only failed examples via free OpenRouter",
    )
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    if args.replay and args.save:
        parser.error("--save requires --live or --retry-errors")
    path = args.replay or args.retry_errors
    previous = json.loads(path.read_text(encoding="utf-8")) if path else None
    data = previous if args.replay else asyncio.run(live(benchmark, previous))
    if args.save:
        args.save.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    raise SystemExit(report(data))
