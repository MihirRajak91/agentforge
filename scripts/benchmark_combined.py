"""Compare the production graph and combined generation on the same library cases."""

import argparse
import asyncio
import json
from functools import partial
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import httpx

from app.core.config import get_settings
from app.core.exceptions import TaskExecutionError
from app.llm.langchain_library import LangChainLibrary, QAMetrics
from app.llm.openrouter import OpenRouterClient
from app.rag.faithfulness import evaluate
from app.rag.graph import QAContext, qa_graph
from app.rag.ingestion import LocalTextLoader, split_document
from app.rag.qa import LIBRARY_SOURCE, retrieve
from app.rag.store import SearchHit
from scripts.benchmark_latency import usage_totals
from scripts.benchmark_rag import CASES
from scripts.combined_graph import combined_graph, generate

GRAPHS = {"separate": qa_graph, "combined": combined_graph}
TARGET_SECONDS = 5


def documents():
    [source] = LocalTextLoader(Path(LIBRARY_SOURCE)).load()
    return split_document(source)


def indices(hits):
    return [h.document.metadata["chunk_index"] for h in hits]


async def run_arm(library, case, arm, search):
    review = (
        library._evaluate_evidence if arm == "separate" else partial(generate, library)
    )
    context = QAContext(search, review, library._draft_answer)
    inputs = {"question": case.question, "source": LIBRARY_SOURCE}
    metrics = QAMetrics()
    trace = {"searches": [], "calls": metrics.calls, "context": []}
    start = perf_counter()
    try:
        async for update in GRAPHS[arm].astream(
            inputs, context=context, stream_mode="updates"
        ):
            for node, changes in update.items():
                metrics.record(node, changes)
                if node == "retrieve":
                    trace["searches"].append(
                        {
                            "query": changes["search_query"],
                            "chunks": indices(changes["hits"]),
                            "ms": changes["search_ms"],
                        }
                    )
                if "supporting_hits" in changes:
                    trace["context"] = indices(changes["supporting_hits"])
                if "result" in changes:
                    result = changes["result"]
                    trace.update(
                        {
                            key: result[key]
                            for key in ("answered", "answer", "citations")
                        }
                    )
    except TaskExecutionError as exc:
        trace["error"] = str(exc)
    trace["elapsed_ms"] = (perf_counter() - start) * 1000
    if "error" not in trace:
        trace["correct"] = case.correct(trace)
    return trace


def save(data, path):
    if path:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


async def benchmark(library, search, docs, previous=None, path=None):
    data = {
        "source": LIBRARY_SOURCE,
        "chunks": [d.page_content for d in docs],
        "rows": [{"case": c.name, "question": c.question} for c in CASES],
    }
    if previous is not None:
        if (
            previous["source"] != data["source"]
            or previous["chunks"] != data["chunks"]
            or [(r["case"], r["question"]) for r in previous["rows"]]
            != [(c.name, c.question) for c in CASES]
        ):
            raise ValueError("Library or cases changed since the original run")
        data = previous
    for i, (case, row) in enumerate(zip(CASES, data["rows"], strict=True)):
        # Alternate the leading arm to limit systematic warm-up or ordering effects.
        for arm in GRAPHS if i % 2 == 0 else reversed(GRAPHS):
            old = row.get(arm)
            if old is not None and "error" not in old:
                continue
            result = await run_arm(library, case, arm, search)
            if old is not None:
                result["prior_errors"] = [
                    *old.get("prior_errors", []),
                    {k: v for k, v in old.items() if k != "prior_errors"},
                ]
            row[arm] = result
            save(data, path)
            print(
                case.name, arm, result.get("error", result.get("correct")), flush=True
            )
    return data


async def live(previous, path):
    settings = get_settings().model_copy(update={"llm_timeout": 60.0})
    docs = documents()

    async def search(query, source):
        hits = await retrieve(settings.database_url, query, source)
        if len(hits) != 3 or any(h.document not in docs for h in hits):
            raise ValueError("Re-index the sample library before running the benchmark")
        return hits

    await search("Library services", LIBRARY_SOURCE)
    async with httpx.AsyncClient() as http:
        return await benchmark(
            LangChainLibrary(http, settings), search, docs, previous, path
        )


def paired(rows):
    pairs = []
    for row in rows:
        if any(arm not in row or "error" in row[arm] for arm in GRAPHS):
            continue
        first = [row[arm]["searches"][0]["chunks"] for arm in GRAPHS]
        if first[0] != first[1] or any(
            row[arm]["searches"][0]["query"] != row["question"] for arm in GRAPHS
        ):
            raise ValueError(f"Different first retrieval for {row['case']}")
        pairs.append(row)
    return pairs


async def judge_answers(data, path):
    """Run the claim judge separately, against each writer's actual context."""
    docs = documents()
    if data["chunks"] != [d.page_content for d in docs]:
        raise ValueError("The saved passages differ from the sample library")
    settings = get_settings().model_copy(update={"llm_timeout": 60.0})
    async with httpx.AsyncClient() as http:
        client = OpenRouterClient(http, settings)
        for row in paired(data["rows"]):
            for arm in GRAPHS:
                run = row[arm]
                if not run["answered"]:
                    continue
                old = run.get("faithfulness")
                if old and old["status"] != "error":
                    continue
                hits = [SearchHit(docs[i], 1.0) for i in run["context"]]
                result = await evaluate(client, row["question"], run["answer"], hits)
                if old:
                    result["prior_errors"] = [
                        *old.get("prior_errors", []),
                        {"error": old["error"], "calls": old["calls"]},
                    ]
                run["faithfulness"] = result
                save(data, path)
                print(
                    row["case"], arm, result.get("error", result["score"]), flush=True
                )
    return data


def summarize(pairs, arm):
    cases = {c.name: c for c in CASES}
    runs = [row[arm] for row in pairs]
    times = [r["elapsed_ms"] / 1000 for r in runs]
    positive = [row[arm] for row in pairs if cases[row["case"]].line is not None]
    negative = [row[arm] for row in pairs if cases[row["case"]].line is None]
    reviews = [r["faithfulness"] for r in runs if r.get("faithfulness")]
    scores = [r["score"] for r in reviews if r["status"] == "scored"]
    # Group by searches, since a repeated set of passages can skip a model call.
    by_depth = {}
    for run, seconds in zip(runs, times, strict=True):
        by_depth.setdefault(len(run["searches"]), []).append(seconds)
    return {
        **usage_totals([u for r in runs for _, u in r["calls"]]),
        "searches": sum(len(r["searches"]) for r in runs),
        "search_ms": sum(s["ms"] for r in runs for s in r["searches"]),
        "elapsed_ms": sum(r["elapsed_ms"] for r in runs),
        "within_target": sum(t <= TARGET_SECONDS for t in times),
        "by_searches": {
            depth: (len(group), mean(group))
            for depth, group in sorted(by_depth.items())
        },
        "mean": mean(times),
        "median": median(times),
        "cited": (sum(r["correct"] for r in positive), len(positive)),
        "abstained": (sum(r["correct"] for r in negative), len(negative)),
        "answered": sum(r["answered"] for r in runs),
        "judged": len(scores),
        "faithfulness": mean(scores) if scores else None,
    }


def report(data):
    rows = data["rows"]
    pairs = paired(rows)
    failed = not pairs or len(rows) != len(pairs)
    print(f"Completed pairs {len(pairs)}/{len(rows)} | failed attempts excluded")
    print("Case          Separate  Combined   (graph seconds)")
    for row in rows:
        times = []
        for arm in GRAPHS:
            run = row.get(arm, {})
            times.append(f"{run['elapsed_ms'] / 1000:.2f}" if "answer" in run else "-")
        print(f"{row['case']:12} {times[0]:>9} {times[1]:>9}")
        for arm in GRAPHS:
            run = row.get(arm, {})
            for attempt in [*run.get("prior_errors", []), run]:
                if "error" in attempt:
                    label = "prior error" if attempt is not run else "error"
                    print(
                        f"  {arm} {label} after {attempt['elapsed_ms'] / 1000:.2f}s: {attempt['error']}"
                    )
            if "answer" in run:
                print(
                    f"  {arm} {'pass' if run['correct'] else 'miss'} | {run['answer']}"
                )
            review = run.get("faithfulness", {})
            for claim in review.get("claims", []):
                if claim["label"] != "supported":
                    print(
                        f"  {arm} judge | {claim['label']} extracted claim: {claim['claim']}"
                    )
            if review.get("status") == "error":
                print(f"  {arm} judge error: {review['error']}")
                failed = True
    if pairs:
        for arm in GRAPHS:
            stats = summarize(pairs, arm)
            cost = "unknown" if stats["cost"] is None else f"${stats['cost']:.6f}"
            print(
                f"{arm} | mean {stats['mean']:.2f}s | median {stats['median']:.2f}s"
                f" | {stats['searches']} searches | {stats['calls']} calls"
                f" | {stats['tokens']} tokens | cost {cost}"
            )
            print(
                f"  Total {stats['elapsed_ms'] / 1000:.2f}s"
                f" | model {stats['model_ms'] / 1000:.2f}s"
                f" | search {stats['search_ms'] / 1000:.2f}s"
                f" | within {TARGET_SECONDS}s {stats['within_target']}/{len(pairs)}"
            )
            for depth, (count, seconds) in stats["by_searches"].items():
                unit = "search" if depth == 1 else "searches"
                print(f"  {depth} {unit} | n={count} | mean graph time {seconds:.2f}s")
            correct, eligible = stats["cited"]
            abstained, negative = stats["abstained"]
            score = stats["faithfulness"]
            label = "unscored" if score is None else f"{score:.1%}"
            print(
                f"  Cited answers {correct}/{eligible} | correct abstentions {abstained}/{negative}"
                f" | model-judged faithfulness {label} ({stats['judged']}/{stats['answered']} answers)"
            )
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--live",
        action="store_true",
        help="Send sample library data to free OpenRouter",
    )
    group.add_argument("--retry-errors", type=Path)
    group.add_argument(
        "--judge",
        type=Path,
        help="Send saved answers and their drafting passages to free OpenRouter to check faithfulness",
    )
    group.add_argument("--replay", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    source = args.replay or args.retry_errors or args.judge
    previous = json.loads(source.read_text(encoding="utf-8")) if source else None
    if args.replay and args.save:
        parser.error("Use --save with --live, --judge or --retry-errors")
    if args.judge:
        data = asyncio.run(judge_answers(previous, args.save))
    elif args.replay:
        data = previous
    else:
        data = asyncio.run(live(previous, args.save))
    save(data, args.save)
    raise SystemExit(report(data))
