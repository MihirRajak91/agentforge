"""Replay library graph timings and separately account for offline model calls."""

import argparse
import json
from math import ceil
from pathlib import Path
from statistics import mean, median

EXAMPLES = Path(__file__).resolve().parents[1] / "docs/examples"


def usage_totals(calls):
    costs = [u.get("cost") for u in calls]
    return {
        "calls": len(calls),
        "tokens": sum(u["total_tokens"] for u in calls),
        "model_ms": sum(u["latency_ms"] for u in calls),
        "cost": None if None in costs else sum(costs),
    }


def summarize(graph, judges):
    if not graph or any("error" in r for r in graph):
        raise ValueError("Use a completed RAG run for the paired comparison")
    sources = {r["case"]: (r["question"], r["answer"]) for r in graph}
    if len(sources) != len(graph):
        raise ValueError("Duplicate graph case")
    elapsed = sorted(r["elapsed_ms"] for r in graph)
    calls = [call for r in graph for call in r["calls"]]
    online = {
        **usage_totals([usage for _, usage in calls]),
        "requests": len(graph),
        "searches": sum(len(r["search_ms"]) for r in graph),
        "search_ms": sum(sum(r["search_ms"]) for r in graph),
        "elapsed_ms": sum(elapsed),
        "mean_ms": mean(elapsed),
        "median_ms": median(elapsed),
        "p95_ms": elapsed[ceil(0.95 * len(elapsed)) - 1],
        "prior_errors": sum(len(r.get("prior_errors", [])) for r in graph),
        "stages": {
            stage: usage_totals([u for node, u in calls if node == stage])
            for stage in sorted({node for node, _ in calls})
        },
    }
    offline = {}
    for name, data in judges.items():
        rows = [r for r in data["rows"] if r["group"] == "library"]
        pairs = {r["case"]: (r["question"], r["answer"]) for r in rows}
        if len(rows) != len(graph) or pairs != sources:
            raise ValueError(
                f"{name} must cover the same questions and answers exactly once"
            )
        if any(r["status"] == "error" for r in rows):
            raise ValueError(f"Resolve {name} errors before comparing usage")
        if any(
            r["status"] == "scored"
            and r.get("method", "judge") == "judge"
            and r["usage"] is None
            for r in rows
        ):
            raise ValueError(f"Missing {name} judge usage")
        offline[name] = {
            **usage_totals([r["usage"] for r in rows if r["usage"] is not None]),
            "prior_errors": sum(len(r.get("prior_errors", [])) for r in rows),
        }
    return {"graph": online, "offline": offline}


def load_report(directory=EXAMPLES):
    def read(filename):
        return json.loads((directory / filename).read_text(encoding="utf-8"))

    return summarize(
        read("rag-benchmark.json"),
        {name: read(f"answer-{name}.json") for name in ("relevance", "correctness")},
    )


def show_calls(name, usage):
    cost = "unknown" if usage["cost"] is None else f"${usage['cost']:.6f}"
    print(
        f"  {name:18} {usage['calls']:2} calls | {usage['tokens']:6} tokens"
        f" | {usage['model_ms'] / 1000:6.2f} model s | cost {cost}"
    )


def report(data):
    graph = data["graph"]
    print(
        f"Graph | {graph['requests']} completed requests | {graph['elapsed_ms'] / 1000:.2f} s total"
        f" | mean {graph['mean_ms'] / 1000:.2f} s | median {graph['median_ms'] / 1000:.2f} s"
        f" | nearest-rank p95 {graph['p95_ms'] / 1000:.2f} s"
    )
    print(f"  {graph['searches']} searches | {graph['search_ms'] / 1000:.2f} s total")
    for stage, usage in graph["stages"].items():
        show_calls(stage, usage)
    show_calls("Graph model total", graph)
    print("Offline evaluation | excluded from graph latency")
    for judge, usage in data["offline"].items():
        show_calls(judge, usage)
    prior = graph["prior_errors"] + sum(
        j["prior_errors"] for j in data["offline"].values()
    )
    print(f"Earlier failures excluded from timing and usage: {prior}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=EXAMPLES)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    data = load_report(args.directory)
    if args.save:
        args.save.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    report(data)
