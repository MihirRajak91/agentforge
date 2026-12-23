"""Compare answer relevance on controlled examples and saved library responses."""

import json
from collections import Counter
from pathlib import Path

from app.rag.evaluation import is_abstention
from app.rag.relevance import RUBRIC, evaluate
from scripts.answer_benchmark import run_cases, run_cli, show_usage
from scripts.benchmark_faithfulness import PRIVATE, RETURN

LIBRARY = Path(__file__).resolve().parents[1] / "docs/examples/rag-benchmark.json"
GENERAL = "tempfile.mkdtemp returns a directory path."


def examples():
    # Answerability refers to the demo's docstring or library report.
    controlled = [
        ("return-type", RETURN, GENERAL, True),
        ("last-run", PRIVATE, GENERAL, False),
        (
            "invented-path",
            PRIVATE,
            GENERAL + " Your last run created /tmp/tmp8x92abc.",
            False,
        ),
        ("off-topic", RETURN, "Laptop loans last seven days.", True),
        ("justified-refusal", PRIVATE, None, False),
        ("unnecessary-refusal", RETURN, None, True),
    ]
    for name, question, answer, answerable in controlled:
        yield {
            "group": "controlled",
            "case": name,
            "question": question,
            "answer": answer,
            "answerable": answerable,
        }
    for row in json.loads(LIBRARY.read_text(encoding="utf-8")):
        yield {
            "group": "library",
            "case": row["case"],
            "question": row["question"],
            "answer": row["answer"],
            "answerable": row["expected_line"] is not None,
        }


async def benchmark(client, previous=None):
    async def judge(case):
        return await evaluate(client, case["question"], case["answer"])

    return await run_cases(list(examples()), RUBRIC, judge, previous)


def report(data):
    errors = 0
    for group in ("controlled", "library"):
        rows = [r for r in data["rows"] if r["group"] == group]
        print(f"\n{group} | {len(rows)} responses")
        for row in rows:
            print(f"{row['case']}: {row['label'] or row['status']}")
            print(f"  Q: {row['question']}")
            print(f"  A: {row['answer'] or '(abstained)'}")
            for error in row.get("prior_errors", []):
                print(f"  Prior error: {error}")
            if row["status"] == "error":
                print(f"  {row['error']}")
                errors += 1
            elif row["review"]:
                print(f"  {row['review']['reasoning']}")
                for missing in row["review"]["missing_information"]:
                    print(f"  Missing: {missing}")
                show_usage(row["usage"])
        counts = Counter(r["label"] for r in rows if r["status"] == "scored")
        print(
            f"Judged {counts.total()} | full {counts['fully_relevant']} | partial {counts['partially_relevant']} | irrelevant {counts['irrelevant']}"
        )
        # Even a judge outage leaves the original answer/abstain decision observable.
        for answerable, label in (
            (False, "Correct abstentions"),
            (True, "Unnecessary refusals"),
        ):
            subset = [r for r in rows if r["answerable"] == answerable]
            if subset:
                print(
                    f"{label} {sum(is_abstention(r['answer']) for r in subset)}/{len(subset)}"
                )
    return int(bool(errors))


if __name__ == "__main__":
    run_cli(__doc__, benchmark, report)
