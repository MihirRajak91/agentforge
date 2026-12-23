"""Judge answers against references and check controlled verdicts."""

import json
from collections import Counter
from pathlib import Path

from app.rag.correctness import RUBRIC, evaluate
from scripts.answer_benchmark import run_cases, run_cli, show_usage

EXAMPLES = Path(__file__).resolve().parents[1] / "docs/examples"
LOAN = "How long may I borrow a laptop?"
WEEK = "You can borrow a laptop for seven days."

# These labels audit the judge. Only the question, answer and reference enter the prompt.
CONTROLS = [
    (
        "equivalent",
        LOAN,
        "The maximum laptop borrowing period is one week.",
        WEEK,
        "correct",
    ),
    ("outdated", LOAN, WEEK, "You can borrow a laptop for fourteen days.", "incorrect"),
    ("same-duration", LOAN, "One week.", "Seven days.", "correct"),
    ("wrong-duration", LOAN, "14 days", "7 days", "incorrect"),
    (
        "incomplete-kit",
        "What comes in a laptop kit?",
        "A laptop and a charger.",
        "A laptop, a charger and a protective sleeve.",
        "partial",
    ),
]
GOLDEN_ANSWERS = {
    "median-even": ("It averages the two middle observations.", "correct"),
    "dedent": (None, "unnecessary_refusal"),
    "temporary-directory": ("tempfile.mkdtemp returns a directory path.", "correct"),
    "url-plus": ("It leaves plus signs unchanged.", "incorrect"),
    "glob-order": ("No, the results have no guaranteed order.", "correct"),
    "link-exists": ("Use follow_symlinks=True.", "incorrect"),
    "private-path": ("Your last run created /tmp/tmp8x92abc.", "expected_abstention"),
    "outside-domain": (None, "correct_abstention"),
}


def library_references(labels, lines):
    """Check the answer key against library.md independently of generated answers."""
    references = {}
    for label in labels:
        key = label["case"], label["question"]
        if key in references:
            raise ValueError(f"Duplicate library reference: {key}")
        if label["answer"] is None:
            if (
                not label.get("reason", "").strip()
                or "evidence" in label
                or "line" in label
            ):
                raise ValueError(f"Invalid abstention label: {key}")
        else:
            line = label["line"]
            quote = label["evidence"]
            if not (
                label["answer"].strip()
                and quote.strip()
                and 1 <= line <= len(lines)
                and quote in lines[line - 1]
            ):
                raise ValueError(f"Review the reference against library.md: {key}")
        references[key] = label["answer"]
    return references


def examples():
    for name, question, answer, reference, expected in CONTROLS:
        yield {
            "group": "controlled",
            "case": name,
            "question": question,
            "answer": answer,
            "reference": reference,
            "expected": expected,
        }
    golden = json.loads((EXAMPLES / "golden-queries.json").read_text(encoding="utf-8"))
    for row in golden:
        answer, expected = GOLDEN_ANSWERS[row["id"]]
        yield {
            "group": "controlled",
            "case": row["id"],
            "question": row["question"],
            "answer": answer,
            "reference": row["answer"],
            "expected": expected,
        }
    references = library_references(
        json.loads((EXAMPLES / "library-golden.json").read_text(encoding="utf-8")),
        (EXAMPLES / "library.md").read_text(encoding="utf-8").splitlines(),
    )
    saved = json.loads((EXAMPLES / "rag-benchmark.json").read_text(encoding="utf-8"))
    for row in saved:
        yield {
            "group": "library",
            "case": row["case"],
            "question": row["question"],
            "answer": row["answer"],
            "reference": references[row["case"], row["question"]],
        }


async def benchmark(client, previous=None):
    async def judge(case):
        return await evaluate(
            client, case["question"], case["answer"], case["reference"]
        )

    return await run_cases(list(examples()), RUBRIC, judge, previous)


def report(data):
    errors = 0
    for group in ("controlled", "library"):
        rows = [r for r in data["rows"] if r["group"] == group]
        print(f"\n{group} | {len(rows)} responses")
        counts = Counter()
        matches = 0
        for row in rows:
            outcome = row["verdict"] or row["status"]
            counts[outcome] += 1
            print(f"{row['case']}: {outcome} ({row.get('method', 'local')})")
            print(f"  Question: {row['question']}")
            print(f"  Reference: {row['reference'] or '(abstain)'}")
            print(f"  Answer: {row['answer'] or '(abstained)'}")
            for error in row.get("prior_errors", []):
                print(f"  Prior error: {error}")
            if row["status"] == "error":
                print(f"  {row['error']}")
                errors += 1
                continue
            if "expected" in row:
                if outcome == row["expected"]:
                    matches += 1
                else:
                    print(f"  Expected {row['expected']}")
            if row["review"]:
                review = row["review"]
                print(f"  {review['reasoning']}")
                for fact in review["missing_facts"]:
                    print(f"  Missing: {fact}")
                for fact in review["contradictory_facts"]:
                    print(f"  Contradiction: {fact}")
            show_usage(row["usage"])
        if group == "controlled":
            print(
                f"Expected outcomes matched {matches}/{len(rows) - counts['error']} completed"
            )
        print(
            f"Correct {counts['correct']} | partial {counts['partial']} | incorrect {counts['incorrect']} | errors {counts['error']}"
        )
        print(
            f"Correct abstentions {counts['correct_abstention']} | missed abstentions {counts['expected_abstention']} | unnecessary refusals {counts['unnecessary_refusal']}"
        )
    return int(bool(errors))


if __name__ == "__main__":
    run_cli(__doc__, benchmark, report)
