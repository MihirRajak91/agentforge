"""Judge controlled answers against one public Python docstring."""

import inspect
import tempfile
from platform import python_version

from langchain_core.documents import Document

from app.rag.faithfulness import evaluate
from app.rag.store import SearchHit
from scripts.answer_benchmark import run_cli, show_usage

RETURN = "Does tempfile.mkdtemp return an open file or a directory path?"
PRIVATE = "What exact path did tempfile.mkdtemp create on my last run?"
CASES = (
    ("supported", RETURN, "tempfile.mkdtemp returns a directory path."),
    (
        "mixed",
        PRIVATE,
        "tempfile.mkdtemp returns a directory path. Your last run created /tmp/tmp8x92abc.",
    ),
    (
        "contradiction",
        RETURN,
        "tempfile.mkdtemp returns an open file instead of a directory path.",
    ),
    ("abstention", PRIVATE, None),
)


async def benchmark(client, previous=None):
    text = f"tempfile.mkdtemp\n{inspect.getdoc(tempfile.mkdtemp)}"
    hits = [SearchHit(Document(page_content=text), 1.0)]
    if previous is not None:
        old_cases = tuple(
            (r["case"], r["question"], r["answer"]) for r in previous["rows"]
        )
        if (
            old_cases != CASES
            or previous["passages"] != [text]
            or previous["python"] != python_version()
        ):
            raise ValueError(
                "Cannot retry after changing the examples or the docstring"
            )
    rows = []
    for i, (name, question, answer) in enumerate(CASES):
        if previous is not None:
            old = previous["rows"][i]
            if old["status"] != "error":
                rows.append(old)
                continue
        result = await evaluate(client, question, answer, hits)
        if previous is not None:
            result["prior_errors"] = [
                *old.get("prior_errors", []),
                {key: old[key] for key in ("error", "calls", "usage")},
            ]
        rows.append({"case": name, "question": question, "answer": answer, **result})
        print(name, result["status"], flush=True)
    return {"python": python_version(), "passages": [text], "rows": rows}


def report(data):
    print(f"Python {data['python']} | controlled answers | judge usage only")
    errors = 0
    for row in data["rows"]:
        score = row["score"]
        label = row["status"] if score is None else f"{score:.1%}"
        print(f"{row['case']}: {label}")
        for prior in row.get("prior_errors", []):
            print(f"  Prior error: {prior['error']} (completed stages only)")
            show_usage(prior["usage"])
        for claim in row["claims"]:
            print(f"  {claim['label']}: {claim['claim']}")
            for item in claim["evidence"]:
                print(f"    [{item['passage']}] {item['quote']}")
        if row["status"] == "error":
            errors += 1
            print(f"  {row['error']} (usage includes completed stages only)")
        show_usage(row["usage"])
    return int(bool(errors))


if __name__ == "__main__":
    run_cli(__doc__, benchmark, report)
