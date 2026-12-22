"""Compare a relevance cutoff with first-pass evidence review on Python docstrings."""

import argparse
import asyncio
import json
import sysconfig
from pathlib import Path

import httpx

from app.core.config import get_settings
from app.core.exceptions import TaskExecutionError
from app.llm.langchain_library import LangChainLibrary
from app.rag.qa import locate_quote
from app.rag.rerank import MODEL, REVISION
from app.rag.store import MODEL_ID
from scripts.benchmark_multi_query import collect
from scripts.stdlib_search import SOURCE, passages

# Positive references are for auditing retrieval only. Never include them in model input.
PROBES = {
    "answerable": [
        ("Does gzip.open support both binary and text mode?", "binary or text mode"),
        ("What unit does asyncio.sleep use for the delay?", "in seconds"),
        ("What does shutil.copytree return?", "return the destination directory"),
        ("What type of object does base64.b64encode return?", "return a bytes object"),
    ],
    "missing": [
        (
            "Does gzip.open support text mode, and what is the name of the last file I opened?",
            None,
        ),
        ("How many milliseconds late did asyncio.sleep wake up in my last run?", None),
        ("How many files did shutil.copytree copy on my laptop yesterday?", None),
        (
            "What exact Base64 string did base64.b64encode return in my last session?",
            None,
        ),
    ],
    "unrelated": [
        ("What is the capital of Nepal?", None),
        ("Which planet has the shortest year?", None),
        ("Who painted the Mona Lisa?", None),
        ("What is the tallest mountain in Africa?", None),
    ],
}


async def retrieve_cases(retriever, encoder):
    cases = []
    for group, questions in PROBES.items():
        for question, reference in questions:
            hits = await retriever.search(question, candidates=10, limit=10)
            if len(hits) < 3:
                raise ValueError("Check the standard library index")
            scores = await asyncio.to_thread(
                encoder.score, question, [h.document.page_content for h in hits]
            )
            top = sorted(
                zip(scores, hits, strict=True), key=lambda pair: pair[0], reverse=True
            )[:3]
            selected = [h for _, h in top]
            row = {
                "group": group,
                "question": question,
                "local": top[0][0] > 0,
                "passages": [
                    {
                        "symbol": h.document.metadata["symbol"],
                        "chunk": h.document.metadata["chunk_index"],
                        "logit": s,
                    }
                    for s, h in top
                ],
            }
            if reference:
                row["reference_found"] = any(
                    reference in h.document.page_content for h in selected
                )
            cases.append((row, selected))
    return len(retriever.index.documents), cases


async def review(library, row, hits):
    question = row["question"]
    try:
        decision, usage = await library._evaluate_evidence(question, hits, [question])
        row["usage"] = usage
        if decision.sufficient:
            for citation in decision.evidence:
                locate_quote(citation, hits)
        row["review"] = decision.sufficient and bool(decision.evidence)
        row["evidence"] = (
            [e.model_dump() for e in decision.evidence] if row["review"] else []
        )
    except TaskExecutionError as exc:
        row["error"] = str(exc)
        row["review"] = None


def pending_cases(cases, previous):
    if previous is None:
        return cases
    if not previous["live"] or previous["source"] != SOURCE:
        raise ValueError("Expected a live result from this index")
    pending = []
    for (row, hits), old in zip(cases, previous["rows"], strict=True):
        if any(row[k] != old[k] for k in ("question", "group", "passages")):
            raise ValueError("The question or retrieved passages changed")
        if old["review"] is None:
            row["prior_errors"] = [
                *old.get("prior_errors", []),
                {"error": old["error"], "usage": old.get("usage")},
            ]
            pending.append((row, hits))
        else:
            row.update(old)
    return pending


async def run(live, previous=None):
    count, cases = await collect(retrieve_cases)
    data = {
        "source": SOURCE,
        "chunks": count,
        "model": MODEL_ID,
        "reranker": f"{MODEL}@{REVISION}",
        "live": live,
        "rows": [r for r, _ in cases],
    }
    if live:
        settings = get_settings()
        if (
            settings.openrouter_model != "openrouter/free"
            or settings.openrouter_base_url.rstrip("/")
            != "https://openrouter.ai/api/v1"
            or not settings.openrouter_api_key
        ):
            raise ValueError("Configure the free OpenRouter model and API key first")
        public = {
            doc.page_content for doc in passages(Path(sysconfig.get_path("stdlib")))
        }
        if any(
            h.document.page_content not in public for _, hits in cases for h in hits
        ):
            raise ValueError("Unexpected text in standard library results")
        async with httpx.AsyncClient() as http:
            library = LangChainLibrary(
                http, settings.model_copy(update={"llm_timeout": 60.0})
            )

            async def check(row, hits):
                await review(library, row, hits)
                print(row["group"], row.get("error", row["review"]), flush=True)

            pending = pending_cases(cases, previous)
            for start in range(0, len(pending), 2):
                await asyncio.gather(
                    *(check(*case) for case in pending[start : start + 2])
                )
    return data


def report(data):
    if data["live"]:
        print(
            "Prior failed attempts",
            sum(len(r.get("prior_errors", [])) for r in data["rows"]),
        )
    print("Top logit | local | review | question")
    for row in data["rows"]:
        print(
            f"{row['passages'][0]['logit']:9.3f} {row['local']!s:>7} {row.get('review', '-')!s:>8}  {row['question']}"
        )
    for mode in ("local", "review") if data["live"] else ("local",):
        # Corpus-level answerability differs from support in the retrieved top three.
        supported = [r[mode] for r in data["rows"] if r.get("reference_found")]
        unsupported = [r[mode] for r in data["rows"] if not r.get("reference_found")]
        print(
            mode,
            "supported approvals",
            supported.count(True),
            "/",
            len(supported),
            "unnecessary refusals",
            supported.count(False),
            "unsupported approvals",
            unsupported.count(True),
            "/",
            len(unsupported),
            "errors",
            supported.count(None) + unsupported.count(None),
        )
        for group in PROBES:
            values = [r[mode] for r in data["rows"] if r["group"] == group]
            print(
                mode,
                group,
                "allow",
                values.count(True),
                "abstain",
                values.count(False),
                "errors",
                values.count(None),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--live",
        action="store_true",
        help="Send questions and public docstrings to free OpenRouter for review",
    )
    group.add_argument("--replay", type=Path)
    group.add_argument(
        "--retry-errors",
        type=Path,
        help="Repeat only failed reviews via free OpenRouter on unchanged cases",
    )
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    data = (
        json.loads(args.replay.read_text(encoding="utf-8"))
        if args.replay
        else asyncio.run(
            run(
                args.live or bool(args.retry_errors),
                json.loads(args.retry_errors.read_text(encoding="utf-8"))
                if args.retry_errors
                else None,
            )
        )
    )
    if args.save:
        args.save.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    report(data)
