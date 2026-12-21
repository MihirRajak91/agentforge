"""Compare BM25, dense and hybrid rankings on labeled library queries without an LLM."""

import argparse
import asyncio
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter

from langchain_core.documents import Document
from sqlalchemy.exc import SQLAlchemyError

from app.core.config import get_settings
from app.rag.bm25 import BM25Hit
from app.rag.embeddings import LocalEmbeddings
from app.rag.fusion import DEFAULT_RRF_K, FusedHit, chunk_key
from app.rag.hybrid import DEFAULT_CANDIDATES, HybridRetriever
from app.rag.ingestion import LocalTextLoader, split_document
from app.rag.qa import LIBRARY_SOURCE
from app.rag.store import MODEL_ID, SearchHit, VectorStore, vector_engine

METHODS = ("bm25", "dense", "hybrid")


@dataclass(frozen=True)
class Case:
    query: str
    line: int
    evidence: str


# Each query has one relevant chunk. The line and evidence stay out of the search.
CASES = (
    Case("15", 5, "15 minutes"),
    Case("reserve a study space", 5, "book a study room"),
    Case("How many minutes before an unclaimed reservation expires?", 5, "15 minutes"),
    Case(
        "After returning my laptop, what do I need to collect my room key?",
        5,
        "library card",
    ),
    Case("400 visitors", 9, "Over 400 visitors"),
    Case("weekend attendance", 9, "Over 400 visitors"),
    Case("How long was the Sunday opening trial?", 9, "six-week trial"),
    Case(
        "I go to reading club on Thursdays. Who used the extra Sunday hours most?",
        9,
        "mostly students",
    ),
    Case("book drop", 13, "outdoor book drop"),
    Case("borrowed computer", 13, "Laptop loans"),
    Case(
        "I am visiting the library on Sunday for reading club. How long may I borrow a laptop?",
        13,
        "seven days",
    ),
    Case(
        "I am coming in for the Sunday opening hours to book a study room. Where should I return a laptop?",
        13,
        "technology desk",
    ),
    Case("show of hands", 17, "show of hands"),
    Case("monthly novel discussion", 17, "first Thursday"),
    Case("How does the reading club choose its next book?", 17, "show of hands"),
    Case(
        "I booked a study room on Sunday. When does the reading club meet?",
        17,
        "first Thursday",
    ),
)


def target_chunk(case: Case, chunks: Sequence[Document]) -> tuple[str, int]:
    matches = []
    for doc in chunks:
        offset = case.line - doc.metadata["line_start"]
        lines = doc.page_content.splitlines()
        if 0 <= offset < len(lines) and case.evidence in lines[offset]:
            matches.append(chunk_key(doc))
    if len(matches) != 1:
        raise ValueError(f"Expected one reference passage for {case.query!r}")
    return matches[0]


def rank_of(
    hits: Sequence[BM25Hit | SearchHit | FusedHit], target: tuple[str, int]
) -> int | None:
    return next(
        (rank for rank, hit in enumerate(hits, 1) if chunk_key(hit.document) == target),
        None,
    )


def summarize_ranks(ranks: Sequence[int | None]) -> dict:
    return {
        "hit1": sum(rank == 1 for rank in ranks),
        "hit3": sum(rank is not None and rank <= 3 for rank in ranks),
        "mrr": mean(1 / rank if rank is not None else 0 for rank in ranks),
    }


def summarize(rows: list[dict], method: str) -> dict:
    return {
        **summarize_ranks([row[method]["rank"] for row in rows]),
        "ms": mean(row[method]["ms"] for row in rows),
    }


def validated_targets(
    chunks: Sequence[Document], cases: Sequence[Case]
) -> list[tuple[str, int]]:
    [doc] = LocalTextLoader(Path(LIBRARY_SOURCE)).load()
    if tuple(split_document(doc)) != tuple(chunks):
        raise ValueError("Re-index docs/examples/library.md before benchmarking.")
    return [target_chunk(case, chunks) for case in cases]


async def measure(retriever: HybridRetriever, cases: Sequence[Case] = CASES) -> dict:
    chunks = retriever.index.documents
    targets = validated_targets(chunks, cases)
    depth = len(chunks)

    async def search(method: str, query: str):
        if method == "bm25":
            return retriever.index.search(query, limit=depth)
        if method == "dense":
            vector = await retriever.embeddings.aembed_query(query)
            return await retriever.store.search(
                vector, source=LIBRARY_SOURCE, limit=depth
            )
        return await retriever.search(query, limit=depth)

    for method in METHODS:
        await search(method, "library hours")

    rows = []
    for case, target in zip(cases, targets, strict=True):
        row = {"query": case.query, "line": case.line}
        timings = {method: [] for method in METHODS}
        ranks = {}
        # Rotate the order so each method takes each position once per query.
        for i in range(len(METHODS)):
            for method in METHODS[i:] + METHODS[:i]:
                start = perf_counter()
                hits = await search(method, case.query)
                timings[method].append((perf_counter() - start) * 1000)
                rank = rank_of(hits, target)
                if ranks.setdefault(method, rank) != rank:
                    raise ValueError(f"Unstable {method} ranking for {case.query!r}")
        for method in METHODS:
            row[method] = {"rank": ranks[method], "ms": round(mean(timings[method]), 6)}
        rows.append(row)
    return {
        "source": LIBRARY_SOURCE,
        "model": MODEL_ID,
        "chunks": depth,
        "candidates": DEFAULT_CANDIDATES,
        "rrf_k": DEFAULT_RRF_K,
        "repeats": len(METHODS),
        "rows": rows,
    }


type Experiment = Callable[[HybridRetriever], Awaitable[dict]]


async def collect(experiment: Experiment = measure) -> dict:
    embeddings = LocalEmbeddings()
    engine = vector_engine(get_settings().database_url)
    try:
        async with HybridRetriever.open(
            VectorStore(engine), embeddings, LIBRARY_SOURCE
        ) as retriever:
            return await experiment(retriever)
    finally:
        await engine.dispose()


def report(data: dict) -> None:
    rows = data["rows"]
    print(
        f"{data['source']} | {data['chunks']} chunks | {len(rows)} queries | {data['repeats']} timed runs per query"
    )
    print("Rank 1 is best. A dash means the target was absent.")
    print("Target line   BM25  Dense  Hybrid   Query")
    for row in rows:
        ranks = " ".join(f"{row[m]['rank'] or '-':>6}" for m in METHODS)
        print(f"{row['line']:>11} {ranks}    {row['query']}")
    print("\nMethod       Hit@1     Hit@3       MRR   Mean ms")
    for method in METHODS:
        stats = summarize(rows, method)
        print(
            f"{method:<9} {stats['hit1']:>4}/{len(rows)}   {stats['hit3']:>4}/{len(rows)}"
            f"    {stats['mrr']:.4f}   {stats['ms']:>7.3f}"
        )


def run_cli(
    description: str | None, experiment: Experiment, display: Callable[[dict], None]
) -> None:
    parser = argparse.ArgumentParser(description=description)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save", type=Path, help="Save rankings and mean times to JSON")
    group.add_argument("--replay", type=Path, help="Show a saved report offline")
    args = parser.parse_args()
    if args.replay:
        data = json.loads(args.replay.read_text(encoding="utf-8"))
    else:
        try:
            data = asyncio.run(collect(experiment))
        except SQLAlchemyError:
            parser.error(
                "Check the local pgvector service and index docs/examples/library.md."
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if args.save:
            args.save.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    display(data)


if __name__ == "__main__":
    run_cli(__doc__, measure, report)
