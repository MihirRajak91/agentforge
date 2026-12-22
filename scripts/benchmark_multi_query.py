"""Compare query diversity with deeper retrieval on standard library docstrings."""

import argparse
import asyncio
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from app.core.config import get_settings
from app.rag.embeddings import LocalEmbeddings
from app.rag.hybrid import HybridRetriever
from app.rag.multi_query import candidate_pool
from app.rag.rerank import MODEL, REVISION, CrossEncoder
from app.rag.store import MODEL_ID, VectorStore, vector_engine
from scripts.benchmark_retrieval import summarize_ranks
from scripts.compare_queries import focus_query
from scripts.stdlib_search import SCHEMA, SOURCE

CASES = (
    *(
        (
            f"{m}.open",
            f"I use the {m} module. How do I open a compressed file in text mode?",
        )
        for m in ("gzip", "bz2", "lzma")
    ),
    (
        "zipfile.ZipFile.extractall",
        "I have a ZIP archive. How do I extract all members into a directory?",
    ),
    (
        "tarfile.TarFile.extractall",
        "I have a tar archive. How do I extract all members into a directory?",
    ),
    ("json.loads", "I use JSON. How do I deserialize a string into a Python object?"),
    ("json.dumps", "I use JSON. How do I serialize a Python object to a string?"),
    (
        "pathlib.Path.read_text",
        "I use pathlib. How do I read the contents of a file as text?",
    ),
    (
        "pathlib.Path.write_text",
        "I use pathlib. How do I write text to a file and close the file?",
    ),
    (
        "shutil.copytree",
        "I just finished reading a JSON file. How do I recursively copy an entire directory tree?",
    ),
    (
        "shutil.rmtree",
        "I am writing a ZIP importer. How do I delete an entire directory tree?",
    ),
    (
        "asyncio.tasks.sleep",
        "I am downloading a gzip file. How do I pause a coroutine for a given time?",
    ),
    (
        "asyncio.tasks.wait_for",
        "I use asyncio. How do I wait for a coroutine with a timeout?",
    ),
    (
        "urllib.parse.urljoin",
        "I am reading a CSV file. How do I combine a base URL and a relative URL?",
    ),
    (
        "base64.b64encode",
        "I work with zip archives. How do I encode bytes using Base64?",
    ),
    (
        "base64.b64decode",
        "I work with tar archives. How do I decode a Base64 string into bytes?",
    ),
)
METHODS = ("original10", "rewrite10", "original20", "multi10")


def rank(hits, target):
    return next(
        (i for i, h in enumerate(hits, 1) if h.document.metadata["symbol"] == target),
        None,
    )


async def measure(retriever, encoder):
    docs = retriever.index.documents
    missing = {t for t, _ in CASES} - {d.metadata["symbol"] for d in docs}
    if missing:
        raise ValueError(
            f"Missing target symbols {sorted(missing)}. Check the standard library index."
        )
    rows = []
    for target, question in CASES:
        focused = focus_query(question)
        row = {"target": target, "question": question, "rewrite": focused}
        for method in METHODS:
            start = perf_counter()
            if method == "multi10":
                hits = await candidate_pool(retriever, question, focused)
            else:
                query = focused if method == "rewrite10" else question
                depth = 20 if method == "original20" else 10
                hits = await retriever.search(query, candidates=depth, limit=depth)
            ordered = await asyncio.to_thread(encoder.rerank, question, hits)
            row[method] = {
                "pool": len(hits),
                "before": rank(hits, target),
                "after": rank(ordered, target),
                "ms": round((perf_counter() - start) * 1000, 2),
            }
        rows.append(row)
    return {
        "source": SOURCE,
        "chunks": len(docs),
        "model": MODEL_ID,
        "reranker": f"{MODEL}@{REVISION}",
        "rows": rows,
    }


async def collect(experiment=measure):
    engine = vector_engine(get_settings().database_url)
    try:
        store = VectorStore(
            engine.execution_options(schema_translate_map={None: SCHEMA})
        )
        async with HybridRetriever.open(store, LocalEmbeddings(), SOURCE) as retriever:
            encoder = CrossEncoder()
            encoder.score("warm up", ["example"])
            return await experiment(retriever, encoder)
    finally:
        await engine.dispose()


def report(data):
    rows = data["rows"]
    print(f"{data['chunks']} passages | {len(rows)} targets")
    print("Target ranks after reranking (- means absent)")
    print(f"{'Symbol':30}", *(f"{m:>10}" for m in METHODS))
    for row in rows:
        print(
            f"{row['target']:30}", *(f"{row[m]['after'] or '-':>10}" for m in METHODS)
        )
    print("Method       Found   Hit@3 before -> after   Hit@1   Mean pool    Mean ms")
    for m in METHODS:
        results = [row[m] for row in rows]
        found = sum(r["before"] is not None for r in results)
        before = summarize_ranks([r["before"] for r in results])
        after = summarize_ranks([r["after"] for r in results])
        print(
            f"{m:12} {found:5} {before['hit3']:14} -> {after['hit3']:5} {after['hit1']:7} {mean(r['pool'] for r in results):11.1f} {mean(r['ms'] for r in results):10.1f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save", type=Path)
    group.add_argument("--replay", type=Path)
    args = parser.parse_args()
    data = (
        json.loads(args.replay.read_text(encoding="utf-8"))
        if args.replay
        else asyncio.run(collect())
    )
    if args.save:
        args.save.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    report(data)
