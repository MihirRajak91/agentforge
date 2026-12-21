"""Rank chunks of a local Markdown or text file by keyword relevance."""

import argparse
from pathlib import Path

from app.rag.bm25 import BM25Index
from app.rag.ingestion import LocalTextLoader, split_document


def run(query: str, source: Path, limit: int) -> None:
    [document] = LocalTextLoader(source).load()
    chunks = split_document(document)
    with BM25Index(chunks) as index:
        hits = index.search(query, limit=limit)

    print(f"BM25 | {len(chunks)} chunks | {query!r}")
    for rank, hit in enumerate(hits, 1):
        meta = hit.document.metadata
        print(
            f"\n{rank}. score {hit.score:.6g} | "
            f"{meta['source']} lines {meta['line_start']}-{meta['line_end']}"
        )
        print(hit.document.page_content)
    if not hits:
        print("No matching terms.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--source", type=Path, default=Path("docs/examples/library.md"))
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()
    if not args.query.strip() or args.limit < 1:
        parser.error("Provide a nonempty query and a positive limit")
    try:
        run(args.query, args.source, args.limit)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
