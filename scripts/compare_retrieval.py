"""Show BM25 and cosine rankings for every chunk in one indexed source."""

import argparse
import asyncio
from pathlib import Path

from langchain_core.documents import Document
from sqlalchemy.exc import SQLAlchemyError

from app.core.config import get_settings
from app.rag.bm25 import BM25Hit, BM25Index
from app.rag.embeddings import LocalEmbeddings
from app.rag.ingestion import LocalTextLoader, split_document
from app.rag.store import SearchHit, VectorStore, vector_engine

EXAMPLES = ("book drop", "borrowed computer", "400 visitors")


def chunk_key(doc: Document) -> tuple[str, int]:
    return doc.metadata["source"], doc.metadata["chunk_index"]


def comparison(
    chunks: list[Document], lexical: list[BM25Hit], dense: list[SearchHit]
) -> str:
    # The file may have changed since the vectors were indexed.
    indexed = {chunk_key(hit.document): hit.document for hit in dense}
    if len(dense) != len(chunks) or indexed != {chunk_key(doc): doc for doc in chunks}:
        raise ValueError(
            "Local chunks differ from the vector index. Re-index the same source "
            "with scripts.vector_search --index before comparing."
        )
    keywords = {
        chunk_key(hit.document): (rank, hit.score)
        for rank, hit in enumerate(lexical, 1)
    }
    vectors = {
        chunk_key(hit.document): (rank, hit.similarity)
        for rank, hit in enumerate(dense, 1)
    }
    header = (
        f"{'Chunk':>5}  {'Lines':>9}   {'BM25 #':>6} {'Score':>11}   "
        f"{'Dense #':>7} {'Cosine':>8}   Passage"
    )
    rows = [header]
    for doc in chunks:
        key = chunk_key(doc)
        rank, score = keywords.get(key, (None, None))
        bm25 = "-" if score is None else f"{score:.6g}"
        position, cosine = vectors[key]
        lines = f"{doc.metadata['line_start']}-{doc.metadata['line_end']}"
        text = doc.page_content.splitlines()
        label = next((line[3:] for line in text if line.startswith("## ")), text[0])
        rows.append(
            f"{key[1]:>5}  {lines:>9}   {rank or '-':>6} {bm25:>11}   "
            f"{position:>7} {cosine:>8.4f}   {label[:50]}"
        )
    return "\n".join(rows)


async def run(source: Path, queries: list[str]) -> None:
    [document] = LocalTextLoader(source).load()
    chunks = split_document(document)
    model = LocalEmbeddings()
    engine = vector_engine(get_settings().database_url)
    try:
        store = VectorStore(engine)
        with BM25Index(chunks) as index:
            print(
                f"{source.as_posix()} | {len(chunks)} chunks | - means no keyword match"
            )
            for query in queries:
                vector = await model.aembed_query(query)
                dense = await store.search(vector, source=source.as_posix(), limit=None)
                lexical = index.search(query, limit=len(chunks))
                print(f"\n{query!r}")
                print(comparison(chunks, lexical, dense))
    finally:
        await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", nargs="*", default=list(EXAMPLES))
    parser.add_argument("--source", type=Path, default=Path("docs/examples/library.md"))
    args = parser.parse_args()
    if any(not query.strip() for query in args.queries):
        parser.error("Enter nonempty queries")
    try:
        asyncio.run(run(args.source, args.queries))
    except SQLAlchemyError:
        parser.error("Check the local pgvector service and index the selected source.")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
