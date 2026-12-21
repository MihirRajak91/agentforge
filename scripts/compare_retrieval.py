"""Show BM25, cosine and fused rankings for every chunk in one indexed source."""

import argparse
import asyncio
from pathlib import Path

from langchain_core.documents import Document
from sqlalchemy.exc import SQLAlchemyError

from app.core.config import get_settings
from app.rag.bm25 import BM25Hit, BM25Index
from app.rag.embeddings import LocalEmbeddings
from app.rag.fusion import DEFAULT_RRF_K, chunk_key, reciprocal_rank_fusion
from app.rag.ingestion import LocalTextLoader, split_document
from app.rag.store import SearchHit, VectorStore, vector_engine

EXAMPLES = ("book drop", "borrowed computer", "400 visitors")


def comparison(
    chunks: list[Document],
    lexical: list[BM25Hit],
    dense: list[SearchHit],
    *,
    k: int = DEFAULT_RRF_K,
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
    fused = {
        chunk_key(hit.document): (rank, hit.score)
        for rank, hit in enumerate(reciprocal_rank_fusion(lexical, dense, k=k), 1)
    }
    header = (
        f"{'Chunk':>5}  {'Lines':>9}   {'BM25 #':>6} {'Score':>11}   "
        f"{'Dense #':>7} {'Cosine':>8}   {'RRF #':>5} {'RRF score':>10}   Passage"
    )
    rows = [header]
    for doc in chunks:
        key = chunk_key(doc)
        rank, score = keywords.get(key, (None, None))
        bm25 = "-" if score is None else f"{score:.6g}"
        position, cosine = vectors[key]
        fused_rank, fused_score = fused[key]
        lines = f"{doc.metadata['line_start']}-{doc.metadata['line_end']}"
        text = doc.page_content.splitlines()
        label = next((line[3:] for line in text if line.startswith("## ")), text[0])
        rows.append(
            f"{key[1]:>5}  {lines:>9}   {rank or '-':>6} {bm25:>11}   "
            f"{position:>7} {cosine:>8.4f}   {fused_rank:>5} {fused_score:>10.8f}   {label[:50]}"
        )
    return "\n".join(rows)


async def run(source: Path, queries: list[str], *, k: int = DEFAULT_RRF_K) -> None:
    [document] = LocalTextLoader(source).load()
    chunks = split_document(document)
    model = LocalEmbeddings()
    engine = vector_engine(get_settings().database_url)
    try:
        store = VectorStore(engine)
        with BM25Index(chunks) as index:
            print(
                f"{source.as_posix()} | {len(chunks)} chunks | RRF k={k} | - means no keyword match"
            )
            for query in queries:
                vector = await model.aembed_query(query)
                dense = await store.search(vector, source=source.as_posix(), limit=None)
                lexical = index.search(query, limit=len(chunks))
                print(f"\n{query!r}")
                print(comparison(chunks, lexical, dense, k=k))
    finally:
        await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", nargs="*", default=list(EXAMPLES))
    parser.add_argument("--source", type=Path, default=Path("docs/examples/library.md"))
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=DEFAULT_RRF_K,
        help="Rank smoothing constant (default 60). Smaller values favor top positions.",
    )
    args = parser.parse_args()
    if args.rrf_k < 0:
        parser.error("RRF k must be nonnegative")
    if any(not query.strip() for query in args.queries):
        parser.error("Enter nonempty queries")
    try:
        asyncio.run(run(args.source, args.queries, k=args.rrf_k))
    except SQLAlchemyError:
        parser.error("Check the local pgvector service and index the selected source.")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
