"""Retrieve top passages from one indexed source without calling an LLM."""

import argparse
import asyncio
from pathlib import Path

from sqlalchemy.exc import SQLAlchemyError

from app.core.config import get_settings
from app.rag.embeddings import LocalEmbeddings
from app.rag.fusion import DEFAULT_RRF_K
from app.rag.hybrid import DEFAULT_CANDIDATES, HybridRetriever
from app.rag.store import VectorStore, vector_engine


async def run(source: str, queries: list[str], candidates: int, limit: int, k: int):
    model = LocalEmbeddings()
    engine = vector_engine(get_settings().database_url)
    try:
        async with HybridRetriever.open(
            VectorStore(engine), model, source
        ) as retriever:
            print(
                f"{source} | up to {candidates} per retriever | top {limit} | RRF k={k}"
            )
            for query in queries:
                hits = await retriever.search(
                    query, candidates=candidates, limit=limit, k=k
                )
                print(f"\n{query!r}")
                if not hits:
                    print(
                        "No indexed passages. Check the source path and run scripts.vector_search --index."
                    )
                for rank, hit in enumerate(hits, 1):
                    meta = hit.document.metadata
                    print(
                        f"{rank}. RRF {hit.score:.8f} | chunk {meta['chunk_index']} | "
                        f"lines {meta['line_start']}-{meta['line_end']}"
                    )
                    print(hit.document.page_content)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", nargs="+")
    parser.add_argument("--source", type=Path, default=Path("docs/examples/library.md"))
    parser.add_argument(
        "--candidates",
        type=int,
        default=DEFAULT_CANDIDATES,
        help="Maximum hits per retriever before fusion",
    )
    parser.add_argument(
        "--limit", type=int, default=3, help="Maximum passages after fusion"
    )
    parser.add_argument(
        "--rrf-k", type=int, default=DEFAULT_RRF_K, help="Rank smoothing constant"
    )
    args = parser.parse_args()
    try:
        asyncio.run(
            run(
                args.source.as_posix(),
                args.queries,
                args.candidates,
                args.limit,
                args.rrf_k,
            )
        )
    except SQLAlchemyError:
        parser.error("Check the local pgvector service and index the selected source.")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
