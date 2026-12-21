"""Index a local document or search previously stored chunks."""

import argparse
import asyncio
from pathlib import Path

from app.core.config import get_settings
from app.rag.embeddings import DIMENSIONS, MODEL, LocalEmbeddings
from app.rag.ingestion import LocalTextLoader, split_document
from app.rag.store import VectorStore, vector_engine


async def run(query: str, path: Path | None, limit: int):
    embeddings = LocalEmbeddings()
    engine = vector_engine(get_settings().database_url)
    store = VectorStore(engine)
    try:
        print(f"{MODEL} | {DIMENSIONS} dimensions")
        await store.initialize()
        if path is not None:
            [doc] = LocalTextLoader(path).load()
            chunks = split_document(doc)
            vectors = await embeddings.aembed_documents(
                [c.page_content for c in chunks]
            )
            await store.replace_source(chunks, vectors)
            print(f"Indexed {len(chunks)} chunks from {path.as_posix()}")
        question = await embeddings.aembed_query(query)
        hits = await store.search(question, limit=limit)
        print(f"\n{query}")
        for rank, hit in enumerate(hits, start=1):
            meta = hit.document.metadata
            print(
                f"\n{rank}. cosine similarity {hit.similarity:.4f} | "
                f"{meta['source']} lines {meta['line_start']}-{meta['line_end']}"
            )
            print(hit.document.page_content)
        if not hits:
            print(
                "No indexed documents for this model. Try --index docs/examples/library.md"
            )
    finally:
        await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument(
        "--index", type=Path, help="Index or refresh a UTF-8 Markdown or text file"
    )
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()
    if not args.query.strip() or args.limit < 1:
        parser.error("Provide a nonempty question and a positive limit")
    asyncio.run(run(args.query, args.index, args.limit))
