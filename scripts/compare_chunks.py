"""Compare two chunking strategies locally, without a model or database."""

import argparse
from pathlib import Path

from app.rag.ingestion import (
    DEFAULT_OVERLAP,
    DEFAULT_SIZE,
    LocalTextLoader,
    split_document,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", type=Path, nargs="?", default=Path("docs/examples/library.md")
    )
    parser.add_argument(
        "--size", type=int, default=DEFAULT_SIZE, help="Maximum characters per chunk"
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_OVERLAP,
        help="Target overlap in characters",
    )
    args = parser.parse_args()
    print(f"Chunk limit {args.size} characters | target overlap {args.overlap}")
    try:
        [document] = LocalTextLoader(args.path).load()
        print(
            f"{document.metadata['source']} | {len(document.page_content)} characters"
        )
        for strategy in ("fixed", "recursive"):
            chunks = split_document(
                document, strategy=strategy, chunk_size=args.size, overlap=args.overlap
            )
            print(f"\n{strategy} | {len(chunks)} chunks")
            previous_end = 0
            repeated = 0
            for chunk in chunks:
                meta = chunk.metadata
                start, end = meta["start_index"], meta["end_index"]
                shared = max(0, previous_end - start)
                repeated += shared
                previous_end = end
                print(
                    f"\n#{meta['chunk_index']} [{start}, {end}) "
                    f"lines {meta['line_start']}-{meta['line_end']} | overlap {shared}"
                )
                print(chunk.page_content.strip())
            print(f"\nRepeated characters: {repeated}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
