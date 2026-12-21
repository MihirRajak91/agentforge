from pathlib import Path

import pytest
from langchain_core.documents import Document

from app.rag.bm25 import BM25Hit, BM25Index
from app.rag.ingestion import LocalTextLoader, split_document
from app.rag.store import SearchHit
from scripts.compare_retrieval import comparison


def test_comparison_joins_by_chunk_even_when_text_repeats():
    docs = [
        Document(
            page_content="Repeated",
            metadata={
                "source": "a.md",
                "chunk_index": i,
                "line_start": i + 1,
                "line_end": i + 1,
            },
        )
        for i in range(2)
    ]
    dense = [SearchHit(docs[1], 0.9), SearchHit(docs[0], 0.2)]
    lexical = [BM25Hit(docs[0], 1.5), BM25Hit(docs[1], 1.5)]
    _, first, second = comparison(docs, lexical, dense).splitlines()
    assert first.split() == [
        "0",
        "1-1",
        "1",
        "1.5",
        "2",
        "0.2000",
        "1",
        "0.03252247",
        "Repeated",
    ]
    assert second.split() == [
        "1",
        "2-2",
        "2",
        "1.5",
        "1",
        "0.9000",
        "2",
        "0.03252247",
        "Repeated",
    ]


def test_no_keyword_hits_still_shows_every_dense_result():
    [doc] = LocalTextLoader(Path("docs/examples/library.md")).load()
    chunks = split_document(doc)
    dense = [SearchHit(chunk, 0.1) for chunk in chunks]
    with BM25Index(chunks) as index:
        lexical = index.search("borrowed computer", limit=len(chunks))
    rows = comparison(chunks, lexical, dense, k=1).splitlines()[1:]
    assert len(rows) == 4
    for rank, row in enumerate(rows, 1):
        assert row.split()[2:5] == ["-", "-", str(rank)]
        assert row.split()[6:8] == [str(rank), f"{1 / (1 + rank):.8f}"]
    assert rows[0].endswith("Study rooms")


@pytest.mark.parametrize("change", ["missing", "extra", "source", "content", "lines"])
def test_comparison_rejects_inconsistent_indexes(change):
    [doc] = LocalTextLoader(Path("docs/examples/library.md")).load()
    chunks = split_document(doc)
    indexed = [chunk.model_copy(deep=True) for chunk in chunks]
    if change == "missing":
        indexed.pop()
    elif change == "extra":
        indexed.append(indexed[0])
    elif change == "source":
        indexed[0].metadata["source"] = "other.md"
    elif change == "content":
        indexed[0].page_content = "Outdated."
    else:
        indexed[0].metadata["line_end"] += 1
    with pytest.raises(ValueError, match="Re-index"):
        comparison(chunks, [], [SearchHit(chunk, 0.5) for chunk in indexed])
