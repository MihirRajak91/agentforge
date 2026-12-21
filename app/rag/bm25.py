"""Local BM25 ranking for the same document chunks used by dense retrieval."""

import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.documents import Document


@dataclass(frozen=True)
class BM25Hit:
    document: Document
    score: float


class BM25Index:
    """Build once per source and reuse for multiple queries within a with block."""

    def __init__(self, documents: Sequence[Document]):
        self.documents = tuple(documents)

    def __enter__(self):
        self.db = sqlite3.connect(":memory:")
        try:
            self.db.execute("CREATE VIRTUAL TABLE passages USING fts5(content)")
            self.db.executemany(
                "INSERT INTO passages(rowid, content) VALUES (?, ?)",
                ((i, doc.page_content) for i, doc in enumerate(self.documents, 1)),
            )
        except Exception:
            self.db.close()
            raise
        return self

    def __exit__(self, *exc):
        self.db.close()

    def search(self, query: str, *, limit: int = 3) -> list[BM25Hit]:
        if limit < 1:
            raise ValueError("Limit must be positive")
        # Quote each word so user text such as NOT cannot become an FTS operator.
        terms = dict.fromkeys(re.findall(r"[^\W_]+", query.lower()))
        if not terms:
            return []
        expression = " OR ".join(f'"{term}"' for term in terms)
        # SQLite's best matches have the lowest bm25() values. Expose higher scores first.
        rows = self.db.execute(
            """
            SELECT rowid, -bm25(passages) AS score
            FROM passages WHERE passages MATCH ?
            ORDER BY score DESC, rowid
            LIMIT ?
            """,
            (expression, limit),
        )
        return [BM25Hit(self.documents[rowid - 1], score) for rowid, score in rows]
