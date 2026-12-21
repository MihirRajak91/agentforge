"""Document ingestion and retrieval."""

from enum import StrEnum


class RetrievalMode(StrEnum):
    DENSE = "dense"
    HYBRID = "hybrid"
