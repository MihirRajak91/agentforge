"""Combine ranked retrieval results using reciprocal rank fusion."""

from collections.abc import Iterable
from dataclasses import dataclass

from langchain_core.documents import Document

from app.rag.bm25 import BM25Hit
from app.rag.store import SearchHit

DEFAULT_RRF_K = 60


def chunk_key(doc: Document) -> tuple[str, int]:
    return doc.metadata["source"], doc.metadata["chunk_index"]


@dataclass(frozen=True)
class FusedHit:
    document: Document
    score: float


def reciprocal_rank_fusion(
    *rankings: Iterable[BM25Hit | SearchHit | FusedHit], k: int = DEFAULT_RRF_K
) -> list[FusedHit]:
    """Each list contributes 1/(k + rank) once per chunk, starting at rank 1."""
    if k < 0:
        raise ValueError("RRF k must be nonnegative")

    documents = {}
    scores = {}
    for ranking in rankings:
        seen = set()
        for rank, hit in enumerate(ranking, 1):
            key = chunk_key(hit.document)
            if key in documents and documents[key] != hit.document:
                raise ValueError(f"Conflicting versions of chunk {key}")
            if key in seen:
                continue
            seen.add(key)
            documents[key] = hit.document
            scores[key] = scores.get(key, 0.0) + 1 / (k + rank)

    # A missing rank adds nothing. Resolve ties independently of retriever order.
    ordered = sorted(scores, key=lambda key: (-scores[key], key))
    return [FusedHit(documents[key], scores[key]) for key in ordered]
