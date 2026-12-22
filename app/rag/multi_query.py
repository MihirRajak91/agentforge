"""Fuse hybrid results across query variants before scoring the original question."""

import asyncio

from app.rag.fusion import FusedHit, reciprocal_rank_fusion
from app.rag.hybrid import HybridRetriever
from app.rag.rerank import CrossEncoder


async def candidate_pool(
    retriever: HybridRetriever, question: str, rewrite: str, *, depth: int = 10
) -> list[FusedHit]:
    if not question.strip() or depth < 1:
        raise ValueError("Expected a question and positive depth")
    original = await retriever.search(question, candidates=depth, limit=depth)
    if not rewrite.strip() or rewrite.strip() == question.strip():
        return original
    focused = await retriever.search(rewrite, candidates=depth, limit=depth)
    return reciprocal_rank_fusion(original, focused)


async def search(
    retriever: HybridRetriever,
    encoder: CrossEncoder,
    question: str,
    rewrite: str,
    *,
    depth: int = 10,
    limit: int = 3,
) -> list[FusedHit]:
    if limit < 1:
        raise ValueError("Expected a positive limit")
    hits = await candidate_pool(retriever, question, rewrite, depth=depth)
    ordered = await asyncio.to_thread(encoder.rerank, question, hits)
    return ordered[:limit]
