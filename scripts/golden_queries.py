"""Validate the starter golden set against the installed Python docstring index."""

import asyncio
import json
from pathlib import Path

from app.core.config import get_settings
from app.rag.store import VectorStore, vector_engine
from scripts.stdlib_search import SCHEMA, SOURCE

GOLDEN = Path(__file__).resolve().parents[1] / "docs/examples/golden-queries.json"


def label_queries(cases, documents):
    """Resolve evidence to current chunk IDs. None means expected abstention."""
    labels = {}
    questions = set()
    for case in cases:
        key = case["id"]
        question = case["question"].strip().casefold()
        if not key or not question or key in labels or question in questions:
            raise ValueError(f"Missing or duplicate ID or question: {key}")
        questions.add(question)
        if case["answer"] is None:
            if not case.get("reason") or "symbol" in case or "evidence" in case:
                raise ValueError(f"Invalid abstention label: {key}")
            labels[key] = None
            continue
        if not case["answer"].strip() or not case["evidence"].strip():
            raise ValueError(f"Missing answer or evidence: {key}")
        matches = {
            d.metadata["chunk_index"]
            for d in documents
            if d.metadata["symbol"] == case["symbol"]
            and case["evidence"] in d.page_content
        }
        if not matches:
            raise ValueError(f"Missing reference evidence for {key} in {SOURCE}")
        labels[key] = matches
    return labels


async def main():
    cases = json.loads(GOLDEN.read_text(encoding="utf-8"))
    engine = vector_engine(get_settings().database_url)
    try:
        store = VectorStore(
            engine.execution_options(schema_translate_map={None: SCHEMA})
        )
        documents = await store.source_documents(SOURCE)
    finally:
        await engine.dispose()
    print(f"{SOURCE} | {len(documents)} chunks")
    for key, ids in label_queries(cases, documents).items():
        print(key, sorted(ids) if ids else "expected abstention")


if __name__ == "__main__":
    asyncio.run(main())
