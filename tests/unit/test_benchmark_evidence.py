from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.documents import Document

from app.core.exceptions import RetryableTaskError
from app.rag.fusion import FusedHit
from app.rag.qa import Evidence, EvidenceReview
from scripts.benchmark_evidence import PROBES, pending_cases, retrieve_cases, review
from scripts.stdlib_search import SOURCE


def hit(i):
    return FusedHit(
        Document(
            page_content=f"passage {i}", metadata={"chunk_index": i, "symbol": str(i)}
        ),
        0.1,
    )


@pytest.mark.asyncio
async def test_same_three_passages_for_both_checks():
    retriever = AsyncMock()
    retriever.index.documents = list(range(4))
    retriever.search.return_value = [hit(i) for i in range(4)]
    encoder = Mock()
    encoder.score.return_value = [-1, 0, -3, -2]
    _, cases = await retrieve_cases(retriever, encoder)
    assert len(cases) == sum(map(len, PROBES.values()))
    for row, hits in cases:
        assert not row["local"]
        assert [p["chunk"] for p in row["passages"]] == [1, 0, 3]
        assert hits == [hit(1), hit(0), hit(3)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sufficient", "quote", "expected"),
    [
        (True, "passage 1", True),
        (True, "wrong", None),
        (False, None, False),
        (True, None, False),
    ],
)
async def test_validate_quotes_before_allowing_generation(sufficient, quote, expected):
    library = AsyncMock()
    decision = EvidenceReview(
        sufficient=sufficient,
        evidence=[Evidence(passage=1, quote=quote)] if quote else [],
        suggested_query=None,
    )
    library._evaluate_evidence.return_value = (decision, {})
    row = {"question": "query"}
    await review(library, row, [hit(1)])
    assert row["review"] is expected
    library._evaluate_evidence.assert_awaited_once_with("query", [hit(1)], ["query"])


@pytest.mark.asyncio
async def test_provider_failure_is_not_a_rejection():
    library = AsyncMock()
    library._evaluate_evidence.side_effect = RetryableTaskError("timeout")
    row = {"question": "query"}
    await review(library, row, [hit(1)])
    assert row["review"] is None and row["error"] == "timeout"


def test_retry_only_errors_and_preserve_history():
    rows = [{"question": q, "group": "missing", "passages": []} for q in ("a", "b")]
    previous = {
        "source": SOURCE,
        "live": True,
        "rows": [
            {**rows[0], "review": False},
            {**rows[1], "review": None, "error": "timeout"},
        ],
    }
    pending = pending_cases([(r, []) for r in rows], previous)
    assert pending == [(rows[1], [])]
    assert rows[0]["review"] is False
    assert rows[1]["prior_errors"] == [{"error": "timeout", "usage": None}]
    rows[1]["question"] = "changed"
    with pytest.raises(ValueError, match="changed"):
        pending_cases([(r, []) for r in rows], previous)
