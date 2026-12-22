import json

import pytest
from langchain_core.documents import Document

from scripts.golden_queries import GOLDEN, label_queries


def test_require_both_symbol_and_evidence_and_keep_overlapping_matches():
    case = json.loads(GOLDEN.read_text(encoding="utf-8"))[0]
    docs = [
        Document(page_content=text, metadata={"chunk_index": i, "symbol": symbol})
        for i, (symbol, text) in enumerate(
            [
                ("other", case["evidence"]),
                (case["symbol"], "unrelated detail"),
                (case["symbol"], case["evidence"]),
                (case["symbol"], case["evidence"] + " more"),
            ]
        )
    ]
    assert label_queries([case], docs) == {case["id"]: {2, 3}}
    with pytest.raises(ValueError, match="Missing reference"):
        label_queries([case], docs[:2])


def test_abstention_is_distinct_from_missing_evidence():
    cases = json.loads(GOLDEN.read_text(encoding="utf-8"))
    negative = [c for c in cases if c["answer"] is None]
    assert label_queries(negative, []) == {"private-path": None, "outside-domain": None}
    with pytest.raises(ValueError, match="duplicate"):
        label_queries(negative + negative, [])
    with pytest.raises(ValueError, match="Invalid abstention"):
        label_queries([{**negative[0], "evidence": "unrelated"}], [])
