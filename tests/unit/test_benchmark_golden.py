import json
from unittest.mock import AsyncMock, Mock, call

import pytest
from langchain_core.documents import Document

from app.rag.fusion import FusedHit
from scripts.benchmark_golden import first_rank, measure, report
from scripts.golden_queries import GOLDEN


def test_first_occurrence_of_any_evidence_chunk():
    passages = [{"chunk": i} for i in (3, 7, 5)]
    assert first_rank(passages, [5, 7]) == 2
    assert first_rank(passages, [8]) is None


@pytest.mark.asyncio
async def test_same_pool_no_label_leakage_and_separate_abstentions(capsys):
    cases = json.loads(GOLDEN.read_text(encoding="utf-8"))
    cases = cases[:2] + cases[-2:]
    docs = [
        Document(
            page_content=case["evidence"],
            metadata={"symbol": case["symbol"], "chunk_index": i},
        )
        for i, case in enumerate(cases[:2])
    ]
    other = Document(
        page_content="irrelevant", metadata={"symbol": "other", "chunk_index": 2}
    )
    pool = [FusedHit(other, 0.1), FusedHit(docs[0], 0.05)]
    retriever = AsyncMock()
    retriever.index.documents = [*docs, other]
    retriever.search.side_effect = [pool, [], pool, pool]
    encoder = Mock()
    encoder.score.side_effect = [[-1, 2], [0, 0], [1, -2]]

    data = await measure(retriever, encoder, cases)
    assert retriever.search.await_args_list == [
        call(c["question"], candidates=10, limit=10) for c in cases
    ]
    assert encoder.score.call_args_list == [
        call(c["question"], [other.page_content, docs[0].page_content])
        for c in (cases[0], cases[2], cases[3])
    ]
    report(json.loads(json.dumps(data)))
    output = capsys.readouterr().out
    # The missing answerable case contributes zero to both means.
    assert "Hit@1 0/2 | Hit@3 1/2 | Hit@10 1/2 | MRR@10 0.2500" in output
    assert "Hit@1 1/2 | Hit@3 1/2 | Hit@10 1/2 | MRR@10 0.5000" in output
    assert "correct abstentions 1/2 | refusals on answerable questions 1/2" in output
