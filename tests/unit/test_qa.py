import json

import pytest
from langchain_core.documents import Document
from pydantic import ValidationError

from app.core.exceptions import PermanentTaskError
from app.rag.qa import (
    NO_ANSWER,
    AnswerDraft,
    EvidenceReview,
    prompt_input,
    resolve_answer,
)
from app.rag.store import SearchHit


@pytest.fixture
def hits():
    return [
        SearchHit(
            document=Document(
                page_content="## Loans\n\nLaptop loans last seven days.\nReturn at the desk.",
                metadata={"source": "verified.md", "line_start": 11},
            ),
            similarity=0.99,
        )
    ]


def test_prompt_keeps_local_paths_out(hits):
    payload = json.loads(prompt_input("How long?", hits)["request"])
    assert payload == {
        "question": "How long?",
        "passages": [{"passage": 1, "text": hits[0].document.page_content}],
    }


@pytest.mark.parametrize("query", ["  ", "x" * 257, ["two", "queries"], 42])
def test_reject_invalid_query_suggestions(query):
    with pytest.raises(ValidationError):
        EvidenceReview(sufficient=False, evidence=[], suggested_query=query)


def test_resolve_multiline_quote(hits):
    quote = "Laptop loans last seven days.\nReturn at the desk."
    draft = AnswerDraft(answer="Seven days.", evidence=[{"passage": 1, "quote": quote}])
    assert resolve_answer(draft, hits)["citations"] == [
        {"source": "verified.md", "line_start": 13, "line_end": 14, "quote": quote}
    ]


@pytest.mark.parametrize("answer", ["", "The fee is $10."])
def test_no_evidence_withholds_answer_even_with_high_similarity(hits, answer):
    assert resolve_answer(AnswerDraft(answer=answer, evidence=[]), hits) == {
        "answered": False,
        "answer": NO_ANSWER,
        "citations": [],
    }


@pytest.mark.parametrize("passage,quote", [(2, "seven days"), (1, "fourteen days")])
def test_bad_citation_fails_closed(hits, passage, quote):
    draft = AnswerDraft(
        answer="Two weeks.", evidence=[{"passage": passage, "quote": quote}]
    )
    with pytest.raises(PermanentTaskError):
        resolve_answer(draft, hits)


@pytest.mark.parametrize(
    "extra", [{"source": "fake.md"}, {"passage": 0}, {"quote": " "}]
)
def test_forbid_bad_metadata(extra):
    with pytest.raises(ValidationError):
        AnswerDraft(
            answer="Seven days.",
            evidence=[{"passage": 1, "quote": "seven days", **extra}],
        )
