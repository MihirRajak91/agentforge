import pytest
from langchain_core.documents import Document

from app.rag.fusion import FusedHit
from app.rag.rerank import CrossEncoder


class StubEncoder(CrossEncoder):
    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def score(self, question, passages):
        self.calls.append((question, passages))
        return self.scores


def test_promotes_fourth_hit_and_preserves_rrf_order_on_ties():
    hits = [FusedHit(Document(page_content=str(i)), 1 / i) for i in range(1, 5)]
    encoder = StubEncoder([-2, 1, 1, 3])
    ordered = encoder.rerank("loan duration", hits)
    assert encoder.calls == [("loan duration", ["1", "2", "3", "4"])]
    assert ordered == [hits[3], hits[1], hits[2], hits[0]]
    assert ordered[0].score == 0.25


@pytest.mark.parametrize("scores", [[], [1, 2], [float("nan")], [float("inf")]])
def test_rejects_invalid_scores(scores):
    with pytest.raises(ValueError, match="finite"):
        StubEncoder(scores).rerank("loan", [FusedHit(Document(page_content="x"), 1)])


def test_empty_input_skips_scoring():
    encoder = StubEncoder([])
    assert encoder.rerank("loan", []) == []
    with pytest.raises(ValueError, match="nonempty"):
        encoder.rerank(" ", [])
    assert not encoder.calls
