import pytest
from langchain_core.documents import Document

from app.rag.bm25 import BM25Hit
from app.rag.fusion import reciprocal_rank_fusion
from app.rag.store import SearchHit


def chunk(index, source="library.md"):
    return Document(
        page_content="Same text", metadata={"source": source, "chunk_index": index}
    )


def test_book_drop_uses_rank_positions_and_retains_dense_only_result():
    rooms, sunday, equipment, club = [chunk(i) for i in range(4)]
    lexical = [BM25Hit(equipment, 0.85), BM25Hit(rooms, 1e-6), BM25Hit(club, 9e-7)]
    dense = [
        SearchHit(club, 0.2936),
        SearchHit(equipment.model_copy(), 0.2884),
        SearchHit(rooms, 0.2622),
        SearchHit(sunday, 0.0747),
    ]
    hits = reciprocal_rank_fusion(lexical, dense)
    assert [hit.document for hit in hits] == [equipment, club, rooms, sunday]
    assert [hit.score for hit in hits] == pytest.approx(
        [
            1 / 61 + 1 / 62,
            1 / 63 + 1 / 61,
            1 / 62 + 1 / 63,
            1 / 64,
        ]
    )
    scaled = [BM25Hit(hit.document, 1000 * hit.score) for hit in lexical]
    assert reciprocal_rank_fusion(scaled, dense) == hits


def test_equal_scores_break_ties_by_source_then_chunk_index():
    a, b, c = chunk(0, "a"), chunk(1, "a"), chunk(0, "b")
    first = [BM25Hit(c, 1), BM25Hit(b, 0.1)]
    second = [SearchHit(a, 0.8), SearchHit(b, 0.2)]
    hits = reciprocal_rank_fusion(first, second)
    assert [hit.document for hit in hits] == [b, a, c]
    assert reciprocal_rank_fusion(second, first) == hits


def test_duplicate_within_one_list_only_contributes_its_first_rank():
    hit = BM25Hit(chunk(0), 0.2)
    [result] = reciprocal_rank_fusion([hit, hit], [], k=0)
    assert result.score == 1
    assert reciprocal_rank_fusion([], []) == []


def test_conflicting_source_versions_are_rejected():
    first = chunk(0)
    updated = first.model_copy(update={"page_content": "Changed"})
    with pytest.raises(ValueError, match="Conflicting versions"):
        reciprocal_rank_fusion([BM25Hit(first, 1)], [SearchHit(updated, 0.9)])


def test_negative_smoothing_is_invalid():
    with pytest.raises(ValueError, match="nonnegative"):
        reciprocal_rank_fusion([], k=-1)
