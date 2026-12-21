from pathlib import Path

import pytest
from langchain_core.documents import Document

from app.rag.bm25 import BM25Index
from app.rag.ingestion import LocalTextLoader, split_document
from scripts.bm25_search import run


@pytest.fixture
def chunks():
    [doc] = LocalTextLoader(Path("docs/examples/library.md")).load()
    return split_document(doc)


def test_rare_term_ranks_the_return_policy_above_other_book_mentions(chunks):
    with BM25Index(chunks) as index:
        hits = index.search("book drop")
        assert index.search("BOOK, drop! book", limit=1) == hits[:1]
        assert index.search("borrowed computer") == []
        assert index.search("15")[0].document is chunks[0]
    assert len(hits) == 3
    assert hits[0].document is chunks[2]
    assert hits[0].score > hits[1].score >= hits[2].score > 0
    assert hits[0].document.metadata["line_start"] == 11
    assert hits[0].document.metadata["line_end"] == 13


def test_term_frequency_and_length_affect_ranking():
    docs = [
        Document(page_content=text)
        for text in ("desk next to reception", "desk", "desk desk")
    ]
    with BM25Index(docs) as index:
        hits = index.search("desk")
    assert [hit.document for hit in hits] == [docs[2], docs[1], docs[0]]


def test_equal_scores_keep_distinct_locations_in_input_order():
    docs = [
        Document(page_content="Shared text", metadata={"line_start": line})
        for line in (2, 4)
    ]
    with BM25Index(docs) as index:
        hits = index.search("shared")
    assert [hit.document for hit in hits] == docs


def test_operators_are_literal_words(chunks):
    with BM25Index(chunks) as index:
        assert index.search('"laptop" NOT (charger)*') == index.search("laptop charger")
        assert index.search("lap*") == []
        assert index.search("...") == []
        assert index.search("  ") == []
        with pytest.raises(ValueError, match="positive"):
            index.search("desk", limit=0)


def test_cli_uses_selected_file_and_reports_no_match(tmp_path, capsys):
    path = tmp_path / "custom.md"
    path.write_text("## Members\n\nCard number 1234.", encoding="utf-8")
    run("1234", path, 1)
    output = capsys.readouterr().out
    assert f"{path.as_posix()} lines 1-3" in output
    assert "Card number 1234." in output
    run("laptop", path, 1)
    assert "No matching terms." in capsys.readouterr().out
