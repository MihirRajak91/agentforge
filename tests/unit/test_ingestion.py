from pathlib import Path

import pytest
from langchain_core.documents import Document

from app.rag.ingestion import LocalTextLoader, split_document


def test_sample_preserves_sunday_attendance_in_one_recursive_chunk():
    path = Path("docs/examples/library.md")
    [doc] = LocalTextLoader(path).load()
    fixed = split_document(doc, strategy="fixed")
    recursive = split_document(doc)
    fact = "Over 400 visitors used the new hours, mostly students."
    assert not any(fact in chunk.page_content for chunk in fixed)
    [sunday] = [chunk for chunk in recursive if fact in chunk.page_content]
    assert sunday.page_content.startswith("## Sunday opening hours")
    assert sunday.metadata["source"] == path.as_posix()
    assert (sunday.metadata["line_start"], sunday.metadata["line_end"]) == (7, 9)
    assert recursive == split_document(doc)


@pytest.mark.parametrize("strategy", ["fixed", "recursive"])
def test_unicode_source_spans_and_coverage(tmp_path, strategy):
    path = tmp_path / "notes.txt"
    text = "पहिलो लाइन\n\nA second line\n\n" + "x" * 50 + "\nEnd 🌏"
    path.write_bytes(text.replace("\n", "\r\n").encode("utf-8-sig"))
    [doc] = LocalTextLoader(path).load()
    assert doc.page_content == text
    doc.metadata["collection"] = "notes"
    chunks = split_document(doc, strategy=strategy, chunk_size=12, overlap=3)
    covered = set()
    for index, chunk in enumerate(chunks):
        meta = chunk.metadata
        start, end = meta["start_index"], meta["end_index"]
        assert 0 <= start < end <= len(text)
        assert len(chunk.page_content) <= 12
        assert text[start:end] == chunk.page_content
        assert meta["source"] == path.as_posix()
        assert meta["collection"] == "notes"
        assert meta["strategy"] == strategy
        assert meta["chunk_index"] == index
        assert meta["line_start"] == 1 + text.count("\n", 0, start)
        assert meta["line_end"] == 1 + text.count("\n", 0, end - 1)
        covered.update(range(start, end))
    assert all(i in covered for i, c in enumerate(text) if not c.isspace())
    assert "chunk_index" not in doc.metadata


def test_repeated_paragraphs_keep_distinct_locations():
    doc = Document(page_content="a\n\n" * 6)
    # Three characters fit one paragraph. Four would fit the first two letters.
    chunks = split_document(doc, chunk_size=3, overlap=2)
    assert [chunk.metadata["start_index"] for chunk in chunks] == [0, 3, 6, 9, 12, 15]


def test_fixed_overlap_and_last_chunk():
    chunks = split_document(
        Document(page_content="abcdefghij"), strategy="fixed", chunk_size=5, overlap=2
    )
    assert [chunk.page_content for chunk in chunks] == ["abcde", "defgh", "ghij"]


@pytest.mark.parametrize("size,overlap", [(0, 0), (4, -1), (4, 4), (4, 5)])
def test_invalid_chunk_settings(size, overlap):
    with pytest.raises(ValueError, match="overlap"):
        split_document(Document(page_content="Text"), chunk_size=size, overlap=overlap)


@pytest.mark.parametrize(
    "filename,content", [("blank.md", "\n  "), ("unsupported.pdf", "sample")]
)
def test_invalid_document(tmp_path, filename, content):
    path = tmp_path / filename
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        LocalTextLoader(path).load()
