"""Load a local text file and split it into traceable LangChain documents."""

from bisect import bisect_right
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
)

DEFAULT_SIZE = 320
DEFAULT_OVERLAP = 24


class LocalTextLoader(BaseLoader):
    def __init__(self, path: Path):
        self.path = path

    def lazy_load(self) -> Iterator[Document]:
        if self.path.suffix.lower() not in {".md", ".txt"}:
            raise ValueError("Choose a Markdown or plain text file")
        # Normalize line endings and an optional BOM before computing offsets.
        text = self.path.read_text(encoding="utf-8-sig")
        if not text.strip():
            raise ValueError("The document contains no text")
        yield Document(page_content=text, metadata={"source": self.path.as_posix()})


def _covers_source(text: str, chunks: list[Document]) -> bool:
    """Require forward progress and no missing non-whitespace characters."""
    previous_end = 0
    for chunk in chunks:
        start = chunk.metadata["start_index"]
        end = start + len(chunk.page_content)
        if start < 0 or end <= previous_end or text[previous_end:start].strip():
            return False
        if text[start:end] != chunk.page_content:
            return False
        previous_end = end
    return not text[previous_end:].strip()


def split_document(
    document: Document,
    *,
    strategy: Literal["fixed", "recursive"] = "recursive",
    chunk_size: int = DEFAULT_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Document]:
    """Offsets are zero-based, end-exclusive characters in the loaded text."""
    if not 0 <= overlap < chunk_size:
        raise ValueError("Require 0 <= overlap < chunk_size")
    options = {
        "chunk_size": chunk_size,
        "chunk_overlap": overlap,
        "strip_whitespace": strategy == "recursive",
        "add_start_index": True,
    }
    if strategy == "fixed":
        splitter = CharacterTextSplitter(separator="", **options)
    elif strategy == "recursive":
        splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n## ", "\n\n", "\n", " ", ""], **options
        )
    else:
        raise ValueError("Unknown chunking strategy")

    text = document.page_content
    chunks = [
        chunk
        for chunk in splitter.split_documents([document])
        if chunk.page_content.strip()
    ]
    if not _covers_source(text, chunks):
        # Repeated paragraphs can make LangChain match the previous occurrence.
        # Remove overlap to disambiguate offsets before accepting citations.
        if overlap:
            return split_document(
                document, strategy=strategy, chunk_size=chunk_size, overlap=0
            )
        raise ValueError("Cannot locate all chunks in source document")

    line_starts = [0] + [i + 1 for i, char in enumerate(text) if char == "\n"]
    for index, chunk in enumerate(chunks):
        start = chunk.metadata["start_index"]
        end = start + len(chunk.page_content)
        chunk.metadata.update(
            strategy=strategy,
            chunk_index=index,
            end_index=end,
            line_start=bisect_right(line_starts, start),
            line_end=bisect_right(line_starts, end - 1),
        )
    return chunks
