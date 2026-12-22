from unittest.mock import AsyncMock

import pytest

from scripts.stdlib_search import compare, passages


def test_extracts_docstrings_without_importing_or_including_dependencies(tmp_path):
    package = tmp_path / "example"
    package.mkdir()
    (package / "__init__.py").write_text(
        '"""Module."""\nraise RuntimeError()\nclass Stream:\n'
        '    async def read(self):\n        """Read \\x00 bytes."""\n'
    )
    third_party = tmp_path / "site-packages"
    third_party.mkdir()
    (third_party / "other.py").write_text('"""Excluded."""')
    module, method = passages(tmp_path)
    assert module.metadata["symbol"] == "example"
    assert method.metadata["symbol"] == "example.Stream.read"
    assert method.metadata["line"] == 5
    assert method.metadata["file"] == "example/__init__.py"
    assert method.page_content.endswith(r"Read \x00 bytes.")


def test_long_docstrings_keep_symbol_and_unique_indexes(tmp_path):
    (tmp_path / "sample.py").write_text('"""' + "Hello world. " * 140 + '"""')
    docs = list(passages(tmp_path))
    assert len(docs) > 1
    for i, doc in enumerate(docs):
        assert doc.metadata["chunk_index"] == doc.metadata["part"] == i
        assert doc.page_content.startswith("sample\n")


@pytest.mark.asyncio
async def test_three_constraints_collapse_to_one_query(capsys):
    retriever = AsyncMock()
    retriever.search.return_value = []
    await compare(retriever)
    queries = [call.args[0] for call in retriever.search.await_args_list]
    assert len(set(queries[::2])) == 3
    assert queries[1::2] == ["How do I open a compressed file in text mode?"] * 3
    assert capsys.readouterr().out.count("rank absent") == 6
