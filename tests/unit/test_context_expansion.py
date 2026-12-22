import json
from pathlib import Path

import pytest
from langchain_core.documents import Document

from scripts.benchmark_context import report
from scripts.stdlib_search import ContextIndex, passages


def test_neighbors_respect_definition_and_merge_in_reading_order():
    def part(line, i):
        return Document(
            page_content=str(i),
            metadata={
                "source": "stdlib",
                "file": "sample.py",
                "symbol": "sample.read",
                "line": line,
                "part": i,
            },
        )

    parts = [part(10, i) for i in range(6)]
    other = part(30, 0)
    index = ContextIndex([*parts, other])
    seeds = [parts[3], other, parts[2]]
    assert index.expand(seeds, "top3") == seeds
    assert index.expand(seeds, "neighbors") == [*parts[1:5], other]
    assert index.expand([parts[0]], "neighbors") == parts[:2]
    assert index.expand([other], "neighbors") == [other]
    with pytest.raises(ValueError, match="Seed"):
        index.expand([part(99, 1)], "neighbors")


def test_parent_is_original_text_once_and_rejects_stale_index(tmp_path):
    text = " ".join(f"word{i}" for i in range(500))
    path = tmp_path / "example.py"
    path.write_text(f'"""{text}"""')
    docs = list(passages(tmp_path))
    assert len(docs) > 3
    index = ContextIndex(docs, root=tmp_path)
    [parent] = index.expand(docs[-2:], "parent")
    assert parent.page_content == "example\n" + text
    assert "part" not in parent.metadata
    path.write_text('"""changed"""')
    with pytest.raises(ValueError, match="differs"):
        ContextIndex(docs, root=tmp_path)


def test_replay_preserves_step_nine_seeds_and_recovers_copytree(capsys):
    root = Path("docs/examples")
    current = json.loads((root / "context-expansion.json").read_text())
    previous = json.loads((root / "evidence-review.json").read_text())
    for row, old in zip(current["rows"], previous["rows"], strict=True):
        assert row["question"] == old["question"]
        assert [s["chunk"] for s in row["top3"]["sources"]] == [
            p["chunk"] for p in old["passages"]
        ]
        assert row["top3"].get("found") == old.get("reference_found")
        if row["group"] != "answerable":
            assert "found" not in row["parent"]
    [case] = [
        r
        for r in current["rows"]
        if r["question"] == "What does shutil.copytree return?"
    ]
    assert not case["top3"]["found"]
    assert case["neighbors"]["found"] and case["parent"]["found"]
    report(current)
    assert "neighbors: 4/4" in capsys.readouterr().out
