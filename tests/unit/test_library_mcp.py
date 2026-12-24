import json

import pytest
from mcp import Client

from app import library_mcp
from scripts import mcp_client

pytestmark = pytest.mark.asyncio


async def test_client_keeps_trace_separate_from_json(monkeypatch, capsys):
    monkeypatch.setattr(
        mcp_client, "library_client", lambda: Client(library_mcp.server)
    )
    await mcp_client.run(
        "minimum_visitors", {"count": 400, "comparison": "greater_than"}, trace=True
    )
    output = capsys.readouterr()
    assert json.loads(output.out) == {"minimum": 401}
    assert "tools/list -> search_library, minimum_visitors" in output.err
    assert "tools/call -> minimum_visitors" in output.err
    with pytest.raises(RuntimeError, match="Invalid arguments"):
        await mcp_client.run("search_library", {"query": "  "})


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("search_library", {"query": "  "}),
        ("search_library", {"query": "x" * 257}),
        ("search_library", {"query": "loan", "limit": 0}),
        ("search_library", {"query": "loan", "limit": 4}),
        ("search_library", {"query": "loan", "limit": True}),
        ("search_library", {"query": "loan", "user_id": "someone"}),
        ("minimum_visitors", {"count": -1, "comparison": "exact"}),
        ("minimum_visitors", {"count": "400", "comparison": "exact"}),
        ("minimum_visitors", {"count": 400, "comparison": "about"}),
    ],
)
async def test_invalid_arguments_return_tool_error(name, arguments):
    async with Client(library_mcp.server) as client:
        result = await client.call_tool(name, arguments)
    assert result.is_error
    assert result.structured_content is None
    assert "Invalid arguments" in result.content[0].text


async def test_no_matches_is_a_successful_search():
    async with Client(library_mcp.server) as client:
        result = await client.call_tool("search_library", {"query": "quasars"})
    assert not result.is_error
    assert result.structured_content["passages"] == []


async def test_missing_report_does_not_disclose_local_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(library_mcp, "REPORT", tmp_path / "absent.md")
    async with Client(library_mcp.server) as client:
        result = await client.call_tool("search_library", {"query": "loan"})
    assert result.is_error
    assert "absent.md" not in result.content[0].text


@pytest.mark.parametrize(
    ("comparison", "expected"),
    [("exact", 400), ("at_least", 400), ("greater_than", 401)],
)
async def test_attendance_boundaries(comparison, expected):
    async with Client(library_mcp.server) as client:
        result = await client.call_tool(
            "minimum_visitors", {"count": 400, "comparison": comparison}
        )
    assert result.structured_content == {"minimum": expected}
