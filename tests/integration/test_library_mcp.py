"""Exercise discovery and calls through a real local stdio subprocess."""

import json
from pathlib import Path

import pytest
from mcp import MCPError, types

from scripts.mcp_client import library_client


@pytest.mark.asyncio
async def test_discover_and_use_both_tools_over_stdio(monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(tmp_path)
    async with library_client() as client:
        tools = {item.name: item for item in (await client.list_tools()).tools}
        assert set(tools) == {"search_library", "minimum_visitors"}
        for tool in tools.values():
            assert tool.annotations.read_only_hint
            assert tool.annotations.open_world_hint is False
            assert tool.input_schema["additionalProperties"] is False
            assert tool.output_schema["type"] == "object"
        assert set(tools["search_library"].input_schema["properties"]) == {
            "query",
            "limit",
        }

        found = await client.call_tool(
            "search_library", {"query": "Sunday visitors", "limit": 1}
        )
        assert not found.is_error
        data = found.structured_content
        assert data == json.loads(found.content[0].text)
        assert data["source"] == "docs/examples/library.md"
        [passage] = data["passages"]
        lines = (root / data["source"]).read_text(encoding="utf-8").splitlines()
        assert passage["text"] == "\n".join(
            lines[passage["line_start"] - 1 : passage["line_end"]]
        )
        assert "Over 400 visitors" in passage["text"]

        with pytest.raises(MCPError) as exc:
            await client.call_tool("unknown_tool", {})
        assert exc.value.code == types.INVALID_PARAMS
        rejected = await client.call_tool(
            "search_library", {"query": "loan", "source": "other.md"}
        )
        assert rejected.is_error
        # Rejected calls leave this session usable.
        count = await client.call_tool(
            "minimum_visitors", {"count": 400, "comparison": "greater_than"}
        )
        assert not count.is_error
        assert count.structured_content == {"minimum": 401}
