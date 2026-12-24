"""Read-only MCP tools for the bundled library report, served over stdio."""

import asyncio
import sqlite3
from pathlib import Path

from mcp import MCPError, stdio_server, types
from mcp.server import Server
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.llm.extraction import VisitorCount
from app.llm.tools import minimum_visitors
from app.rag.bm25 import BM25Index
from app.rag.ingestion import LocalTextLoader, split_document

REPORT = Path("docs/examples/library.md")
READ_ONLY = types.ToolAnnotations(
    readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
)


class SearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: str = Field(min_length=1, max_length=256, pattern=r"\S")
    limit: int = Field(default=3, ge=1, le=3)


class Passage(BaseModel):
    line_start: int
    line_end: int
    text: str


class SearchResult(BaseModel):
    source: str
    passages: list[Passage]


class AttendanceResult(BaseModel):
    minimum: int


TOOLS = [
    types.Tool(
        name="search_library",
        description="Rank passages from the bundled library report by keyword match. Returns source lines and text.",
        inputSchema=SearchInput.model_json_schema(),
        outputSchema=SearchResult.model_json_schema(),
        annotations=READ_ONLY,
    ),
    types.Tool(
        name="minimum_visitors",
        description="Calculate the smallest possible attendance from a count and its comparison.",
        inputSchema=VisitorCount.model_json_schema(),
        outputSchema=AttendanceResult.model_json_schema(),
        annotations=READ_ONLY,
    ),
]


def search_library(request: SearchInput) -> SearchResult:
    # The server selects the source. Never interpret query text as a path.
    [document] = LocalTextLoader(Path(__file__).resolve().parents[1] / REPORT).load()
    with BM25Index(split_document(document)) as index:
        hits = index.search(request.query, limit=request.limit)
    return SearchResult(
        source=REPORT.as_posix(),
        passages=[
            Passage(
                line_start=hit.document.metadata["line_start"],
                line_end=hit.document.metadata["line_end"],
                text=hit.document.page_content,
            )
            for hit in hits
        ],
    )


async def list_tools(ctx, params) -> types.ListToolsResult:
    return types.ListToolsResult(tools=TOOLS)


def tool_error(message: str) -> types.CallToolResult:
    return types.CallToolResult(
        isError=True, content=[types.TextContent(type="text", text=message)]
    )


async def call_tool(ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
    args = params.arguments or {}
    try:
        if params.name == "search_library":
            request = SearchInput.model_validate(args)
            result = await asyncio.to_thread(search_library, request)
        elif params.name == "minimum_visitors":
            visitors = VisitorCount.model_validate(args)
            result = AttendanceResult(minimum=minimum_visitors(visitors))
        else:
            raise MCPError(types.INVALID_PARAMS, "Unknown library tool")
    except ValidationError as exc:
        problem = exc.errors(include_input=False)[0]
        return tool_error(f"Invalid arguments. {problem['msg']}")
    except OSError, sqlite3.Error, ValueError:
        return tool_error("The library report could not be searched.")
    return types.CallToolResult(
        structuredContent=result.model_dump(),
        content=[types.TextContent(type="text", text=result.model_dump_json())],
    )


server = Server("agentforge-library", on_list_tools=list_tools, on_call_tool=call_tool)


async def main() -> None:
    # stdout belongs to MCP. The client owns the human-readable output.
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
