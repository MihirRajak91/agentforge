"""Discover AgentForge's local MCP tools or call one over standard input/output."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from mcp import Client, MCPError, StdioServerParameters


def library_client() -> Client:
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.library_mcp"],
        cwd=Path(__file__).resolve().parents[1],
    )
    return Client(server, read_timeout_seconds=30)


async def run(name: str | None, arguments: dict, *, trace: bool = False) -> None:
    async with library_client() as client:
        tools = (await client.list_tools()).tools
        if trace:
            print("tools/list ->", ", ".join(t.name for t in tools), file=sys.stderr)
        if name is None:
            for tool in tools:
                print(f"{tool.name} — {tool.description}")
                print(json.dumps(tool.input_schema, indent=2))
            return
        if name not in {tool.name for tool in tools}:
            raise RuntimeError(
                "The library server did not advertise the requested tool."
            )
        if trace:
            print(f"tools/call -> {name} {json.dumps(arguments)}", file=sys.stderr)
        result = await client.call_tool(name, arguments)

    if result.is_error:
        raise RuntimeError(result.content[0].text)
    if result.structured_content is None:
        raise RuntimeError("Expected a structured tool result.")
    print(json.dumps(result.structured_content, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Show tool discovery and arguments on stderr",
    )
    commands = parser.add_subparsers(dest="name")
    search = commands.add_parser("search_library", help="Find passages by keyword")
    search.add_argument("query")
    search.add_argument("--limit", type=int, default=3)
    visitors = commands.add_parser(
        "minimum_visitors", help="Interpret an attendance count"
    )
    visitors.add_argument("count", type=int)
    visitors.add_argument("comparison", choices=["exact", "at_least", "greater_than"])
    args = vars(parser.parse_args())
    name = args.pop("name")
    trace = args.pop("trace")
    try:
        asyncio.run(run(name, args, trace=trace))
    except (MCPError, OSError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
