"""Run a temporary loopback API and print one live answer as it arrives."""

import argparse
import asyncio
import json
import socket
from time import perf_counter

import httpx
import uvicorn

from app.core.config import get_settings
from app.main import create_app


async def watch(url: str, prompt: str) -> None:
    event = None
    count = 0
    async with httpx.AsyncClient(
        timeout=get_settings().llm_timeout + 10, trust_env=False
    ) as http:
        start = perf_counter()
        async with http.stream("POST", url, json={"prompt": prompt}) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    data = json.loads(line[5:])
                    if event == "delta":
                        if not count:
                            print(
                                f"First text received after {perf_counter() - start:.2f}s"
                            )
                        count += 1
                        print(data["text"], end="", flush=True)
                    elif event in ("done", "error"):
                        print(f"\n{event} after {count} text chunks")
                        print(json.dumps(data, indent=2))
                        if event == "error":
                            raise RuntimeError(data["code"])
                        return
    raise RuntimeError("Connection ended without a terminal event")


async def main(prompt: str):
    config = uvicorn.Config(create_app(), log_level="warning", access_log=False)
    server = uvicorn.Server(config)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("API startup failed")
                await asyncio.sleep(0.02)
            await watch(f"http://127.0.0.1:{port}/llm/stream", prompt)
        finally:
            server.should_exit = True
            await task


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "prompt",
        nargs="?",
        default="Explain server-sent events in three short sentences.",
    )
    asyncio.run(main(parser.parse_args().prompt))
