# Move development to another machine

Install Git, uv and Docker with Compose v2. Start Docker using Linux containers. Use fresh Docker volumes with ports 5432, 5433 and 6379 free. Leave Compose settings at their defaults.

Extract the private ZIP into an empty directory. Keep agentforge and agentforge-data side by side. Copy the original hidden .env separately over a secure channel into agentforge alongside pyproject.toml. Keep the original local database names and credentials. Clear conflicting shell variables.

Open a terminal in agentforge and run once.

    uv sync --locked --extra rerank
    uv run --locked --extra rerank python scripts/transfer.py restore
    uv run --locked --extra rerank pytest tests/unit -q
    git status -sb

Restore starts all three services, loads the main, test and vector databases and Redis, then applies migrations. Use only your own trusted archive. If interrupted, inspect the new volumes before retrying. For later starts use docker compose --profile rag up -d --wait.

Continue with [starting the API, worker and Beat](HANDOVER.md#2-start-three-processes). Stop the old processes before switching. Check http://127.0.0.1:8000/health/ready and sign into Git before pushing. Models download again on first use. See [the docstring experiments](ARCHITECTURE.md#query-transformation-and-reranking-experiments) for rebuilding a platform-specific index. Run the library comparison with

    uv run --extra rerank python -m scripts.compare_reranking

If Torch wheels are unavailable on your platform, omit --extra rerank for core development.

## Refresh the archive on the old machine

Stop API traffic, Beat and workers after draining tasks. Leave Docker services running. Database snapshots are taken sequentially. Move earlier agentforge-data and agentforge-transfer.zip out of the parent directory first. From the agentforge repository root run

    uv run --locked --extra rerank python scripts/transfer.py snapshot

The ZIP in the parent directory includes Git history and local configuration, working files including uncommitted changes, learning notes and database contents. Use encrypted transport. Transfer .env separately. Keep the old machine intact until verified.
