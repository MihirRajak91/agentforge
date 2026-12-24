# AgentForge

[Move development to another machine](docs/TRANSFER.md)

An extensible AI task execution and agent orchestration platform built with Python.

**New to the project?** Start with the [developer handover](docs/HANDOVER.md) for local setup, a first request, the code map, and troubleshooting.

AgentForge streams interactive answers over `POST /llm/stream` and runs background summaries, structured extraction and attendance calculations through PostgreSQL, Redis and Celery. The simulator remains available for offline pipeline checks.

With local settings and a free OpenRouter key configured, run `uv run python -m scripts.stream_demo` for one live answer. See [streaming and background tasks](docs/ARCHITECTURE.md#interactive-streaming) for the API and offline tests.

For [local semantic search](docs/ARCHITECTURE.md#local-vector-search), start the separate pgvector service and index the example report. The embedding model downloads once. No OpenRouter key is needed for search.

```powershell
docker compose --profile rag up -d --wait vectors
uv run python -m scripts.vector_search --index docs/examples/library.md "How long can I borrow a laptop?"
```

With the library report indexed and a free OpenRouter key configured, run `uv run python -m scripts.ask --trace "How long can I borrow a laptop?"` for a [cited answer](docs/ARCHITECTURE.md#grounded-answers). Dense search is the default. Add `--retrieval hybrid` to combine BM25 and dense rankings. The graph can search twice. Each evidence review sends the original question, search history and up to three passages to OpenRouter. The drafting request includes the question and supporting passages.

Add `--thread` to [resume a local conversation](docs/ARCHITECTURE.md#local-conversation-checkpoints) across CLI processes. This opt-in library demo saves checkpoints under `~/.agentforge` and recognizes a small set of follow-ups such as “return it”.

```powershell
uv run --locked python -m scripts.ask --thread loans "How long can I borrow a laptop?"
uv run --locked python -m scripts.ask --thread loans --trace "Where do I return it?"
```

To [remember answer preferences across threads](docs/ARCHITECTURE.md#local-answer-preferences), explicitly save them under a local profile. Use the same `--user` on each question. Anyone using this OS account can select the profile.

```powershell
uv run --locked python -m scripts.preferences --user 42 --language nepali --length short
uv run --locked python -m scripts.ask --user 42 --thread loans "How long can I borrow a laptop?"
uv run --locked python -m scripts.ask --user 42 --thread rooms "How many minutes before an unclaimed reservation expires?"
```

Use `--language` or `--length` on `scripts.ask` for a single question. To [override a saved preference temporarily](docs/ARCHITECTURE.md#preference-precedence), run Redis and specify a TTL in seconds. You can preview the effective settings without calling a model.

```powershell
docker compose up -d --wait redis
uv run --locked python -m scripts.preferences --user 42 --language english --ttl 7200
uv run --locked python -m scripts.preferences --user 42 --effective
uv run --locked python -m scripts.ask --user 42 --language nepali "How long can I borrow a laptop?"
uv run --locked python -m scripts.preferences --user 42 --clear-temporary
```

To compare one search with a second attempt, replay the [six-question benchmark](docs/ARCHITECTURE.md#comparing-retrieval-strategies) offline. This uses the saved results and requires no API key or running services.

```powershell
uv run python -m scripts.benchmark_rag --replay docs/examples/rag-benchmark.json
```

Explore [query transformation and reranking](docs/ARCHITECTURE.md#query-transformation-and-reranking-experiments) on local Python docstrings, including multi-query fusion, evidence review and context expansion.

## Local MCP demo

The [MCP client](scripts/mcp_client.py) starts a read-only [library server](app/library_mcp.py) as a subprocess. Run these commands from the repository root to list the tools, find the attendance statement, and calculate the minimum implied by “Over 400 visitors”. After dependency setup the demo runs offline without Docker or API keys.

```powershell
uv run --locked python -m scripts.mcp_client
uv run --locked python -m scripts.mcp_client --trace search_library "Sunday visitors" --limit 1
uv run --locked python -m scripts.mcp_client --trace minimum_visitors 400 greater_than
```

The final command returns `{"minimum": 401}`. You choose the tool and supply its arguments. The [MCP walkthrough](docs/ARCHITECTURE.md#local-mcp-tools) explains the process boundary, schemas and error handling.

## RAG evaluation

Use the [evaluation guide](docs/ARCHITECTURE.md#rag-evaluation) to replay retrieval, faithfulness, answer relevance, correctness and latency measurements. The [library answer key](docs/examples/library-golden.json) links each answerable question to a quote in the [sample report](docs/examples/library.md).

Start with the timing report. It reads saved JSON locally and requires no API key or running services.

```powershell
python -m scripts.benchmark_latency
```

In the [combined generation experiment](docs/REVISION.md#day-12-step-7), mean graph latency fell from 14.06 to 8.96 seconds across six paired questions. Both paths answered three of four answerable questions correctly and abstained on both questions without evidence. Both declined to answer the laptop return question despite retrieving the policy. The production graph still reviews evidence and drafts answers separately.

## Overview

AgentForge aims to provide reliable infrastructure for executing AI workloads, ranging from individual LLM operations to complex, multi-step agentic workflows.

The project focuses on the engineering challenges surrounding production AI systems: scalability, reliability, concurrency, fault tolerance, persistence, and observability.

## Development Roadmap

### Phase 1 — Task Execution Engine
- Asynchronous REST API
- Background task processing
- PostgreSQL persistence
- Redis caching and rate limiting
- Retry mechanisms and idempotency
- Automated testing

### Phase 2 — Distributed Systems
- Distributed concurrency control
- Reliable task delivery
- Fault recovery
- Backpressure and horizontal scaling

### Phase 3 — Advanced AI Engineering
- Retrieval-augmented generation
- Stateful AI workflows
- LLM evaluation
- Cost and latency optimization
- Observability

### Phase 4 — Agent Orchestration
- Agent registration and execution
- Persistent workflow state
- MCP tool integrations
- Multi-tenancy
- Authentication and authorization

## Planned Technology Stack

Python, FastAPI, PostgreSQL, SQLAlchemy, Redis, Celery, HTTPX, Pytest, Docker, LangGraph, pgvector, and OpenTelemetry.

## Project Status

Currently under active development.

This project is being built in public, with architectural decisions, implementation challenges, performance benchmarks, and engineering lessons documented throughout development.

## License

MIT (if selected for the repository).
