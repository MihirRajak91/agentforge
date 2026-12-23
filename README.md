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

To compare one search with a second attempt, replay the [six-question benchmark](docs/ARCHITECTURE.md#comparing-retrieval-strategies) offline. This uses the saved results and requires no API key or running services.

```powershell
uv run python -m scripts.benchmark_rag --replay docs/examples/rag-benchmark.json
```

Explore [query transformation and reranking](docs/ARCHITECTURE.md#query-transformation-and-reranking-experiments) on local Python docstrings, including multi-query fusion, evidence review and context expansion.

## RAG evaluation

Use the [evaluation guide](docs/ARCHITECTURE.md#rag-evaluation) to replay retrieval, faithfulness, answer relevance, correctness and latency measurements. The [library answer key](docs/examples/library-golden.json) links each answerable question to a quote in the [sample report](docs/examples/library.md).

Start with the timing report. It reads saved JSON locally and requires no API key or running services.

```powershell
python -m scripts.benchmark_latency
```

In the [combined generation experiment](docs/REVISION.md#day-12-step-7), mean graph latency fell from 14.20 to 8.34 seconds across five completed pairs. Both paths missed the laptop return question. The sixth pair hit provider limits. The production graph still reviews evidence and drafts answers separately.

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
