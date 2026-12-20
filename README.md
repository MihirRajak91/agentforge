# AgentForge

An extensible AI task execution and agent orchestration platform built with Python.

**New to the project?** Start with the [developer handover](docs/HANDOVER.md) for local setup, a first request, the code map, and troubleshooting.

The current backend runs tasks through PostgreSQL, Redis, and Celery. The processor simulates work for ten seconds and echoes its input. The AI features below are planned.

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
