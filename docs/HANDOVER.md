# AgentForge developer handover

AgentForge accepts a task over HTTP, stores it in PostgreSQL, and runs it in a background worker. A client checks the task ID for progress and results. The current [processor](../app/services/execution.py) sleeps for ten seconds and returns the input. Even a task named `summarization` produces an echo. No model credentials are needed.

[Run locally](#run-locally) · [Try one task](#try-one-task) · [Trace the code](#trace-the-code) · [Failure handling](#failure-handling) · [Tests](#tests) · [Troubleshooting](#troubleshooting) · [Where to extend it](#where-to-extend-it)

## Run locally

Use a terminal at the repository root. These examples use PowerShell, uv, Docker Compose, and the Python version declared in [pyproject.toml](../pyproject.toml) (3.15 or newer). Docker runs PostgreSQL 16 and Redis 7. Run the API, worker, and scheduler separately on the host.

### 1. Prepare the environment

```powershell
uv sync --locked
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Edit `.env` before starting PostgreSQL. Replace the example password with a local password safe to embed in a URL. Keep the default database names for the commands below. Keep secrets out of Git. Existing PostgreSQL volumes retain their original credentials.

```powershell
docker compose up -d --wait
docker compose ps
uv run alembic upgrade head
uv run alembic current
uv run alembic check
```

Expect both containers to be healthy, the revision to show `(head)`, and no pending schema operations. [Alembic](../migrations/env.py) reads `DATABASE_URL`. Check the target before upgrading an existing installation.

### 2. Start three processes

Run each command in a separate terminal from the same directory. Start only one Beat scheduler per broker and schedule.

**API**

```powershell
uv run uvicorn app.main:app --reload
```

**Celery worker** (single process for local development)

```powershell
uv run celery -A app.infrastructure.celery_app:celery_app worker --pool=solo --concurrency=1 --loglevel=INFO
```

**Celery Beat** (periodic scheduler)

```powershell
uv run celery -A app.infrastructure.celery_app:celery_app beat --loglevel=INFO --schedule .venv/agentforge-beat
```

Beat queues publication every 5 seconds and recovery every 30 seconds. Workers run both jobs. **Without Beat, a new task can stay pending even when the API, worker, Redis, and PostgreSQL are healthy.** Use the worker logs to confirm that `agentforge.publish_outbox` is received.

To stop locally, interrupt Beat first, let active work finish, then stop the worker and API with Ctrl+C. Use `docker compose stop` to leave the data volumes intact.

## Try one task

Open [interactive API docs](http://127.0.0.1:8000/docs) or run the following in another terminal.

```powershell
$api = "http://127.0.0.1:8000"
Invoke-RestMethod "$api/health/ready"
$body = @{ type = "summarization"; input = @{ text = "Hello AgentForge" } } | ConvertTo-Json
$task = Invoke-RestMethod -Method Post -Uri "$api/tasks" -ContentType "application/json" -Body $body
$task.id
for ($i = 0; $i -lt 30; $i++) {
    $state = Invoke-RestMethod "$api/tasks/$($task.id)"
    $state.status
    if ($state.status -in "completed", "failed", "cancelled") { break }
    Start-Sleep -Seconds 2
}
$state | ConvertTo-Json -Depth 6
```

Look for `completed` and `result.processed_input.text` equal to `Hello AgentForge`. Polling may miss intermediate states. A repeated POST creates a new task with a new ID.

| Endpoint | Contract |
| --- | --- |
| `GET /health/live` | Returns `alive` if the API responds. |
| `GET /health/ready` | Runs a database query and a Redis ping. Returns 503 on dependency failure. Does not check Beat, worker availability, or queue progress. |
| `POST /tasks` | Returns 202 after database commit. Requires `type` (1–50 characters) and an `input` object. Optional `config` defaults to an empty object. Extra fields return 422. |
| `GET /tasks/{id}` | Returns the stored task, 404 for an unknown UUID, or 422 for an invalid UUID. |
| `GET /tasks?status=pending&limit=10&offset=0` | Newest first. Status is optional. Limit is 1–100 and offset starts at zero. |
| `POST /tasks/{id}/cancel` | Cancels pending, running, or retrying work. Repeated cancellation returns 200. Completed or failed tasks return 409, missing tasks return 404. |

## Trace the code

Follow one task ID through the system. PostgreSQL stores the task and result. Redis carries Celery messages. An **outbox event** is a database row recording a request that still needs to reach the broker.

```mermaid
flowchart LR
    Client -->|POST /tasks| API[FastAPI]
    API -->|one commit| DB[(PostgreSQL)]
    Beat[Celery Beat] -->|periodic jobs| Redis[(Redis)]
    Redis -->|publish job| Publisher[Publisher]
    Publisher -->|claim and finalize| DB
    Publisher -->|execute message| Redis
    Redis -->|task ID| Worker[Execution worker]
    Worker -->|claim, heartbeat, result or retry| DB
    Redis -->|recovery job| Recovery[Recovery service]
    Recovery -->|expired leases| DB
    API -->|read task for GET| DB
```

The diagram separates jobs by responsibility. The local worker runs all three kinds of job on the same queue.

| Step | Open these files | What to follow |
| --- | --- | --- |
| 1. Start the API | [main](../app/main.py), [lifespan](../app/core/lifespan.py), [dependencies](../app/api/dependencies.py) | Startup creates the engine, session factory and Redis client. Each request receives its own database session. |
| 2. Accept input | [routes](../app/api/routers/tasks.py), [schemas](../app/schemas/task.py), [TaskService](../app/services/task.py) | `create_task()` flushes the task to obtain its UUID, then inserts `TASK_EXECUTION_REQUESTED` with that ID. Both writes commit together. |
| 3. Dispatch | [Beat schedule](../app/infrastructure/celery_app.py), [Celery entry points](../app/workers/tasks.py) | `publish_outbox_worker` bridges synchronous Celery and asyncio. `publish_execution` sends the task ID with Celery publication retries disabled. |
| 4. Publish | [publisher](../app/services/publisher.py), [outbox repository](../app/repositories/outbox.py) | Claim one due event, commit, send in a thread, then finalize in a new transaction. Each invocation tries up to 100 events sequentially. |
| 5. Execute | [execution](../app/services/execution.py), [heartbeat](../app/services/heartbeat.py) | `execute()` claims an eligible task, runs `process()` alongside a heartbeat, and conditionally saves the outcome. |
| 6. Recover | [recovery](../app/services/recovery.py), [task repository](../app/repositories/task.py) | Lock expired running tasks, clear ownership, then schedule retries or mark exhausted tasks failed. |

### Two records, two independent leases

| | [Task](../app/models/task.py) | [OutboxEvent](../app/models/outbox.py) |
| --- | --- | --- |
| Identity | Stable task UUID across retries | New event UUID for each execution request. `payload.task_id` links to the task as a string. |
| Ownership | `worker_id` and `execution_token` | `publisher_id` and `publication_token` |
| Timing | `next_retry_at` controls eligibility to execute | `available_at` controls eligibility to publish |
| Lease | Renewed by heartbeat. Expired work is recovered periodically. | Fixed 30 seconds per claim. The next publisher can reclaim an expired event. |
| Counter | `retry_count` counts scheduled execution retries | `attempt_count` increments for every publication claim |
| Completion | `status`, `result`, `error`, `completed_at` | `published_at` records successful dispatch. Execution may still be pending. |

## Failure handling

```mermaid
stateDiagram-v2
    [*] --> pending
    pending --> running: claim
    running --> completed: success
    running --> retrying: transient error or expired lease
    retrying --> running: due and claimed
    running --> failed: permanent error or retries exhausted
    pending --> cancelled
    running --> cancelled
    retrying --> cancelled
```

- **Duplicate delivery.** A conditional SQL update only claims pending or due retrying tasks. A duplicate message arriving while the task is running or terminal updates zero rows. A crash between broker acceptance and publication finalization can still cause redelivery. Use a stable task ID plus an operation name for downstream idempotency when the provider supports it.
- **Worker ownership.** Heartbeats use a separate session and renew only unexpired matching leases. If renewal returns false, execution stops processing and discards its result. A heartbeat exception follows the execution error path. Final task writes check running status and token. Unlike publication finalization, they do not independently check lease expiry. Expiry alone does not immediately revoke a task token.
- **Retryable failure.** Raise `RetryableTaskError` from [exceptions](../app/core/exceptions.py). [Backoff](../app/core/retry.py) starts at 2, 4, 8 seconds and caps at 60. The task update and new event share a transaction and timestamp. The default budget allows three retries after the initial attempt. Other ordinary exceptions mark the task failed.
- **Lost worker.** Recovery uses `FOR UPDATE SKIP LOCKED` and one savepoint per task. An integrity error rolls back that task. An unexpected exception can roll back the batch. Recovery preserves the last heartbeat for diagnosis.
- **Cancellation.** The API clears ownership. An already queued message may still arrive and fail to claim. A running coroutine may continue until ownership loss is detected. Cancellation cannot undo an external operation.
- **Broker outage.** A failed send records the exception class and defers the event. Publication retries are separate from task retries. Unsupported events currently retry indefinitely. There is no quarantine or automatic outbox cleanup.

### Configuration that affects behavior

See [settings](../app/core/config.py), [Compose](../docker-compose.yml), and the [environment template](../.env.example). Restart API, worker, and Beat after changing environment values. Settings are cached per process.

| Setting | Current behavior |
| --- | --- |
| `DATABASE_URL`, `TEST_DATABASE_URL` | Async PostgreSQL URLs. Keep the test database separate and disposable. |
| `CELERY_BROKER_URL`, `REDIS_URL` | Default local Redis databases 1 and 0 respectively. Readiness uses `REDIS_URL`. Celery ignores task results. Read results through the API. |
| `WORKER_LEASE_SECONDS`, `WORKER_HEARTBEAT_SECONDS` | Defaults of 30 and 10. The heartbeat interval must be shorter than the lease. |
| `MAX_RETRIES`, `LLM_TIMEOUT` | Settings exist, but new tasks currently use the model's `max_retries` default. The simulated processor does not enforce an LLM timeout. |

## Tests

**Use a disposable database named `agentforge_test`.** The [integration fixtures](../tests/integration/conftest.py) delete task rows and related execution events. Never point tests at valuable data. Run the integration suites sequentially because they share tables.

Compose only initializes the main database. With the example user, run this once if the test database does not exist.

```powershell
docker compose exec postgres createdb -U agentforge agentforge_test
```

Paste this block into PowerShell to migrate the test database. The override applies only to the Python process.

```powershell
@'
import os
from alembic import command
from alembic.config import Config
from sqlalchemy.engine import make_url
from app.core.config import get_settings

url = get_settings().test_database_url
if not url or make_url(url).database != "agentforge_test":
    raise SystemExit("Check TEST_DATABASE_URL before migrating")
os.environ["DATABASE_URL"] = url
get_settings.cache_clear()
command.upgrade(Config("alembic.ini"), "head")
'@ | uv run python -
```

Run the checks from the repository root.

```powershell
uv run pytest tests/unit -q
uv run pytest tests/integration -q
uv run python -m scripts.verify_pipeline
```

The [live check](../scripts/verify_pipeline.py) starts isolated Beat and worker processes, uses a temporary schema and Redis prefix, and injects one transient failure plus one expired lease. Expect three completed tasks and four published events. It builds tables from ORM metadata, so run the migration check separately. PostgreSQL schema creation privileges and live Redis are required.

For a focused change, start with [API and rollback](../tests/integration/test_tasks.py), [execution and cancellation](../tests/integration/test_execution.py), [publisher concurrency](../tests/integration/test_publisher.py), or [recovery and savepoints](../tests/integration/test_recovery.py).

## Troubleshooting

Start with `GET /tasks/{id}`. For ownership, retries, and publication history, open the default development database with `docker compose exec postgres psql -U agentforge -d agentforge`. Paste the task UUID at the prompt.

```sql
\prompt 'Task UUID: ' task_id
SELECT status, retry_count, max_retries, next_retry_at, worker_id,
       heartbeat_at, lease_expires_at, error
FROM tasks WHERE id = :'task_id'::uuid;

SELECT id, event_type, available_at, published_at, publisher_id,
       lease_expires_at, attempt_count, last_error
FROM outbox_events WHERE payload->>'task_id' = :'task_id'
ORDER BY created_at, id;
```

| Symptom | First checks |
| --- | --- |
| Pending, unpublished | Check `available_at`, publisher lease, and `last_error`. Look for Beat sending and the worker receiving `agentforge.publish_outbox`. |
| Pending, published | Check the broker URL, queue and `agentforge.execute_task` worker logs. A published event is not automatically resent if the broker loses the message. Recovery only scans running tasks. |
| Running past lease expiry | Check whether `agentforge.recover_expired_tasks` runs. A busy solo worker can delay recovery and discard expired periodic jobs. |
| Retrying | Compare `next_retry_at` with the latest event's `available_at`. Allow time for Beat and queue backlog. Keep application and database clocks aligned. |
| Repeated publication failures | Inspect the publisher traceback and event type. Only `TASK_EXECUTION_REQUESTED` with a valid task UUID is supported. |
| Health is green but work stalls | Check worker and Beat logs separately. Confirm all processes point to the same application database and broker. |

## Where to extend it

1. **First AI workload.** Start in `TaskExecutionService.process()`. It currently receives only `task_input`. To route by type or use stored configuration, extend the claim's `RETURNING` fields and pass them through explicitly. Keep provider calls outside database transactions. Test timeouts, cancellation, duplicate delivery, and retry classification.
2. **New database fields.** Update the [models](../app/models/), register new models in [the package exports](../app/models/__init__.py), generate a revision with `uv run alembic revision --autogenerate -m "describe change"`, and review both directions before upgrading. Keep transaction boundaries in services.
3. **Before sharing a deployment.** The current API has no authentication or tenant isolation. Keep it local. Separate maintenance and execution queues under load, monitor oldest due events and expired leases, and define retention and quarantine policies before relying on unattended operation.
