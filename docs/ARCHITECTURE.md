# AgentForge architecture

## Follow one summary

1. FastAPI accepts `POST /tasks` with `{"type":"llm.summarize","input":{"text":"..."}}`. The [task service](../app/services/task.py) saves the task and an outbox event together. A 202 response means accepted.
2. Beat schedules the [publisher](../app/services/publisher.py). It sends the task ID through Redis to a [Celery worker](../app/workers/tasks.py).
3. The [execution service](../app/services/execution.py) claims the task and commits. It starts a heartbeat and asks the injected [LLM client](../app/llm/base.py) for a summary. The provider call runs outside the claim transaction.
4. [OpenRouter](../app/llm/openrouter.py) selects a free model. The adapter checks the finish reason and validates the [response](../app/llm/schemas.py). The worker owns and closes the HTTP client for this task.
5. The service checks ownership before saving the result. Poll `GET /tasks/{id}` for `status` and `result.content`.

## Run the demo

With local PostgreSQL, Redis, a configured agentforge_test database and OpenRouter credentials, run this from the repository root.

```powershell
uv run python -m scripts.verify_pipeline --live-summary
```

The script uses FastAPI TestClient in process, starts real Beat and worker processes and sends a fictional library report to OpenRouter. It prints the result before deleting its temporary schema and queue keys. The task ID is temporary. The free router can select a different model each time.

Omit the flag to run the simulated retry and recovery checks. The older task type `summarization` still uses the simulator. See [handover](HANDOVER.md) for local setup.

## LangChain tasks

The [worker](../app/workers/tasks.py) injects [LangChainLibrary](../app/llm/langchain_library.py) alongside the raw HTTP client. Both use the same free-only settings. After updating dependencies with `uv sync`, restart any existing workers to load the new task routes.

Send this body to `POST /tasks` and poll `GET /tasks/{id}`.

```json
{
  "type": "langchain.attendance",
  "input": {
    "text": "The library ran a six-week trial of Sunday opening hours. Over 400 visitors used the new hours, mostly students. The board voted to keep Sunday hours through the end of June."
  }
}
```

| Task type | What to read on completion |
| --- | --- |
| `langchain.attendance` | `result.arguments` holds the model's interpretation. Python calculates `result.minimum` from it. |
| `langchain.extract` | `result.report` contains the validated library decision, duration, visitors, audience and deadline. |

Both return model, token counts, timing and reported cost under `result.usage`. Only the library example has a known answer for the verification script to check. Review extracted facts before relying on them for other documents.

Run `uv run python -m scripts.verify_pipeline --live-langchain both` for an isolated demo. Replace `both` with `attendance` or `extract` to test one route. Each workflow makes one model request per attempt. The SDK's automatic retries are disabled so AgentForge schedules transient retries.

## Interactive streaming

Run the [demo](../scripts/stream_demo.py) with local project settings and `OPENROUTER_MODEL=openrouter/free`. It starts a temporary loopback Uvicorn server, sends one prompt to OpenRouter and prints the answer as it arrives. No worker or Beat process is needed.

```powershell
uv run python -m scripts.stream_demo "Explain connection pooling in two sentences."
```

For an existing local API, send `POST /llm/stream` with a JSON body like `{"prompt":"Explain connection pooling."}`. The prompt accepts 1 to 16,000 characters after trimming. Use a streaming HTTP client that supports POST. The [route](../app/api/routers/stream.py) returns `text/event-stream` with JSON data on each event.

| Event | Client action |
| --- | --- |
| `delta` | Append `data.text` exactly, including spaces and newlines. |
| `done` | Mark the answer complete. Read the model, finish reason, timings, token counts and cost. |
| `error` | Mark any displayed text incomplete. Read `data.code` and any available metrics. |

Invalid input and missing credentials can fail before streaming begins. Once headers have been sent, HTTP 200 alone cannot confirm completion. A connection that ends without a terminal event leaves the answer incomplete.

The API uses one overall deadline for model reads and disables automatic retries. Closing the connection cancels local streaming and releases the request's HTTP client. Remote generation may continue. No task row is created and reconnecting cannot resume a stream. Use the background routes for persisted results. Keep this unauthenticated API local.

Run `uv run pytest tests/unit/test_stream.py -q` to exercise the stream with mock provider data.

## Local document ingestion

From the project root, compare the [fictional library report](examples/library.md) or pass your own UTF-8 Markdown or plain text file.

```powershell
uv run python -m scripts.compare_chunks
uv run python -m scripts.compare_chunks docs/ARCHITECTURE.md --size 500 --overlap 50
```

The [loader and splitters](../app/rag/ingestion.py) produce LangChain documents in memory. The [comparison script](../scripts/compare_chunks.py) prints their text and locations locally. It does not call a provider, create embeddings or write to a database.

The loader removes a UTF-8 byte order mark and normalizes line endings. For each chunk, `source` identifies the input path and `chunk_index` starts at zero. Slice the loaded text with `text[start_index:end_index]` to recover the exact chunk. The line range is one-based and inclusive.

Both strategies measure characters. The recursive splitter prefers Markdown section breaks, then paragraphs, lines, spaces and individual characters. Overlap is a target. If repeated text produces ambiguous offsets that fail the coverage check, the splitter retries without overlap. The loader rejects empty files and the splitter rejects any result with missing non-whitespace text.

## Local BM25 search

Run [keyword search](../scripts/bm25_search.py) on a Markdown or text file using a Python build with SQLite FTS5. The default source is `docs/examples/library.md`. No database service, embedding weights or API key are needed.

```powershell
uv run python -m scripts.bm25_search "book drop" --limit 1
uv run python -m scripts.bm25_search "borrowed computer"
uv run python -m scripts.bm25_search "400 visitors" --source docs/examples/library.md
```

The [BM25 index](../app/rag/bm25.py) uses the same recursive chunks as vector indexing. It stores one row per chunk in memory. Row IDs map back to the original LangChain documents, including the source, chunk index and line range. Reuse the index inside the `with` block for multiple queries. The CLI rebuilds it from the selected file on each run. Re-index the vector copy after any edits before comparing results.

The query matches any distinct word or number. Terms are quoted individually, so search operators in the input are treated as ordinary words. [SQLite FTS5's BM25 function](https://www.sqlite.org/fts5.html#the_bm25_function) gives better matches lower values. The adapter negates those values and sorts descending, resolving ties by input order. BM25 scores and cosine similarities have different scales. Compare their rankings.

## Local MCP tools

The [demo client](../scripts/mcp_client.py) launches `python -m app.library_mcp` using its own Python interpreter. The [server](../app/library_mcp.py) runs in a separate process. The MCP Python SDK carries JSON-RPC messages over standard input and output. The client closes the connection and stops the subprocess when the command finishes. There is no listening port.

```mermaid
sequenceDiagram
    participant CLI as AgentForge client
    participant Server as Library MCP server
    participant Index as Local BM25 index
    CLI->>Server: tools/list
    Server-->>CLI: Names, descriptions, input and output schemas
    CLI->>Server: tools/call search_library
    Server->>Server: Validate query and limit
    Server->>Index: Rank the bundled passages
    Index-->>Server: Matches with source lines
    Server-->>CLI: Structured result and JSON text
```

| Tool | Accepted input | Result |
| --- | --- | --- |
| `search_library` | A nonblank query up to 256 characters and an optional integer limit of 1–3 | Up to three [BM25](../app/rag/bm25.py) passages with text, line ranges and a relative source path |
| `minimum_visitors` | A nonnegative integer and `exact`, `at_least` or `greater_than` | Smallest possible visitor count from the existing [attendance function](../app/llm/tools.py) |

Run `uv run --locked python -m scripts.mcp_client` to inspect the advertised inputs. The client checks the requested name against discovery. The server independently checks the name and validates the arguments using the same Pydantic models that publish the schemas. Only the server chooses the [sample report](examples/library.md). The search tool rejects extra arguments such as a file path or user ID. Both tools are read-only and have no access through their interfaces to private conversation data, Redis, or task execution.

Use `--trace` before the tool name to print discovery and call arguments on the client's stderr. Successful calls print JSON on stdout. The trace includes your query. Use sample inputs for this demo.

```powershell
uv run --locked python -m scripts.mcp_client --trace search_library "laptop return" --limit 1
uv run --locked python -m scripts.mcp_client search_library "quasars"
uv run --locked python -m scripts.mcp_client search_library "laptop" --limit 4
```

The first call returns lines 11–13. The second succeeds with an empty passage list. The third returns a tool error and the CLI exits with status 1. An unknown tool name sent directly to the server produces a protocol error. The [subprocess test](../tests/integration/test_library_mcp.py) verifies that later valid calls still succeed in the same session. The [in-process tests](../tests/unit/test_library_mcp.py) exercise the schemas and output handling.

```powershell
uv run --locked python -m pytest tests/unit/test_library_mcp.py tests/integration/test_library_mcp.py -q
```

## Local vector search

The optional `rag` Compose profile runs PostgreSQL 16 with pgvector in a separate database named `agentforge_vectors` on `127.0.0.1:5433`. It has its own `vector_data` volume. It expects the local Compose credentials used in `DATABASE_URL` to match `POSTGRES_USER` and `POSTGRES_PASSWORD`. Task migrations still target the original database on port 5432.

```powershell
docker compose --profile rag up -d --wait vectors
uv run python -m scripts.vector_search --index docs/examples/library.md "How long can I borrow a laptop?"
uv run python -m scripts.vector_search "What time is the monthly book discussion?" --limit 1
```

1. The [embedding adapter](../app/rag/embeddings.py) downloads a pinned revision of `minishlab/potion-base-8M` from Hugging Face on first use. The CPU model encodes chunks and questions locally. After caching, set `$env:HF_HUB_OFFLINE = "1"` to enforce offline operation.
2. The [search CLI](../scripts/vector_search.py) initializes the extension, table and HNSW cosine index. Passing `--index` replaces the chunks for that source path in one transaction. Use a consistent path from the repository root to avoid indexing a file under multiple names.
3. The [store](../app/rag/store.py) persists the text, source metadata, model revision and 256-dimensional embedding. Searches rank chunks across all indexed documents for that model by ascending cosine distance. The CLI prints similarity, source line ranges and the original passages.

To run [the live retrieval test](../tests/integration/test_vector_search.py) in its own temporary schema, start the service and run the following from PowerShell.

```powershell
$env:AGENTFORGE_TEST_VECTORS = "1"
uv run pytest tests/integration/test_vector_search.py -qs
Remove-Item Env:AGENTFORGE_TEST_VECTORS
```

Stop the optional service with `docker compose --profile rag stop vectors`. The indexed text and vectors remain on the local volume.

## Comparing BM25 and dense rankings

Start the [vector service and index the library](#local-vector-search) first. Run the [comparison CLI](../scripts/compare_retrieval.py) with no arguments for three examples or pass one or more queries. No OpenRouter key is required.

```powershell
uv run python -m scripts.compare_retrieval
uv run python -m scripts.compare_retrieval "technology desk" "15" --source docs/examples/library.md
uv run python -m scripts.compare_retrieval "book drop" --rrf-k 1
```

Each table lists chunks in source order. The BM25, dense and RRF rank columns start at 1. A dash means the keyword query matched no term in that chunk. The command joins ranks by source path and chunk index so identical text at two locations stays distinct. It checks that local text and metadata match the indexed documents. If they differ, refresh the vector index for that source.

[Reciprocal rank fusion](../app/rag/fusion.py) adds `1 / (k + rank)` for the first occurrence of a chunk in each ranked list. An absent chunk contributes zero for that list. The highest sum wins. Equal totals are ordered by source path and then chunk index. The default `--rrf-k 60` keeps contributions from nearby ranks close together. A smaller nonnegative value gives more weight to the top positions. This setting leaves the number of results unchanged. See the [worked example](REVISION.md#day-10-step-3).

The comparison asks pgvector for the cosine distance of every chunk in the selected source and sorts the results locally. Ties keep chunk order. This is a full ranking for inspecting small documents. The CLI makes no changes to the database.

## Hybrid retrieval

After [indexing the library](#local-vector-search), use the [hybrid CLI](../scripts/hybrid_search.py) to return the highest-ranked passages. It needs the local vector service and embedding model. It makes no OpenRouter calls.

```powershell
uv run python -m scripts.hybrid_search "book drop" "borrowed computer" --candidates 2 --limit 1
uv run python -m scripts.hybrid_search "book drop" --candidates 1 --limit 2
```

| Option | Default | Purpose |
| --- | ---: | --- |
| `--candidates` | 10 | Maximum hits each retriever contributes to fusion |
| `--limit` | 3 | Maximum distinct passages returned after fusion |
| `--rrf-k` | 60 | Smoothing constant in the reciprocal rank calculation |

Use `--source` with the path supplied to `scripts.vector_search --index`. [HybridRetriever](../app/rag/hybrid.py) reads the indexed text and metadata for that source and embedding revision from PostgreSQL. It builds one in-memory SQLite BM25 index for the batch. Each search combines the two candidate lists by source and chunk index and returns `FusedHit` objects with the original document metadata and RRF score.

```python
async with HybridRetriever.open(store, embeddings, source) as retriever:
    hits = await retriever.search("book drop", candidates=2, limit=1)
```

The caller owns the database engine. The retriever releases each PostgreSQL connection after its query and closes SQLite on leaving the block. This design loads all text for one source into memory, so use it for small sources. Reopen after re-indexing. The retriever checks returned dense hits against the keyword snapshot, but it cannot detect every change outside those hits.

### Hybrid search inside an answer

The [workflow](../app/llm/langchain_library.py) selects a search function once per answer. The CLI flag `--retrieval hybrid` and the queued task setting `config.retrieval = "hybrid"` select the same path. The two search branches below show what contributes to the ranking. The current implementation runs the dense search first, then BM25.

```mermaid
flowchart TD
    Q[Current query] --> E[Local query embedding]
    E --> D[pgvector cosine search]
    Q --> B[SQLite BM25 search]
    D -->|Up to 10 ranks| F[Reciprocal rank fusion]
    B -->|Up to 10 ranks| F
    F -->|Up to 3 distinct passages| G[LangGraph evidence checks]
    G -->|Insufficient evidence and one new query available| Q
    G -->|Verified support| A[Draft and check citations]
    G -->|No new text or no way to find missing support| N[Abstain]
```

The [search session](../app/rag/qa.py) reuses the keyword index on a second search. PostgreSQL connections return to the pool before the model reviews evidence or drafts an answer. The [graph](#langgraph-routing) keeps the original question for both model calls even if the search query changes. See the [laptop example](REVISION.md#day-10-step-8) for a trace through these stages.

## Retrieval benchmark

Replay the [saved rankings](examples/retrieval-benchmark.json) offline, or run the [benchmark](../scripts/benchmark_retrieval.py) against the [local library index](#local-vector-search). Neither command calls an LLM.

```powershell
uv run python -m scripts.benchmark_retrieval --replay docs/examples/retrieval-benchmark.json
uv run python -m scripts.benchmark_retrieval --save retrieval-run.json
```

The benchmark checks that the indexed chunks match the library file. Each of 16 queries has one reference passage identified by a line number and a phrase on that line. Only the query is sent to the retrievers. Each section has four queries. All are answerable, so this benchmark does not measure abstention.

The table shows the reference passage's position in each ranking. A dash means it was absent. Hit@1 and Hit@3 count queries where that position is at most one or three. Mean reciprocal rank (MRR) averages `1 / rank` over all queries, with zero for missing passages. The benchmark requests all four positions so rank four still contributes 0.25 to MRR. The answer graph only sees the first three.

The script warms up each method, rotates their order and measures each query three times per method. It checks that the target rank stays stable. Latency includes query embedding and database work where applicable. Hybrid retrieval computes its own embedding, keyword ranking and RRF scores. The index, embedding weights and database pool are reused. Timing excludes initial setup, including the BM25 build that a fresh hybrid answer incurs. See the [results and limitations](REVISION.md#day-10-step-6).

### Tuning hybrid retrieval

Replay the [saved experiment](examples/retrieval-tuning.json) offline or run the [parameter sweep](../scripts/tune_retrieval.py) against the local library index.

```powershell
uv run python -m scripts.tune_retrieval --replay docs/examples/retrieval-tuning.json
uv run python -m scripts.tune_retrieval --save tuning-run.json
```

Each search takes up to 1, 2, 3, 4 or 10 candidates per retriever. Each candidate earns `1 / (k + rank)` from each list it appears in. The experiment tries `k` values of 0, 5 and 60. It uses the same labels and warm timing boundaries as the retrieval benchmark. After one warm-up, each of the 15 settings runs three times per query in rotating order. Each call embeds the query again. A change in the target rank or its lowest position within a tie stops the run.

The graph takes three passages. The experiment keeps the full fused list so that ties at positions three and four remain visible. The saved `ranks` follow the query order and use the normal chunk key to break ties. The `worst_ranks` place each target last among passages with exactly the same score. An absent target has `null` for both. The Safe@1 and Safe@3 columns count hits that still qualify using those worst ranks. These counts only measure sensitivity to breaking RRF ties. See the [worked example](REVISION.md#day-10-step-7).

## Query transformation and reranking experiments

The answer graph still defaults to dense retrieval and supports hybrid search. The following experiments run in local scripts. No reranking weights are needed by the API or worker.

| Stage | Question to diagnose | Example from the experiments |
| --- | --- | --- |
| Candidate retrieval | Did the target enter the pool? | Neither query found `json.loads` at depth ten. [Depth twenty](REVISION.md#day-11-step-6) recovered it. |
| Ranking | Did the evidence make the top three? | [Removing gzip](REVISION.md#day-11-step-7) moved sleep from sixth to second on the same candidates. |
| Context selection | Is the requested fact in the selected passages? | Two fragments of `shutil.copytree` omitted the return value. [Adjacent parts](REVISION.md#day-11-step-10) recovered it. |
| Evidence review | Can the passages support every requested fact? | [Personal execution history](REVISION.md#day-11-step-9) was missing even for high-scoring API matches. |

The [multi-query path](../app/rag/multi_query.py) runs hybrid retrieval for each distinct wording, merges the ranked lists by reciprocal rank fusion and scores the union with the original question. A cross-encoder changes the order while each hit retains its fusion score. The [adaptive benchmark](../scripts/benchmark_adaptive.py) tests a separate choice of whether to rescore a fixed list with another wording. A small score gap can occur even when the answer is missing entirely.

The [standard library CLI](../scripts/stdlib_search.py) isolates Python docstrings in the `stdlib_search` schema. The versioned source depends on the installed Python build. Full parent expansion verifies the local docstrings against this snapshot. Rebuild the index if they differ. The library example remains in the default schema.

```powershell
docker compose --profile rag up -d --wait vectors
uv run --locked --extra rerank python -m scripts.stdlib_search --index
uv run --locked --extra rerank python -m scripts.stdlib_search --multi "I use the bz2 module. How do I open a compressed file in text mode?"
uv run --locked --extra rerank python -m scripts.stdlib_search --context neighbors "What does shutil.copytree return?"
```

Replay the [context benchmark](examples/context-expansion.json) without starting services or calling a provider.

```powershell
uv run --locked python -m scripts.benchmark_context --replay docs/examples/context-expansion.json
```

## Grounded answers

Start the [vector service and index the library document](#local-vector-search) first. Use the same free OpenRouter settings as the LangChain workflows. The graph requests an evidence review only when a search returns new passage text. It makes at most one more request to draft an answer. Each graph run uses at most two searches and three model requests.

```powershell
uv run python -m scripts.ask --trace "How long can I borrow a laptop?"
uv run python -m scripts.ask --trace --retrieval hybrid "I am visiting the library on Sunday for reading club. How long may I borrow a laptop?"
uv run python -m scripts.ask --trace "How much is the late fee for a laptop?"
```

The [CLI](../scripts/ask.py) defaults to `docs/examples/library.md`. To ask about a different indexed document, pass `--source` followed by the same path used with `--index`. Dense retrieval is the default. With `--retrieval hybrid`, the [search session](../app/rag/qa.py) opens one BM25 index for the run. It fuses up to ten hits from each retriever with RRF using k = 60. Both modes pass up to three passages per search to the same graph and preserve the selected mode on retry.

**The original question, search history and retrieved text go to OpenRouter for review.** Use documents you are comfortable sharing with the provider. Scores, source paths and citation line numbers stay local.

The [LangChain workflow](../app/llm/langchain_library.py) asks whether the passages answer the original question and requests exact quotes. If the reviewer says yes, [quote validation](../app/rag/qa.py) checks each passage number and locates each quote in the indexed text. Only passages with verified quotes reach the drafting model, in retrieval order. The graph checks the draft's citations against this shorter list.

Insufficient evidence, missing quotes or a blank answer yield `answered=false`. A nonexistent passage or fabricated quote fails validation. A quote can be genuine and still fail to support the conclusion, so inspect the evidence for important claims. Re-index after editing a document to refresh the line numbers.

For queued execution, restart the worker with the new code and submit the following body to `POST /tasks`. The worker only searches the sample library document. Poll `GET /tasks/{id}` for `result.answer`, `result.citations`, `result.answered` and `result.usage`.

```json
{
  "type": "langchain.answer",
  "input": {"text": "How long can I borrow a laptop?"},
  "config": {"retrieval": "hybrid"}
}
```

Omit `config.retrieval` or set it to `dense` for the baseline. The API rejects unsupported retrieval modes on answer tasks with HTTP 422. Use `uv run python -m scripts.verify_pipeline --live-langchain answer --retrieval hybrid` to test the API and worker together. It reads the local vector index and uses a temporary schema for task state.

## LangGraph routing

The CLI and the worker use the same [compiled graph](../app/rag/graph.py). With `--trace`, the CLI prints completed nodes in order and any suggested search, then the answer, verified quotes and a usage breakdown.

The evaluator receives the original question, numbered passages from the current search and completed searches. When evidence is missing, the same model call can propose one alternative search of up to 256 characters or return `null`. The graph retries retrieval once if the suggestion differs from earlier queries after ignoring case and whitespace differences. It keeps the same source and original question. Only completed searches enter `query_history`. A suggestion printed after the second review cannot trigger a third search.

After retrieval, the graph compares exact passage text with the previous search. If every passage was already reviewed, the graph abstains and keeps the first review's usage. This includes reordered results, subsets and changes to scores or metadata. If any passage is new, the evaluator sees the entire current result set in retrieval order.

```mermaid
flowchart TD
    A[Question and source] --> B[retrieve]
    B --> N{Any new passage text?}
    N -->|Yes| R[evaluate_evidence]
    N -->|No| F[abstain]
    R --> S{Sufficient evidence with verified quotes?}
    S -->|Yes| C[draft_answer]
    S -->|No| T{New query and search remaining?}
    T -->|Yes| B
    T -->|No| F
    C --> D{Answer and evidence present?}
    D -->|Yes| E[verify_citations]
    D -->|No| F
    E --> G[Cited answer]
    F --> H[No answer found]
```

The graph keeps intermediate passages, the draft and usage in per-run memory. The final result contains only the answer, its status, citations and usage. Usage sums tokens, model latency and cost across all reviews and the optional draft. If any cost is unknown, the combined cost stays unknown. Runtime context supplies the search, evaluation and generation functions. Missing indexes fail before inference. Invalid quotes fail verification. Transient provider errors propagate to the existing task retry policy. A new worker attempt starts the graph from the beginning.

## Local conversation checkpoints

The [CLI](../scripts/ask.py) uses the existing single-question workflow by default. With `--thread`, a [conversation graph](../app/rag/conversation.py) restores the subject of the last answered question. Each command opens and closes the same SQLite file. The [local vector index](#local-vector-search) and free OpenRouter configuration are required for live answers.

```powershell
uv run --locked python -m scripts.ask --thread loans "How long can I borrow a laptop?"
uv run --locked python -m scripts.ask --thread loans --trace "Where do I return it?"
uv run --locked python -m scripts.ask --thread fresh "Where do I return it?"
```

After the first answer, `loans` remembers `laptop`. On the second turn the resolved question goes through a new retrieval, evidence review and citation check. A new thread asks which item the user means before making any search or model call. To exercise this behavior offline, run `uv run --locked python -m pytest tests/unit/test_conversation.py -q`.

| Scope | State |
| --- | --- |
| Conversation | LangGraph saves the original question, resolved question, subject and reply, including citations and usage. Only the subject informs the next turn. |
| Single question | The [inner QA graph](../app/rag/graph.py) disables inherited checkpointing. Search history, passages, draft, retry allowance and usage counters start fresh. |
| Runtime | The HTTP client, settings and database connections live outside graph state. |

The resolver recognizes a few library subjects and verb phrases such as “return it” or “book it”. An abstention, multiple recognized subjects or no recognized subject clears the previous topic. Other wording passes through unchanged. The [worked trace](REVISION.md#day-13-step-1) shows the limits of this rule.

**Local use only.** The current OS profile stores unencrypted checkpoint history in `~/.agentforge/conversations.sqlite3`. A thread key combines the exact source path and thread ID, plus the profile ID when supplied. Threads created without a profile keep their original keys. Anyone with access to this OS account can select those IDs. Run turns sequentially within a thread. The API and workers remain stateless across questions. An API deployment would need authenticated ownership checks and a retention policy.

## Local answer preferences

The [preference command](../scripts/preferences.py) manages one record per local profile using LangGraph's `AsyncSqliteStore` in `~/.agentforge/preferences.sqlite3`. The namespace is `("users", user_id, "preferences")` and the key is `"answer"`. The namespace omits the thread ID so a new conversation inherits the same language and length settings.

```powershell
uv run --locked python -m scripts.preferences --user 42 --language nepali --length short
uv run --locked python -m scripts.preferences --user 42
uv run --locked python -m scripts.ask --user 42 --thread loans --trace "How long can I borrow a laptop?"
uv run --locked python -m scripts.ask --user 42 --thread fresh --trace "Where do I return it?"
uv run --locked python -m scripts.ask --user 43 --thread loans --trace "Where do I return it?"
uv run --locked python -m scripts.preferences --user 42 --clear
```

With new profiles, both follow-ups ask for clarification. The fresh thread loads user 42's preferences but lacks a subject. User 43 has neither the subject nor user 42's preferences. Omitting `--thread` still applies the selected profile to one question. Omitting `--user` skips the preference store entirely.

The [store helper](../app/rag/preferences.py) validates language (`english` or `nepali`) and length (`short` or `normal`). Changing one keeps the other. A read without edits prints the saved settings, or `{}` for a new profile. Clearing saved preferences leaves earlier conversation checkpoints and temporary overrides intact. SQLite profile operations work offline.

Only explicit edits save preferences. Ordinary questions never become profile settings. The [writer](../app/llm/langchain_library.py) receives formatting instructions after evidence review. Search queries, review prompts, source quotes and citation verification stay unchanged. The profile ID stays local. Formatting is a request to the model. English clarification and abstention messages come from the application. See the [worked example](REVISION.md#day-13-step-2) and [offline tests](../tests/unit/test_preferences.py).

### Preference precedence

The [resolver](../app/rag/overrides.py) chooses language and length independently at the start of each question. The first applicable value in this table wins.

| Priority | Scope | Example | Lifetime |
| --- | --- | --- | --- |
| 1 | One question | `scripts.ask --language nepali` | One invocation |
| 2 | Temporary profile setting | `scripts.preferences --user 42 --language english --ttl 7200` | Two hours across threads |
| 3 | Saved profile setting | `scripts.preferences --user 42 --language nepali` | Until changed or cleared |
| 4 | Formatting defaults | English and normal length | Used for missing fields |

Use explicit CLI flags for overrides. The CLI does not infer durations from natural language. Without a profile or formatting flags, the original unpersonalized prompt remains unchanged. Request flags alone work without SQLite or Redis.

Start the local Redis service with `docker compose up -d --wait redis`. The following PowerShell commands exercise all four levels without generating an answer. Use a disposable demo ID.

```powershell
$id = "demo-" + [guid]::NewGuid().ToString("N")
uv run --locked python -m scripts.preferences --user $id --language nepali --length short
uv run --locked python -m scripts.preferences --user $id --language english --ttl 60
uv run --locked python -m scripts.preferences --user $id --effective --language nepali --length normal
uv run --locked python -m scripts.preferences --user $id --effective
uv run --locked python -m scripts.preferences --user $id --clear-temporary
uv run --locked python -m scripts.preferences --user $id --effective
uv run --locked python -m scripts.preferences --user $id --clear
uv run --locked python -m scripts.preferences --user $id --effective
```

The previews show Nepali with normal length, English with short length, Nepali with short length, then English with normal length. Waiting for the TTL has the same effect as clearing this override. `--effective` previews any supplied flags without saving them. `scripts.ask --trace` prints the settings applied to drafting.

Redis stores each field under `agentforge:users:<id>:preferences:temporary:<field>` using `SET` with `EX`. Updating one field leaves the other timer alone. Reads never refresh a TTL. If Redis is unavailable, the CLI warns and resolves the question from the remaining layers. A failed temporary write reports an error and never writes to SQLite. The Compose service uses append-only persistence on a named volume. A lost Redis dataset loses temporary overrides.

Run the [expiry and isolation test](../tests/integration/test_preference_overrides.py) with `$env:AGENTFORGE_TEST_REDIS = "1"` and `uv run --locked python -m pytest tests/integration/test_preference_overrides.py -q`. It uses unique profiles and removes its temporary keys.

## Reading the usage trace

Run the [sample questions](#grounded-answers) with `--trace`. A search and a model call are counted separately. A second search that returns the same passages adds retrieval time and no model tokens.

| Measurement | What it includes |
| --- | --- |
| Search | Query embedding, vector search and any keyword scoring and fusion. The first search includes model loading if needed and, in hybrid mode, keyword index setup. |
| Model call | Node name, actual model, input and output tokens, total tokens, time awaiting the LangChain request and reported cost. |
| Model total | Usage across all completed reviews and drafting. An unreported cost appears as `unknown`. |
| Graph elapsed | Wall time for the graph, including retrieval, model calls, routing, validation and trace callbacks. It excludes worker queue time and CLI startup. |

The [usage reducer](../app/rag/graph.py) combines each call into `result.usage`. The [trace collector](../app/llm/langchain_library.py) reads individual node updates during that same run. It retains timings and model usage without passage or query text. The worker stores the aggregate only. Timings are rounded for display after summation.

## Comparing retrieval strategies

Replay the [saved library run](examples/rag-benchmark.json) without database access or model requests.

```powershell
uv run python -m scripts.benchmark_rag --replay docs/examples/rag-benchmark.json
```

For a fresh run, [index the sample library](#local-vector-search) and configure the free OpenRouter model. The following command sends six sample questions and retrieved text to OpenRouter. It warms up local embeddings before timing and writes a JSON file with questions, answers, citations, suggested queries and measurements.

```powershell
uv run python -m scripts.benchmark_rag --save rag-run.json
```

The [benchmark](../scripts/benchmark_rag.py) runs the production graph once per question. Both strategies share the exact same first review, including the cost of generating a suggested query. When the graph retries, a single-search policy would have abstained. Its measurements end after the first search and review. When the graph finishes without retrying, both strategies share the entire run. This comparison isolates the effect of allowing a second search even if the free router changes models.

An answer passes when both the response and a validated citation covering the expected line contain the reference fact. The checks use regular expressions, so inspect the saved answers for paraphrases, contradictions and unsupported additions. Unanswerable questions require abstention with no citations. Recovery counts initially missed facts retrieved on the second search, independently of answer quality.

The latency column averages search time plus model time per completed question. It excludes graph overhead. Failed requests are reported separately and excluded from both columns. A live run with an unresolved task error exits with a nonzero status. [Revision notes](REVISION.md#day-9-step-7) interpret the sample results.

## RAG evaluation

The answer graph checks evidence before drafting and verifies citation text before returning an answer. The evaluation scripts measure saved or experimental outputs outside that request. They never supply a reference answer to the writer.

| Question | Inputs | How to read the result |
| --- | --- | --- |
| [Did retrieval find the evidence?](REVISION.md#day-12-step-2) | Original question, ranked passages and [evidence labels](examples/golden-queries.json) | Hit@K and MRR@10 use the first matching chunk. Questions labeled for abstention have no target rank. |
| [Are the claims supported?](REVISION.md#day-12-step-3) | Question, answer and passages seen by the writer | The [faithfulness judge](../app/rag/faithfulness.py) extracts claims before seeing passages, then verifies them. Python checks quotes and computes the fraction supported. |
| [Does the answer address the request?](REVISION.md#day-12-step-4) | Question and answer | The [relevance judge](../app/rag/relevance.py) checks intent, constraints and omissions. An invented value can still be relevant. |
| [Does it agree with the answer key?](REVISION.md#day-12-step-5) | Question, answer and trusted reference | The [correctness evaluator](../app/rag/correctness.py) compares simple durations locally and sends prose to a structured judge. |
| [What did the user wait for?](REVISION.md#day-12-step-6) | Matching graph and judge traces | The [timing report](../scripts/benchmark_latency.py) separates graph elapsed time from offline model usage. |

The [library answer key](examples/library-golden.json) records the exact question, answer, source line and quote for answerable cases. A null answer with a reason explicitly requires abstention. A question with no label still needs review before it can be scored for correctness. Check the key when [the source](examples/library.md) changes. A matching quote establishes that the text still exists, but a policy owner must confirm it still applies.

### Replay saved results

Run from the repository root. After installing dependencies, these commands read local files without contacting OpenRouter or PostgreSQL. The faithfulness examples use a Python docstring. The latency report pairs only the library answers that match across the three relevant files.

```powershell
uv run --locked python -m scripts.benchmark_golden --replay docs/examples/golden-retrieval.json
uv run --locked python -m scripts.benchmark_faithfulness --replay docs/examples/faithfulness.json
uv run --locked python -m scripts.benchmark_relevance --replay docs/examples/answer-relevance.json
uv run --locked python -m scripts.benchmark_correctness --replay docs/examples/answer-correctness.json
uv run --locked python -m scripts.benchmark_latency
```

### Combined generation experiment

The [experiment](../scripts/benchmark_combined.py) runs the existing [production graph](../app/rag/graph.py) and an [alternative graph](../scripts/combined_graph.py) on each library question. The latter requests a draft, a support decision, evidence and an optional retry query together. Both paths use the same search limit, retry rules and citation checks. Their retry queries can differ. Results include the actual provider model for each completed call.

The [completed comparison](examples/combined-generation-judged.json) covers all six questions. Replay shows graph time by search count, the number of requests within five seconds and any claims the judge marked contradicted or insufficient. Both graphs gave the same three answers. The [claim audit](REVISION.md#day-12-step-7) explains how a judge introduced a deadline into one of them. Failed attempts remain in the trace and are excluded from paired metrics. Replay exits with status 1 for incomplete pairs or unresolved judge errors.

```powershell
uv run --locked python -m scripts.benchmark_combined --replay docs/examples/combined-generation-judged.json
```

To [practice recovery](REVISION.md#replay-or-resume) from the [original partial run](examples/combined-generation.json), first [index the library](#local-vector-search) and configure the free OpenRouter key. The retry command sends sample questions and retrieved text to OpenRouter. The optional judge sends saved answers and their drafting passages. It runs separately from graph timing. Save results under a new filename to preserve the checked-in comparison.
