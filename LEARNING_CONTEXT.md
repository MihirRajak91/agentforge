# AgentForge learning context

**Updated 24 December 2026 · Nepal time · Day 14 step 1 on `feat/rag-evaluation`**

## Resume here

**24 December 2026. Day 14 step 1 complete.** Codex built a [local MCP server and client](docs/ARCHITECTURE.md#local-mcp-tools) using the Python SDK and stdio. The [guided trace](docs/REVISION.md#day-14-step-1) found “Over 400 visitors” on line 9. Supplying `400` and `greater_than` returned a minimum of 401. The server rejected unknown tools, extra source parameters and invalid limits. All 426 tests passed with Redis and pgvector enabled. No external model calls or independent MCP assessment. Next, connect the existing tool-calling workflow to MCP discovery and execution. Which decisions belong to the model, the client and the server?

### Day 13 record

The CLI remains local and unauthenticated.

**24 December 2026. Day 13 step 3 complete.** Codex implemented [per-field preference precedence](docs/ARCHITECTURE.md#preference-precedence). [CLI checks](docs/REVISION.md#day-13-step-3) verified one-question choices, expiry, user isolation, unchanged SQLite settings and fallback. A separate Redis container preserved the remaining TTL across a clean restart. All 410 tests passed with Redis and pgvector enabled. No new model calls. The CLI uses explicit flags and local profiles. Next, review memory scope and access control before Day 14 MCP. If a caller supplies someone else's profile ID, where should the server decide whose memory it may load?

### Day 13 step 2 record

**24 December 2026. Day 13 step 2 complete.** Codex implemented [explicit user preferences](docs/ARCHITECTURE.md#local-answer-preferences) with a SQLite LangGraph Store. [Separate CLI runs](docs/REVISION.md#day-13-step-2) shared short Nepali answers across two threads, isolated the subject and preferences for another profile, and verified clearing. One draft hit an output limit and another mixed languages. All 402 tests passed with pgvector. Local profiles remain unauthenticated. Next, explore selective memory updates. How should “answer in English just this once” interact with a saved Nepali preference?

### Day 13 step 1 record

**24 December 2026. Day 13 step 1 complete.** Codex added [local SQLite conversation checkpoints](docs/ARCHITECTURE.md#local-conversation-checkpoints) to the CLI with `--thread`. [Two separate processes](docs/REVISION.md#day-13-step-1) answered the laptop questions with line 13 citations. An empty thread asked for clarification. Both live answers reported zero cost. All 397 tests passed with pgvector. Guided implementation, no independent assessment. The rule handles a limited set of phrases and local thread keys provide no API authorization. Next, compare a more general follow-up resolver with this baseline. When should it clarify instead of rewriting a question that could refer to two items?

### Day 12 record

**24 December 2026. Guided [combined generation experiment](docs/REVISION.md#day-12-step-7) complete.** Codex resumed the capacity pair, ran the claim judge and added timing and disputed claims to [offline replay](docs/REVISION.md#replay-or-resume). Mean latency fell from 14.06 to 8.96 seconds and token use from 11,909 to 7,804 over six pairs. Only two combined requests met five seconds. Both paths answered 3/4 correctly, declined both unsupported questions and missed the laptop return policy after retrieving it. The judge invented a deadline for one “15 minutes” answer. Direct inspection supported all three answers per path. The score gap cannot establish a quality gain. Production unchanged. All 389 tests passed with pgvector. No independent learner assessment this session.

**22 December 2026. Day 12 step 1 guided setup complete.** The [golden set](docs/REVISION.md#day-12-step-1) has six evidence-labeled questions validated against 9,103 indexed passages and two expected abstentions. All 313 tests passed with pgvector. No live calls. Next, run a retrieval baseline and calculate Hit@K and MRR for the six answerable questions. Score abstention separately.

### Day 11 record

**22 December 2026. Day 11 complete.** [Architecture review](docs/ARCHITECTURE.md#query-transformation-and-reranking-experiments) separates candidate misses, ranking losses, missing surrounding context and insufficient evidence. The learner identified missing candidates, proposed increasing depth and rewriting, and chose neighbor expansion when the right function was already present. These were guided exercises. All 311 tests passed with pgvector. Next is Day 12, RAG evaluation. Start with golden questions labeled at the evidence level.

**22 December 2026. Day 11 step 10 guided experiment complete.** [Context expansion](docs/REVISION.md#day-11-step-10) recovered the return value from chunk 2909. Both methods found 4/4 references compared with 3/4 for the original top three. Mean passage tokens across 12 questions were 246.5 baseline, 398.6 with neighbors and 549.9 with full parents. All 311 tests passed with pgvector. No external LLM calls or changes to the answer graph. Next, consider when to expand context versus retry retrieval under a token budget.

**22 December 2026. Day 11 step 9 guided experiment complete.** The [evidence review benchmark](docs/REVISION.md#day-11-step-9) used 12 questions and 18 authorized free OpenRouter review attempts including six errors. Final reviewer decisions allowed 2/3 supported cases and 0/9 unsupported cases. The local positive-logit rule allowed 3/3 and 4/9. All 308 tests passed. No answer generation or production changes. Next, distinguish the missing return-value passage for shutil.copytree from the unnecessary refusal for gzip.open.

**22 December 2026. Day 11 step 8 guided experiment complete.** The [adaptive benchmark](docs/REVISION.md#day-11-step-8) used a fixed rank 3–4 gap below 1.0. It matched two-pass Hit@3 of 12/16 with 12 second passes and 280 scored pairs instead of 320. Only sleep gained a hit. Four triggered targets were missing. All 301 tests passed with pgvector. No live LLM calls or production changes. Next, consider how to distinguish missing candidates from ranking uncertainty on unseen queries.

**22 December 2026. Day 11 step 7 guided experiment complete.** [Reranker debugging](docs/REVISION.md#day-11-step-7) held the original ten passages fixed. Dropping gzip alone moved sleep from sixth to second. Mean logits kept 11 first-place hits and improved Hit@3 from 11 to 12 of 16. All 291 tests passed with pgvector. No production ranking changes. Next, investigate cost and generalization on unseen queries before adopting a scoring rule.

**22 December 2026. Day 11 step 6 guided experiment complete.** The [multi-query benchmark](docs/REVISION.md#day-11-step-6) tested the learner's suggestion to increase Top-K. Original depth 20 recovered json.loads and reached Hit@3 of 12/16 after reranking. Original depth 10 and two fused depth-10 searches each reached 11/16. Two runs agreed on ranks and pool sizes. All 287 tests passed with pgvector. Next, contrast missing candidates with the asyncio sleep ranking failure. No live LLM calls or production changes.

### Day 11 step 5 record

**22 December 2026. Day 11 step 5 guided experiment complete.** The [standard library index](docs/REVISION.md#day-11-step-5) contains 9,103 local Python docstring passages in a separate pgvector schema. Run `uv run --locked --extra rerank python -m scripts.stdlib_search --compare`. Removing the compression module name dropped Hit@3 from 3/3 to 1/3 on three targeted probes. All 283 tests passed with pgvector. Next, design a rewrite that preserves constraints and evaluate it on unseen cases. No live LLM calls or independent learner assessment.

### Day 11 step 4 record

**22 December 2026. Day 11 step 4 guided experiment complete.** The [four-way comparison](docs/REVISION.md#day-11-step-4) reproduced 128 ranks across two runs. Rewriting alone achieved Hit@1 of 16/16 at both depths. With original-question reranking added, Hit@1 fell to 14/16 at depth 2 and 13/16 at depth 10. All 280 tests passed with pgvector. No live LLM calls or changes to the answer graph. Next, discuss why identical deep pools erased the rewrite advantage and try unseen questions with essential constraints.

### Day 11 step 3 record

**22 December 2026. Day 11 step 3 guided experiment complete.** The [cross-encoder comparison](docs/REVISION.md#day-11-step-3) used all 16 original questions on the new machine. The laptop policy moved from fourth to second. Hit@3 rose from 15 to 16, Hit@1 fell from 14 to 13, and MRR fell from 0.9115 to 0.8958. Both runs agreed on every rank. Four library chunks are indexed locally. No live LLM calls or independent learner assessment. Discuss the cutoff tradeoff before combining rewriting and reranking.

### Day 11 step 2 record

**22 December 2026. Day 11 step 2 complete.** The [paired query experiment](docs/REVISION.md#day-11-step-2) on `feat/query-transformation-reranking` shortened four questions. At depth 2 candidate recall rose from 14/16 to 16/16. At depth 10 Hit@3 rose from 15/16 to 16/16. All 32 pairs reproduced. The rule stays experimental because it can drop constraints. All 272 tests passed with pgvector enabled. No LLM calls or independent learner assessment. Next is step 3, introduce a cross-encoder reranker on the wider candidate pool. Use the original queries first to isolate the effect of reranking.

### Day 11 step 1 record

**22 December 2026. Day 11 step 1 complete.** On `feat/query-transformation-reranking`, the [candidate recall report](docs/REVISION.md#day-11-step-1) uses the saved full rankings to distinguish missing passages from cutoff losses. The loan policy was missing at depth 2 and ranked fourth at depth 3. Default candidate recall was 16/16 and Hit@3 was 15/16 on four chunks. All 264 tests passed with pgvector enabled. No LLM calls or independent learner assessment. Next is step 2, compare original and transformed queries on the same questions while holding candidate depth and fusion fixed.

### Day 10 step 8 record

**22 December 2026. Day 10 complete.** The [architecture review](docs/REVISION.md#day-10-step-8) follows the hybrid answer path on `feat/hybrid-search`. All 262 tests passed with pgvector enabled. Both reports replayed offline and fresh local searches reproduced the saved ranks. With a temporary 60-second model timeout, the live CLI verified the seven-day loan quote on line 13 after one search and two model calls. The first queued check exhausted its retries without identifying the cause. A fresh isolated run completed and removed its test resources. No independent learner assessment today. Next is Day 11, query transformation and reranking. Start by measuring whether the equipment policy appears in the candidate set before the final top-three cutoff on the reading-club question.

### Day 10 step 7 record

**21 December 2026. Day 10 step 7 complete.** Codex added a [hybrid tuning experiment](docs/ARCHITECTURE.md#tuning-hybrid-retrieval) on `feat/hybrid-search`. Two runs reproduced all 240 target ranks and worst ranks across 15 settings. [Depth 3 matched depth 10](docs/REVISION.md#day-10-step-7) on the four chunks. Changing RRF smoothing had no effect on target ranks. One of the 15 top-three hits depended on a tie, and timing varied across runs. The defaults stay unchanged. Both retrieval reports replayed offline and all 262 tests passed with pgvector enabled. No LLM calls or independent learner assessment today. Next is step 8, review the Day 10 changes and finish the branch checks and Git handoff.

### Day 10 step 6 record

**21 December 2026. Day 10 step 6 complete.** Codex added a [retrieval-only benchmark](docs/ARCHITECTURE.md#retrieval-benchmark) on `feat/hybrid-search` with offline replay. The [16-query results](docs/REVISION.md#day-10-step-6) showed Hit@1 of 10/16 for BM25, 11/16 for dense and 14/16 for hybrid. Hybrid's one extra Hit@3 over dense depended on a tie at the cutoff. A second run reproduced all 48 target ranks. All 258 tests passed with pgvector enabled. No LLM calls or independent learner assessment today. Next is step 7, experiment with candidate depth and RRF smoothing, report ties and avoid choosing a production default from this small sample.

### Day 10 step 5 record

**21 December 2026. Day 10 step 5 complete.** Codex integrated [hybrid retrieval into LangGraph](docs/REVISION.md#day-10-step-5) on `feat/hybrid-search`. Choose `--retrieval hybrid` in the CLI or `config.retrieval` in a queued answer task. Dense search remains the default. The live hybrid reading-club question needed two searches and returned the seven-day quote on line 13 with 2,265 tokens and zero reported cost. The isolated hybrid FastAPI and Celery check passed and cleaned up. Live checks used a temporary 60-second timeout. All 253 tests passed with pgvector enabled. No independent learner assessment today. Next is step 6, compare BM25, dense and hybrid retrieval on the same labeled questions before tuning.

### Day 10 step 4 record

**21 December 2026. Day 10 step 4 complete.** Codex added a [source-scoped hybrid retriever](docs/ARCHITECTURE.md#hybrid-retrieval) on `feat/hybrid-search`. It builds one in-memory BM25 index per batch from stored passages, runs bounded BM25 and dense searches and limits the output after RRF. The [book drop example](docs/REVISION.md#day-10-step-4) demonstrates how candidate depth changes a tie into a clear winner. The local checks required no LLM calls. All 243 tests passed with pgvector enabled. No independent learner assessment today. Next is step 5, integrate hybrid retrieval into the LangGraph answer path while keeping a dense baseline for comparison. Preserve citations and keep RRF scores distinct from cosine similarity.

### Day 10 step 3 record

**21 December 2026. Day 10 step 3 complete.** Codex added [reciprocal rank fusion](docs/REVISION.md#day-10-step-3) to the comparison CLI on `feat/hybrid-search`. For “book drop” the equipment policy ranked first with 0.03252247 using the default `k = 60`. For “borrowed computer” the fused list preserved dense order because there were no keyword hits. All 234 tests passed with pgvector enabled. No independent learner assessment today. Next is step 4, build a reusable hybrid retriever that combines bounded candidate lists and returns the top fused passages. Keep the answer graph unchanged until step 5.

### Day 10 step 2 record

**21 December 2026. Day 10 step 2 complete.** Codex built a [side-by-side ranking CLI](docs/ARCHITECTURE.md#comparing-bm25-and-dense-rankings) on `feat/hybrid-search`. It checks the local chunks against the selected pgvector source and shows all BM25 and cosine ranks. The [book drop example](docs/REVISION.md#day-10-step-2) ranked equipment first with BM25 and second with dense retrieval. The normal graph still retrieves three passages. All 229 tests passed with pgvector enabled. No independent learner assessment today. Next is step 3, implement reciprocal rank fusion using source and chunk index, with a zero contribution from a missing rank. Keep graph integration for a later step.

### Day 10 step 1 record

**21 December 2026. Day 10 step 1 complete.** Codex added [local BM25 search](docs/ARCHITECTURE.md#local-bm25-search) on `feat/hybrid-search`, branched from Day 9 commit `36b645e`. SQLite FTS5 ranks the same four recursive library chunks in memory. In the [sample comparison](docs/REVISION.md#day-10-step-1), BM25 ranked the equipment policy first for “book drop” and dense retrieval found it for “borrowed computer”. The answer graph is unchanged. All 222 tests passed with pgvector enabled. No independent learner assessment today. Continue one step at a time as on Day 9. Next is step 2, build a repeatable side-by-side comparison of BM25 and dense rankings by source and chunk index before combining them with reciprocal rank fusion.

### Day 9 record

**21 December 2026. Day 9 complete.** The [architecture review](docs/REVISION.md#day-9-step-8) covers the retrieval limit, evidence checks and worker retry boundary on `feat/agentic-rag`. All 217 tests passed with pgvector enabled. The saved benchmark replayed offline. The isolated FastAPI and Celery check completed with a line 13 citation and removed its test resources. The live check used a temporary 60-second model timeout. No independent learner assessment today. Next is Day 10, BM25 and hybrid search. Start by ranking the same library chunks with BM25 and compare the top results against dense retrieval before combining them.

### Day 9 step 7 record

**21 December 2026. Day 9 step 7 complete.** Codex added a [paired benchmark](docs/REVISION.md#day-9-step-7) on `feat/agentic-rag` with [offline replay](docs/ARCHITECTURE.md#comparing-retrieval-strategies). The single-search baseline uses each run's first pass. One retry recovered both known misses, improving correct outcomes from 4/6 to 6/6 while adding 77% more tokens. One output-limit failure was recorded and the case rerun. Completed calls reported zero cost with a temporary 60-second timeout. All 217 tests passed with pgvector enabled. No independent learner assessment today. Next is step 8, review the Day 9 changes and finish the branch checks and Git handoff.

### Day 9 step 6 record

**21 December 2026. Day 9 step 6 complete.** Codex added [per-run usage tracing](docs/REVISION.md#day-9-step-6) on `feat/agentic-rag`. The CLI reports search timings, individual model calls, totals and elapsed graph time. The worker result schema stays the same. The live reading-club question recovered the loan answer after two searches and three model calls (3,675 tokens, 23.922 seconds). The overdue-laptop question abstained after one search and one review (1,468 tokens). Both reported zero cost with a temporary 60-second timeout. All 211 tests passed with pgvector enabled. No independent learner assessment today. Next is step 7, benchmark the single-search and bounded retry paths on the same questions. Compare answer quality, call counts, tokens and latency. Account for model variation and first-load overhead.

### Day 9 step 5 record

**21 December 2026. Day 9 step 5 complete.** Codex added a [check for repeated passages](docs/REVISION.md#day-9-step-5) on `feat/agentic-rag`. Two searches for an overdue laptop charge returned the same passages. The live graph skipped the second review and abstained after one model call, with 2,338 tokens and zero reported cost under a temporary 60-second timeout. All 208 tests passed with pgvector enabled. No independent learner assessment today. Next is step 6, review cumulative usage across the different paths. Step 4 already sums tokens, cost and model latency. Use the trace to make the number of searches and model calls easy to compare before benchmarking.

### Day 9 step 4 record

**21 December 2026. Day 9 step 4 complete.** Codex added a [bounded retrieval loop](docs/REVISION.md#day-9-step-4) on `feat/agentic-rag`. It permits two searches, skips repeated wording after case and whitespace normalization and sums usage across reviews and drafting. The live reading-club question initially abstained despite retrieving the loan rule. After clarifying the review prompt, a rerun recovered the line 13 answer on the second search. The late-fee run stopped after two searches. Live runs reported zero cost with a temporary 60-second timeout. All 202 tests passed with pgvector enabled. No independent learner assessment today. Next is step 5, detect when a different query returns the same passages and skip the redundant review. Keep the current two-search limit.

### Day 9 step 3 record

**21 December 2026. Day 9 step 3 complete.** Codex added [query reformulation](docs/REVISION.md#day-9-step-3) in the existing evidence review request on `feat/agentic-rag`. The CLI trace showed “Late fee for returning a laptop kit” before abstaining. The loan question returned seven days with a line 13 citation. Both live runs reported zero cost with a temporary 60-second timeout. All 199 tests passed with pgvector enabled. No independent learner assessment today. Next is step 4, route an insufficient review with a useful suggestion back to retrieval for one more search. Preserve the original question, stop when no suggestion exists and keep usage accurate across calls.

### Day 9 step 2 record

**21 December 2026. Day 9 step 2 complete.** Codex added [evidence evaluation before drafting](docs/REVISION.md#day-9-step-2) on `feat/agentic-rag`. The live loan question returned seven days with a line 13 citation. The late-fee question stopped after evaluation. Both runs reported zero cost with a temporary 60-second timeout. All 193 tests passed with pgvector enabled. No independent learner assessment today. Next is step 3, reformulate the search query when evidence is insufficient while preserving the original question. Add the retry loop in a later step.

### Day 9 step 1 record

**21 December 2026. Day 9 step 1 complete.** Codex added internal search query and history fields on `feat/agentic-rag`. The graph still runs a single search. A test supplied an alternate query and verified that history appended both searches while the original question reached the model. All 36 focused tests passed offline. [Revision notes](docs/REVISION.md#day-9-step-1) explain the reducer. Next is step 2, evaluate whether the passages answer the original question. Continue one step at a time.

### Day 8 record

**21 December 2026. Day 8 complete. Next is Day 9 agentic RAG.** Codex implemented a LangGraph StateGraph shared by the CLI and Celery. The [live trace](docs/ARCHITECTURE.md#langgraph-routing) verified the line 13 loan answer and the late-fee abstention. The worker saved the cited answer. All three live calls reported zero cost with a temporary 60-second timeout. All 185 tests passed with vector tests enabled. No independent learner assessment today. The learner asked how HNSW is used. The four-row query plan sorted by cosine distance after a primary key lookup. HNSW performance benchmarking remains open. [Revision notes](docs/REVISION.md#day-8-langgraph) cover state, nodes and branching. Next, add a bounded query reformulation path, keep the original question, track total usage across attempts and test that the graph stops when no new evidence is available.

### Day 7 record

**21 December 2026. Day 7 complete. Next is Day 8 LangGraph.** Codex added [grounded question answering](docs/ARCHITECTURE.md#grounded-answers) to the CLI and worker. A live loan question returned seven days with an exact quote on line 13. A late-fee question returned no answer with no citations after a connection failure and a manual rerun. The isolated worker check exited early once and passed on rerun with a 60-second timeout override. The cause of the early exit remains unknown. All 179 tests passed with pgvector enabled. No independent learner assessment today. Keep sessions build-first. [Revision notes](docs/REVISION.md#day-7-grounded-answers) explain why an exact quote does not prove the conclusion. Next, turn retrieval, answer drafting and citation validation into LangGraph nodes with an explicit insufficient-evidence branch.

### Day 6 record

**20 December 2026. Day 6 complete. Next is Day 7 grounded answers with citations.** Codex implemented [local Model2Vec embeddings and pgvector search](docs/ARCHITECTURE.md#local-vector-search) using the LangChain Embeddings interface. The separate vectors service on 5433 holds four recursive library chunks. The [four test questions](docs/REVISION.md#day-6-embeddings-and-pgvector) retrieved the correct top passage. All 166 tests passed with vector testing enabled and the cached model offline. No independent learner assessment today. Keep the build-first format. Reuse the stored chunks, include source and line references, and test an unanswered question. A similarity score alone cannot establish that a passage answers the question.

### Day 5 record

**20 December 2026. Day 5 complete. Next is Day 6 embeddings and pgvector.** Codex built an offline LangChain loader for UTF-8 Markdown and plain text. The [comparison](docs/REVISION.md#day-5-document-loading-and-chunking) yielded three fixed and four recursive chunks. The recursive Sunday section preserved “Over 400” at lines 7–9. All 158 tests passed including coverage, repeated text, Unicode and Windows line endings. No independent learner assessment today. Keep the build-first format. Next, check local pgvector availability and choose a free embedding path for the four recursive library chunks. No embeddings or database changes yet.

### Day 4 record

**20 December 2026. Day 4 complete. Next is Day 5 document loading and chunking.** Codex implemented and ran [interactive streaming](docs/ARCHITECTURE.md#interactive-streaming) with LangChain callbacks and FastAPI SSE. A free GLM-5.3 request produced 25 text chunks, 491 tokens, zero reported cost and 11.74 s server TTFT over 12.86 s total. All 147 tests passed including simulated disconnect and timeout. No independent learner assessment today. [Revision](docs/REVISION.md#day-4-streaming) covers why chunks and tokens differ. Next, load one local document, preserve source metadata and compare chunk boundaries. Keep the build-first format.

### Day 3 step 6 record

**20 December 2026. Day 3 complete. Next is Day 4 streaming, callbacks and usage.** Codex added two LangChain workflows alongside the raw OpenRouter adapter. Both completed through FastAPI TestClient, real Beat and worker processes, Redis and PostgreSQL. Attendance returned 401 in one request (864 tokens, 7.00 s). The first extraction failed a combined response check, so the precise cause is unknown. The rerun preserved the strict lower bound and six-week duration (994 tokens, 11.42 s). Both successful calls reported zero cost. All 138 tests passed. See [quick revision](docs/REVISION.md#day-3-step-6) and [demo](docs/ARCHITECTURE.md#langchain-tasks). No independent learner assessment today. Keep the lessons build-first and reserve quizzes for interview sessions.

### Day 3 step 5 record

**20 December 2026. Day 3 step 5 complete.** Codex implemented one read-only attendance tool and ran it via OpenRouter. Two free requests returned a validated call and a final explanation of the minimum of 401. All 59 unit tests passed. [Tool notes](docs/REVISION.md#day-3-step-5) cover the boundaries. Next is step 6, integrating the workflow with AgentForge's worker and testing it offline. Keep teaching through small working examples.

### Day 3 steps 3 and 4 record

**20 December 2026. Day 3 steps 3 and 4 complete.** Codex implemented structured requests and local validation and ran two free GLM extractions. The first returned at_least for “over 400”. The second returned greater_than after clearer definitions and a prompt example. The sample check independently catches the first error. All 45 unit tests passed. See [revision notes](docs/REVISION.md#day-3-steps-3-and-4). Next is one controlled tool call with validated arguments, followed by worker integration. Keep the build-first format.

### Day 3 step 2 record

**20 December 2026. Day 3 step 2 complete.** Generated the schema offline with `uv run python -m scripts.preview_schema`. All 10 extraction tests passed. Step 3 is to request structured output for the library report from a compatible free model. No live extraction yet.

### Day 3 step 1 record

**20 December 2026. Day 3 step 1 complete.** Codex added LibraryReport and VisitorCount in app/llm/extraction.py. All 41 unit tests passed. No live extraction yet. Next, send the schema and Day 2 report to a free model, parse the response and compare facts against the source. Continue one implementation step at a time.

### Day 2 record

**20 December 2026. Day 2 experiment complete. Next is Day 3 structured output.** Codex implemented and ran four free requests on one pinned model. All 31 unit tests passed. [Review the comparison](docs/REVISION.md#day-2-prompt-experiment). Zero-shot covered the required facts with 92 input tokens versus 201 with examples. No independent learner assessment today. Avoid inferring a general sampling effect from one run. Next, extract and validate the library decision, date and visitor count while preserving the lower bound. Keep the build-first format.

### Day 1 record

**20 December 2026. Day 1 implementation verified.** Build first, keep revision short and reserve interview questions for dedicated sessions. See [architecture](docs/ARCHITECTURE.md) and [revision](docs/REVISION.md).

The learner identified provider coupling and event loop closure. Codex implemented the adapter, tests and live check. The prior suite passed 86 tests. The live FastAPI TestClient, Beat and Celery run returned a one-sentence library summary via nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free in 25.92 seconds including polling. Provider latency was 2447 ms, 193 tokens, zero reported cost. Independent timeout explanation remains unassessed. Revisit the difference between a read timeout and a total deadline during streaming.

### Original session plan (superseded by update above)

**Next lesson: Day 1 of the revised 21-study-day plan — run one real LLM task through AgentForge.** The distributed backend works with a simulated processor. The learner explicitly asked to move from extended theory to applied AI interview preparation. Keep the first session focused on one working request.

**Last unanswered question:** “Which LLM providers do you currently have API access to?” Options discussed were OpenAI, Gemini, Anthropic, Groq, OpenRouter, Ollama, or none yet. No provider, model, budget, or GPU was confirmed. Ask for the provider name only. If local inference is relevant, follow up about GPU model and VRAM. Keep credentials out of chat, Git, and this file.

**Last completed discussion:** MHA, MQA, GQA and KV cache trade-offs. The learner then asked whether the lessons were drifting. We reviewed progress and switched plans. The 8B-model GPU capacity exercise, PagedAttention and vLLM are parked. Earlier handoffs at pytest isolation and heartbeat Step 42 have been superseded.

### First session checklist

- [ ] Agree on one available provider and a small, affordable summarization example. If access is unavailable, use a fake client for the contract test and leave live inference unchecked.
- [ ] Trace [task creation](app/services/task.py) → [publisher](app/services/publisher.py) → [worker](app/workers/tasks.py) → [execution](app/services/execution.py). Have the learner identify the point where a network call can run without an open database transaction.
- [ ] Replace the simulated path for one task type with an async provider call. The claim currently returns input and retry fields only. Pass through task type and any needed validated configuration explicitly. Handle client cleanup, timeout, and retryable versus permanent failures. Preserve cancellation, token checks and outbox scheduling.
- [ ] Test success and failure with a fake provider. Update tests or the verification script that expect the current echo output. Keep normal test runs free of paid requests.
- [ ] With access confirmed, submit one task through `POST /tasks`, poll `GET /tasks/{id}`, and inspect a real result. Record model, latency and token usage where available. Stop there and let the learner explain the flow.

**Day 1 completion evidence:** a working request, a reproducible test, and an independent explanation of what happens on provider timeout. None is recorded yet for real inference.

## Goals and mentoring preferences

The goal is interview readiness for Applied AI, LLM, agentic AI and AI-focused backend roles in Nepal and international remote markets. The learner wants to design, implement, debug and defend a system under interview questioning. AgentForge is the portfolio project.

Earlier notes report professional experience with multilingual and multi-tenant RAG, document ingestion, RBAC, LangChain, MCP, scheduling integrations, AI tutoring and software-generation agents. Genesis and LLMatica are useful interview examples. The learner reported latency and embedding-cost improvements of about 30% and 40% on different projects. Verify baselines, measurements and personal ownership before using those numbers in an interview. Prior exposure matters even when AgentForge has no implementation yet.

- Teach in the shared IDE. Use real files and small traces. Earlier preference was Windows CMD. The current agent shell is PowerShell. Label shell-specific commands.
- Ask one open-ended question at a time. Correct specific errors immediately. If using multiple choice, vary the answer position. The learner noticed a strong bias toward B.
- “Check” means inspect the current code and explain findings. “Do it” means implement and verify the agreed change. “Let's go” means continue from the current checkpoint. Separate guided work from independent work.
- Favor bounded lessons and interview scenarios. Skip low-value from-scratch exercises unless requested. The BPE exercise was deliberately set aside. Avoid long chains of new theory questions after the lesson objective is met.
- Latest proposed split was 50% implementation, 25% interviews, 15% theory and 10% revision. Earlier schedules assumed different daily hours. No fixed daily commitment is confirmed.

## Mastery assessment

These are judgments from available answers and code reviews. **Mastered** means the learner independently explained or repeatedly applied a specific idea at the level tested. **Practiced** means some independent success with gaps or prompting. **Studied** means covered in a lesson or earlier notes with insufficient independent evidence. **Implemented** describes the repository and can include substantial assistant work. No broad subject has been certified by a formal exam.

### Mastered within the tested scope

| Skill | Evidence from the learner |
| --- | --- |
| Stable operation identity | Explained why a task ID survives retries while execution tokens change. Recognized that a database guard alone cannot prevent duplicate external charges. |
| Transaction boundaries and recovery | Explained why task and event inserts must roll back together, why updates belong inside the locking transaction, and why a released savepoint still depends on the outer commit. |
| Work eligibility versus dispatch | Identified that a crashed task needs another broker message and that an early retry can leave a due task with no future delivery. |
| Raw vector storage arithmetic | Correctly computed 61.44 GB, 614.4 GB and 153.6 GB across three examples, then 48-byte PQ codes and 2.4 GB total. |
| Training versus inference | Distinguished shared weights from input-dependent Q/K/V. Explained why a correction in chat does not update model parameters and why masked training positions run in parallel while generation depends on earlier outputs. |
| Padding and streaming | Chose length bucketing, calculated 1,320 pad tokens correctly, and explained why streaming improves perceived latency without inherently shortening generation. |

### Practiced, still worth testing independently

- **Async supervision.** Recognized independent coroutines and chose `FIRST_COMPLETED`. During implementation, moved the wait inside `try`, removed duplicate processing and added cleanup. Needed help choosing the correct result, handling simultaneous completion and avoiding exception masking.
- **PostgreSQL concurrency.** Implemented expired-task selection with `SKIP LOCKED`. Added the missing ID tie-breaker. Recognizes partial indexes and immutable predicates. Recheck lock behavior and row eligibility under contention.
- **Retrieval.** Correctly ranked small vectors under three metrics, recognized semantic intent, picked a valid search setting from a benchmark and proposed batching a cross-encoder. Needs practice explaining metric equivalence, tuning order and recall limits.
- **Attention and inference.** Correctly tracked several matrix shapes and KV head reductions. Needs practice deriving scaling, explaining masks, distinguishing weights from activations across layers and estimating GPU capacity with units.
- **System design.** Recognizes overloaded queues and proposes horizontal scaling. Needs independent practice quantifying throughput, headroom, backpressure and trade-offs under sustained overload.

### Studied or covered with guidance

| Area | Coverage and remaining evidence |
| --- | --- |
| Python | Earlier sessions covered object identity, aliasing, mutation, copying, closures, late binding, decorators, generators, context managers, OOP and SOLID. No recent independent assessment of the full set. |
| Concurrency and HTTP | GIL, threads versus processes, event loops, tasks, task groups, locks, semaphores, bounded queues, timeouts, HTTPX pooling and client reuse. Revisit with the real provider client. |
| API design | FastAPI routing, validation, dependency scope and overrides, yield cleanup, lifespan, middleware, HTTP errors, exception specificity, background tasks and layered architecture. Implementation exists for a subset. |
| Data systems | SQLAlchemy engine/session lifecycle, ACID, isolation, optimistic and pessimistic locking, indexes and query plans. Redis data structures, TTL, cache-aside, stampedes, Pub/Sub, Streams, consumer groups and shared token buckets with Lua. Redis rate limiting is still a design topic here. |
| Testing | pytest discovery, fixtures and scopes, teardown, TestClient, parametrization, mocks, async tests, rollback and race tests. The project exercises many of these. Independent fixture design, coverage analysis and profiling remain unassessed. |
| Tokenization | OOV, word/character/subword trade-offs, BPE learning and inference, tokenizer/model compatibility, multilingual token costs and context limits. The local ignored file `learning/tokenization/bpe.py` contains stubs and a pair demonstration. |
| Retrieval systems | Token versus contextual embeddings, similarity metrics, exact versus ANN recall, HNSW, IVF, K-means, scalar/binary/product quantization, oversampling, bi-encoders and cross-encoders. No AgentForge retrieval pipeline or measured benchmark yet. |
| Transformers | Embedding lookup, initialization, gradients, cross-entropy, Q/K/V projections, scaled dot-product attention, softmax, causal masks, weighted values, teacher forcing, MHA/MQA/GQA. A full transformer implementation, positional encoding and a deeper feed-forward/residual walkthrough remain unverified. |
| Serving | Static, dynamic and continuous batching, padding, prefill, decode, TTFT, TPOT, KV and prefix caching, GPU utilization, throughput and queueing. FlashAttention, PagedAttention and vLLM were introduced at a high level. |

## Quiz record and correction notes

First attempts are preserved where available. A correct choice records recognition. A correction is still open until the learner can apply it to a fresh example. Counts below refer to individual exercises. There was no standardized cumulative exam.

### Backend and reliability

| Exercise | Performance and correction |
| --- | --- |
| Heartbeat ends before processing | Correct that processing continues independently. Correctly chose `asyncio.wait(..., FIRST_COMPLETED)`. It returns sets, may report both children done, and neither cancels pending tasks nor propagates child errors automatically. |
| Cancellation | Initially thought cancellation immediately frees resources and a caught cancellation still terminates the task. `cancel()` requests cancellation. Await cleanup. Swallowing `CancelledError` can allow normal completion. Correctly recognized its `BaseException` ancestry after prompting. |
| Child failure | Chose `cancel()` to retrieve a failure. Use `result()` on the completed child inside the protected `try`. A result read in `else` bypasses those handlers. A return inside `try` still runs `finally`. |
| Retries and races | Earlier notes record confusion over retry count, total calls and logical cancellation. A budget of zero still permits the initial attempt. Three retries allow four attempts. The project uses the old count in `min(2 ** (count + 1), 60)`, giving 2, 4, 8 seconds. Cancellation cannot undo a completed external request. |
| Locks and ownership | Initially credited row locks alone and later expected competing publishers to wait. Conditional update predicates reject duplicate claims. `SKIP LOCKED` skips conflicting row locks. Clearing an execution token revokes stale ownership. Each successful claim gets a fresh token even on the same worker. |
| Outbox | Correctly chose at-least-once reasoning, understood why a delayed event needs `available_at`, selected the partial index and explained why published rows cease to qualify. Chose the string `"NULL"` once. SQLAlchemy uses `.is_(None)`. |
| Savepoints | Chose per-task isolation and correctly predicted that loss of the outer transaction rolls back released savepoints. Recognized quarantine as a response to repeated poison events. Quarantine remains unimplemented. |

### AI and quantitative reasoning

| Exercise | Performance and correction |
| --- | --- |
| OOV and BPE | Identified information loss through a shared unknown token. Suggested lemmatization, which loses distinctions such as tense. First pair counts were incorrect. Second round was **4/5**, with the right next merge. After merging `es`, `(w,e)` falls from 8 to 2. Stopped the unseen-word trace early. All four merges yield `low + est`. |
| Token economics | Recognized context overflow and higher costs. For 5× sequence length the quadratic component is 25×, not 5,000×. Nepali fragmentation depends on vocabulary coverage and encoding. A replacement tokenizer must remain compatible with the model's learned ID mapping. |
| Similarity | **3/3 ranking choices** on the two-document example. Direction and magnitude explanations were mixed. Cosine measures direction, dot product also depends on magnitude, and Euclidean distance depends on both. Unit vectors have norm 1, pairwise distances 0–2 and squared distance `2 − 2 cos θ`. All three give equivalent exact rankings on normalized vectors. |
| HNSW | Correctly chose `ef_search=100` for 28 ms and 96% recall. Later proposed raising `M` first with only 5 GB spare and a 12-hour rebuild. With latency headroom, benchmark query-time breadth first. Compare ANN results against exact neighbors separately from human relevance labels. |
| IVF | Answered 10,000 and 10%. With 10M vectors, 1,000 equal lists and 10 probes, scan about 100,000 vectors or 1%. Correctly predicted the recall/latency direction and the cost of missing a cluster. IVF-Flat stores full vectors. Weekly inserts alone do not require retraining. |
| Quantization | For 50M vectors of 768 FP32 dimensions and 48 groups, got 153.6 GB, 16 dimensions/group, 48 bytes and 2.4 GB correct. Omitted 64× compression. PQ retains per-vector centroid IDs and shared codebooks. Compression can change rankings. Exact reranking needs originals and cannot recover an absent candidate. |
| Reranking | Good intuition on joint attention and compute cost. Both encoders can use attention. A cross-encoder lets query and document tokens interact directly. Sequential 100 × 5 ms is 500 ms, not 5,000. Proposed batching and concurrency appropriately. |
| Serving | Correct bucketing and padding calculation. Initially attributed OOM mainly to padding. Activations and attention buffers grow even with equal lengths. Correctly identified overload at 5,000 requests/s. Rehearse 32 requests per 40 ms = 800/s, seven ideal replicas or eight at an 80% target. |
| QKV and training | **3/3** on fixed weights, varying activations and no automatic learning from user corrections. Previously thought seven token rows shrank the weight matrix. `(7,4096) @ (4096,4096)` gives seven output rows. |
| Attention | Correct score shape. Arithmetic slip on `4096² = 16,777,216`. Scaling by `√d_k` controls score variance and softmax saturation. Correctly identified future leakage and masking, then chose zero logits. A forbidden logit needs `−∞` since `exp(0)=1`. **3/3** on output shape, parallel teacher forcing and sequential decoding. |
| KV cache | Explained reuse of earlier K/V but assumed arbitrary users could share a cache. Only compatible identical prefixes can safely reuse entries. Longer context increases cache size and per-step reads. TTFT, TPOT and streaming intuition was sound. Prompt optimization needed guidance. |
| MQA and GQA | Correctly predicted 32× KV reduction, gave `2/32 GiB` (64 MiB) and proposed grouping. Shared KV projections can constrain representation. Queries independently compute attention distributions. |

**Recurring pattern:** strong qualitative failure reasoning, with more mistakes in unit conversions, changing denominators, and translating intuition into precise mechanisms. Use one short estimation or code trace inside a practical lesson. Ask for units and a sanity check. Avoid another long math detour.

## Project evidence

The [developer handover](docs/HANDOVER.md) contains setup, API examples, a code map, SQL diagnostics and operating instructions. It is a local companion document at this snapshot. The original web plan mentioned Python 3.12. [Current project metadata](pyproject.toml) requires Python 3.15 or newer.

| Area | Current implementation |
| --- | --- |
| API and persistence | [Routes](app/api/routers/tasks.py) create, retrieve, list and cancel tasks. PostgreSQL is authoritative. Health probes check the API and dependencies. Redis carries Celery messages. |
| Durable requests | Creation, execution retries and expired-lease recovery each persist task state and the execution request together. [Outbox repository](app/repositories/outbox.py) handles ordered claims with row locking, lease checks and token-protected finalization. |
| Execution | [Execution](app/services/execution.py) claims a pending or due retry, starts processing and a [heartbeat](app/services/heartbeat.py), prioritizes lost ownership, and cleans up both children. Final writes check status and token. Processing still sleeps ten seconds and echoes input. |
| Recovery and publishing | [Recovery](app/services/recovery.py) uses per-task savepoints. [Publisher](app/services/publisher.py) claims one event at a time, sends outside transactions and records success or backoff. [Beat](app/infrastructure/celery_app.py) schedules publishing every 5 seconds and recovery every 30 seconds. |
| Evidence of participation | The learner edited heartbeat supervision and expired-task selection and iterated on feedback. The assistant completed supervision fixes and implemented significant portions of the tests, outbox, recovery, publishing, scheduling and retry migration. Explaining or rebuilding these independently remains a separate assessment. |

### Recorded verification

- Commit `f96c73f` was pushed and verified against `origin/main` in the earlier session. Migration `44e3c011a1f8` was applied to development and test databases. No migration is needed merely to resume studying.
- Historical runs include 16 execution tests, four recovery tests, 25 publisher/recovery/unit tests, 34 API/publisher tests and later 22 execution/publisher tests. These overlap across revisions. Do not add the counts.
- [Live pipeline verification](scripts/verify_pipeline.py) used real PostgreSQL, Redis, Celery worker and Beat with an isolated schema and Redis prefix. Three tasks completed and four events were published. The test injected one retryable failure and seeded an expired lease. The underlying workload was simulated. Some periodic jobs expired behind long jobs on the solo worker.
- On 20 December, `pytest --collect-only -q` collected **76 tests**. This snapshot did not rerun the full suite. Integration fixtures delete rows in the designated disposable test database. Follow the handover before testing.

### Known limits and deferred work

- Broker redelivery and retries can repeat external effects. Use provider-supported idempotency and stable operation keys where possible. A publication token only guards database finalization. A lost message after confirmed publication can leave a pending task stranded.
- Task finalization checks token and running status without an explicit lease-expiry condition. Heartbeat database exceptions can enter the generic failure path. Revisit clock consistency, expired rows with missing leases and stale-worker races during reliability review.
- Retry limits currently come from the task model. The settings for maximum retries and LLM timeout are not fully wired. API responses do not expose every internal retry/lease field.
- Pending engineering work includes queue separation, poison-event quarantine, retention, profiling, tracing, authentication and tenant isolation. No claim of production readiness. Avoid letting these items displace the first AI task.

## Remaining roadmap

The **21 study days** are milestones with flexible timing. Days 1 through 8 have working implementations. LangChain starts on Day 3 and LangGraph on Day 8.

| Day | Focus | Evidence to produce |
| --- | --- | --- |
| 1 | Async LLM integration | One real task plus a fake-provider test |
| 2 | Prompt design and sampling | Reusable prompt templates and a small comparison |
| 3 | LangChain, structured outputs and tool calling | Validated Pydantic response and controlled tool call |
| 4 | Streaming, callbacks, timeouts and retry policy | Streaming path with latency, tokens and cost accounting |
| 5 | Document loaders and chunking | Reproducible document processing with source metadata |
| 6 | Embeddings and pgvector | Indexed chunks with a tested similarity query |
| 7 | RAG with LangChain | Grounded answer with citations |
| 8 | LangGraph | Stateful branching workflow |
| 9 | Agentic RAG and ReAct | Bounded retrieval loop with failure handling |
| 10 | BM25 and hybrid search | Compare dense, lexical and combined retrieval |
| 11 | Query transformation and reranking | Evaluate candidate recall and final ranking separately |
| 12 | RAG evaluation | Golden queries, retrieval metrics, faithfulness, latency and cost |
| 13 | Memory and persistence | Resume a conversation from a checkpoint |
| 14 | MCP | Working client and server with scoped tools |
| 15 | Multi-agent workflows | Demonstrate orchestration and justify the extra complexity |
| 16 | Guardrails | Test untrusted documents and permission boundaries |
| 17 | Observability | Trace an AI request and evaluate regressions |
| 18 | Fine-tuning, LoRA and QLoRA | Small experiment if resources permit, with a baseline |
| 19 | AI system design | Timed architecture interview with trade-offs |
| 20 | Deployment and portfolio | Runnable demo, deployment notes and measured results |
| 21 | Mock interviews | Reassess weak areas and update this record |

**Parallel interview track.** The original target was 20–25 DSA problems spanning hashing, sliding windows, two pointers, binary search, prefix sums, monotonic stacks, heaps, intervals, trees, graphs and dynamic programming. No reliable completion count is available. Practice complexity explanations and designs for conversational AI, multi-tenant RAG, ingestion, agent orchestration and rate limiting. Revisit networking, consistency, circuit breakers, bulkheads, query plans, CPU/memory profiling and coverage as interview gaps. Continue applications alongside study. Historical targets of 25 Nepal and 40 remote applications were goals only.

**Parked inference exercise.** The last unanswered technical exercise used an 8B-parameter FP16 model, 24 GiB GPU, 32 layers, 32 query heads, 8 KV heads, head dimension 128 and 8,192 tokens. Questions covered weight memory, KV bytes per sequence, concurrency, weight-only INT8 and dynamic allocation. Resume during serving revision if useful.

## Sources and maintenance

This record combines the accessible mentoring conversation through 20 December, the 15 December `AgentForge_Continuation.md` in Downloads (including its earlier master plan), the local handover, Git history, code, tests and prior verification output. No additional matching learning records surfaced in the connected Drive search. Separate chats without accessible content are outside this record. Earlier percentage estimates were informal curriculum estimates. Missing evidence means unassessed.

After each session, update the top checkpoint first. Record the date, independent answer or implementation, assistance received, test or benchmark evidence, one remaining misconception and the next unanswered question. Keep personal assessment notes local unless deliberately shared.
