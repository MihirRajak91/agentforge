# Day 1 revision

**What did we build?** A background task that turns a document into one sentence. [Trace the request](ARCHITECTURE.md) when you need to change it.

| Symptom or decision | What to remember |
| --- | --- |
| HTTP 200 with no answer | Check finish_reason and content. Our first standalone call exhausted 256 tokens on reasoning. Retrying unchanged can waste another request. |
| Heartbeats stall | Awaiting HTTP lets the loop run other coroutines. The request may still occupy a connection. |
| Provider times out | HTTPX limits individual waits. asyncio.timeout bounds the whole call. The service schedules a bounded retry through the outbox. |
| Duplicate inference | A local timeout can leave remote work running. An execution token protects the database result but cannot prevent a second provider charge. |
| Swapping providers | A compatible async generate method satisfies the Protocol. Inject a fake for tests. |
| Unknown cost | None means unreported. Zero means the provider reported no charge. |

## Evidence from 20 December 2026

The live demo took 25.92 seconds from submission to observed completion, including startup and polling. The provider call took 2.45 seconds. The free NVIDIA model used 65 prompt and 128 completion tokens at zero reported cost. The summary preserved the trial duration, attendance and board decision.

For Day 2, compare two prompt templates on the same report. Record the selected model because model changes can affect the comparison.

## Day 2 prompt experiment

Run `uv run python -m scripts.compare_prompts` to send four sample requests using the same free NVIDIA model. The [templates](../app/llm/prompts.py) set the rules in a system message and put the report in the final user message. The [experiment](../scripts/compare_prompts.py) adds two example user and assistant pairs for few-shot prompting. It leaves the worker prompt unchanged.

On 20 December 2026 we used `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`. All four calls reported zero cost. Each row is one observation on the same library report. The goal was one sentence within 25 words, leading with the decision and preserving dates, duration and attendance.

| Change from baseline | Temperature | Top-p | Input tokens | Completion tokens | Seconds | Observations |
|---|---:|---:|---:|---:|---:|---|
| Zero-shot baseline | 0.2 | 1.0 | 92 | 338 | 6.57 | Preserved all key facts and student detail |
| Two examples | 0.2 | 1.0 | 201 | 421 | 6.16 | Named the library explicitly, awkward final phrase |
| Higher temperature | 0.9 | 1.0 | 92 | 1613 | 29.28 | Appended an unwanted word count |
| Lower top-p | 0.2 | 0.8 | 92 | 417 | 7.40 | Omitted that most visitors were students |

### Outputs in table order

1. The board voted to keep Sunday hours through June’s end after a six‑week trial attracting over 400 mostly student visitors.
2. The board voted to keep Sunday library hours through June’s end after a six‑week trial with over 400 visitors mostly students.
3. The board voted to keep Sunday hours through end of June after a six-week trial with over 400 visitors, mostly students. (22 words)
4. The board voted to keep Sunday hours through the end of June after a six‑week trial with over 400 visitors.

Temperature changes how strongly sampling favors likely tokens. Top-p limits sampling to a set of likely tokens reaching the chosen cumulative probability. Compare each variant with the baseline. One run per setting cannot establish a reliable speed or quality difference. Completion tokens can include reasoning, so a short answer can still take a long time.

Keep the zero-shot prompt as a baseline for this report. The examples added 109 input tokens without improving coverage of the required facts. For Day 3, validate the decision, end date and attendance as separate fields. Preserve the distinction between over 400 and exactly 400.

## Day 3 step 1

[LibraryReport](../app/llm/extraction.py) defines the expected fields. Use `LibraryReport.model_validate_json(raw_json)` to parse a model answer. The phrase "over 400" maps to count 400 and comparison greater_than. An exact count of 400 also fits the schema but contradicts the report. Check factual accuracy separately.

Run `uv run pytest tests/unit/test_extraction.py -q` for the offline examples.

## Day 3 step 2

Run `uv run python -m scripts.preview_schema` to see the output contract. Pydantic generates it from `LibraryReport.model_json_schema()`. Follow the visitors field's `$ref` to `$defs.VisitorCount` to find the allowed comparison values under `enum`. Keep validating replies locally because Python rules like trimming whitespace are absent from this schema.

## Day 3 steps 3 and 4

Run `uv run python -m scripts.extract_report` for one live call with the sample library report. The [client](../app/llm/openrouter.py) sends the generated schema in `response_format` and validates the returned JSON with the same Pydantic model. Malformed or incomplete output raises `PermanentTaskError`. The [demo](../scripts/extract_report.py) separately checks the known trial duration and attendance. The other facts were reviewed manually.

Both runs used `z-ai/glm-5.3:free` and reported zero cost. The first took 23.83 seconds and 1,302 tokens. It returned `at_least`, which allows exactly 400. After adding comparison definitions and an unrelated example, the second took 18.33 seconds and 1,545 tokens. It returned `greater_than`, which matches “over 400”. Both values passed schema validation. The offline regression test keeps this distinction visible even if the free router changes models.

## Day 3 step 5

Run `uv run python -m scripts.call_tool` for the live demo or `uv run pytest tests/unit/test_tools.py -q` for the offline tests.

1. The [client](../app/llm/openrouter.py) requests one tool call. The model supplies a name, call ID and JSON arguments.
2. [AttendanceCall](../app/llm/tools.py) accepts only `minimum_visitors` and parses the arguments into a strict VisitorCount. Python computes 401 for “over 400” and 400 for “at least 400”.
3. The client returns the result with the matching call ID, disables further calls and asks for the final sentence. Use the computed minimum for application logic. The sentence is an explanation.

In the live run, Nemotron 3.5 Lightning requested the calculation and Nemotron 3.5 Super VL explained the result. Together they used 992 tokens and reported zero cost. The demo checks the sample arguments and result. Valid arguments can still misrepresent a different source.

## Day 3 step 6

Start with [LangChainLibrary](../app/llm/langchain_library.py). The pipe operator passes the prompt template's messages to the configured model. Calling `ainvoke` runs the chain asynchronously.

| Operation | What LangChain handles | What AgentForge handles |
| --- | --- | --- |
| `with_structured_output(LibraryReport)` | Send the schema and parse the reply | Reject partial JSON, check the finish reason and store the report |
| `bind_tools([attendance_tool])` | Describe the Python tool and read the model's proposed call | Check the name, arguments and call count, then invoke the tool once |

The attendance workflow returns 401 directly. The earlier raw example used another model call to explain the result. Skipping that explanation saves one request regardless of framework. The worker owns the HTTP session and the task retry policy. [Run the demo](ARCHITECTURE.md#langchain-tasks).

## Day 4 streaming

[Run the live demo](ARCHITECTURE.md#interactive-streaming). LangChain's `astream()` yields answer chunks. FastAPI turns each nonempty text chunk into an SSE delta. A [per-request callback](../app/llm/streaming.py) measures time to first visible text and records provider usage. Continue reading after the finish reason because usage may arrive in a separate chunk.

The live example returned 25 text chunks and reported 468 completion tokens. Chunk boundaries and token boundaries differ. Use provider usage for accounting. Missing cost stays unknown and reported zero remains zero.

The server measured 11.74 seconds to first visible text and 12.86 seconds overall. The client saw its first text after 11.86 seconds, including request setup and delivery. Streaming let the reader start before completion. Retrying automatically after a partial answer could repeat text and incur another charge.

## Day 5 document loading and chunking

[Run the comparison](ARCHITECTURE.md#local-document-ingestion). Look for the words “Over 400” in the [source](examples/library.md#sunday-opening-hours). A retrieval system might present just one chunk to the model.

| Strategy | Chunks | Repeated characters | What a single chunk contains |
| --- | ---: | ---: | --- |
| Fixed width | 3 | 48 | Chunk 1 begins with “400 visitors” and omits “Over”. Chunk 0 ends mid-sentence. |
| Recursive | 4 | 0 | Chunk 1 keeps the section heading, “Over 400 visitors” and the board decision together on lines 7–9. |

Both runs used a 320-character limit and a 24-character overlap target. The recursive splitter could keep each section intact, so it repeated no text. These settings illustrate a boundary problem. Test retrieval quality on more questions before choosing sizes for larger documents.

## Day 6 embeddings and pgvector

[Run the demo](ARCHITECTURE.md#local-vector-search). Each document chunk and each question becomes a list of 256 numbers using the same local embedding model. PostgreSQL ranks nearby vectors by cosine distance. The displayed score is `1 - distance`. It measures similarity, not the probability that a passage answers the question.

| Question | First matching lines | Cosine similarity |
| --- | --- | ---: |
| How can I reserve a study space? | 1–5, study rooms | 0.4832 |
| How many people attended the weekend trial? | 7–9, Sunday hours | 0.4644 |
| What is the deadline for returning a borrowed computer? | 11–13, equipment | 0.4343 |
| What time is the monthly book discussion? | 15–17, reading club | 0.4810 |

The third question retrieved “Laptop loans last seven days” without using “laptop”. All four sample questions ranked the intended section first. This small check cannot establish a general confidence threshold or speed improvement from HNSW. PostgreSQL can choose a sequential scan on a tiny table.

The search CLI returns passages directly. Day 7 adds a separate answer step.

## Day 7 grounded answers

Compare the same two [library questions](ARCHITECTURE.md#grounded-answers) with `scripts.vector_search` and `scripts.ask`. Search finds similar text. The answer step decides whether those passages support a reply.

| Question | Observed result |
| --- | --- |
| How long can I borrow a laptop? | Seven days. The exact quote “Laptop loans last seven days.” appears on line 13. |
| How much is the late fee for a laptop? | No answer found. The equipment policy discusses laptops but gives no late fee. |

The [retrieval code](../app/rag/qa.py) numbers the top three passages. The model supplies an answer and quotes with passage numbers. Python checks for an exact match and counts newlines from the stored chunk's starting line. This narrows the citation from lines 11–13 to line 13.

Three cases matter when debugging. No indexed source is a setup error and skips the model. Missing evidence yields an unanswered result with no citations. A fabricated quote or an invalid passage number fails validation. Exact matching confirms where the quote came from. A person or an evaluator still has to check whether the quote supports the answer.

## Day 8 LangGraph

[Run both traced questions](ARCHITECTURE.md#grounded-answers). Both search the same library document and call the model once. The loan duration goes through `verify_citations`. The missing late fee goes through `abstain`.

| Concept | Where it appears in [graph.py](../app/rag/graph.py) |
| --- | --- |
| State | `QAState` holds the question, source, retrieved hits, draft, usage and result. |
| Node | Each function reads state and returns the fields that changed. |
| Edge | Retrieval leads to drafting. |
| Conditional edge | `route_draft` chooses a branch based on the presence of an answer and evidence. |
| Runtime context | `QAContext` supplies functions for this request. Tests substitute fakes. |

The decision happens after drafting. A similar passage may discuss laptops without mentioning a late fee. A claimed quote still needs to match the retrieved text. Run `uv run pytest tests/unit/test_qa_graph.py -q` to check the graph without making live calls.

## Day 9 step 1

In [QAState](../app/rag/graph.py), `question` keeps the user's wording, `search_query` holds the current search and `query_history` records completed searches. The retrieval node returns a one-item list for each search. LangGraph uses `operator.add` to concatenate it with the existing history. Count searches with `len(query_history)`.

At Step 1 the production graph searched once. The [alternate-query test](../tests/unit/test_qa_graph.py) now runs the full loop added in Step 4 and checks that drafting still answers “Can I take a computer home for a week?”

## Day 9 step 2

Cosine similarity can find the same laptop policy for two questions. [`evaluate_evidence`](../app/rag/graph.py) asks whether the passages contain the facts needed to answer the original question. The graph checks the reviewer's quotes and sends only the matching passages to the drafting model.

| Question | What the passage says | Live result |
| --- | --- | --- |
| How long can I borrow a laptop? | “Laptop loans last seven days.” | Two model calls. The answer cited [line 13](examples/library.md#L13). |
| How much is the late fee for a laptop? | No fee amount appears. | One model call. The graph stopped before drafting. |

An exact match proves the quote appears in the passage. The reviewer can still misjudge whether it answers the question. The graph checks citations again after drafting. Use the [trace commands](ARCHITECTURE.md#grounded-answers) to see both paths.

## Day 9 step 3

The [evaluator](../app/rag/qa.py) can use wording from the document to suggest another search during the evidence check. The sample library policy calls a laptop and its accessories a “kit”. In one live run the graph held these values after evaluation.

| Field | Value |
| --- | --- |
| `question` | How much is the late fee for a laptop? |
| `search_query` | How much is the late fee for a laptop? |
| `suggested_query` | Late fee for returning a laptop kit |
| `query_history` | Only the original question |

The policy never gives a fee, so the graph abstained. Only [`retrieve`](../app/rag/graph.py) appends to history. Run `uv run python -m scripts.ask --trace "How much is the late fee for a laptop?"` to see the suggestion. The model may phrase it differently or return no suggestion.

## Day 9 step 4

The [conditional edge](../app/rag/graph.py) from `evaluate_evidence` can now return to `retrieve`. Only the search wording changes. Both reviews and the draft use the original question.

> I am visiting the library on Sunday for reading club. How long may I borrow a laptop?

1. The first search returned reading club, study rooms and Sunday hours. None mentioned laptops.
2. The reviewer suggested “library laptop borrowing time limit”. The second search found the [loan policy](examples/library.md#L13).
3. The graph verified the quote “Laptop loans last seven days.” and returned a cited answer. Two reviews plus one draft used 3,182 tokens.

An earlier run found the policy but still abstained. We clarified how the evaluator should handle incidental plans. The free router also changed models between runs, so the improvement cannot be attributed to the prompt alone.

The late-fee example tried “laptop overdue fine” and abstained after two reviews. Even a new suggestion cannot override `MAX_SEARCHES = 2`. A missing or repeated suggestion stops the graph sooner. A worker retry after a provider error starts a separate graph run.

Run the [trace commands](ARCHITECTURE.md#grounded-answers) for a live comparison or `uv run pytest tests/unit/test_qa_graph.py -q` for deterministic examples.

## Day 9 step 5

[`route_evidence`](../app/rag/graph.py) checks whether the suggested query is worth trying. After the search, `route_retrieval` checks whether it found any new passage text. For a first search that returned A, B and C, the second search can take either path.

| Second search | Decision |
| --- | --- |
| B, C, A | Abstain. Only the order changed. |
| A, C | Abstain. Both passages were already reviewed. |
| B, C, D | Review B, C and D together. D is new. |

In a live run, “How much does the library charge for an overdue laptop?” and its rewrite both returned passages starting on lines 11, 1 and 7. The trace was `retrieve → evaluate_evidence → retrieve → abstain`. Two searches used one model call and 2,338 tokens. The model may choose a different rewrite on another run.

The check compares exact text. A paraphrase or whitespace edit counts as new. The [graph tests](../tests/unit/test_qa_graph.py) cover repeats, changed rankings, subsets and recovery with one new passage.

## Day 9 step 6

The [graph](../app/rag/graph.py) uses `usage: Annotated[dict, combined_usage]`. A reviewer or drafter returns the usage for **one call**. LangGraph applies the reducer to update the **running total**. The CLI reads the individual updates with `stream_mode="updates"`.

In one live [reading-club and laptop run](ARCHITECTURE.md#grounded-answers), the second search recovered the seven-day policy. The free router used three different models.

| Completed node | Tokens in this update | Running total |
| --- | ---: | ---: |
| First evidence review | 1,517 | 1,517 |
| Second evidence review | 1,621 | 3,138 |
| Draft answer | 537 | 3,675 |

Add the individual updates or read the final total once. Summing the running totals would count the first review three times. The two searches took 819 ms combined. Model calls took 23,044 ms and the entire graph took 23,922 ms. These timings describe one run.

Try `uv run pytest tests/unit/test_ask.py -q` for an offline example with three model calls and one missing cost. The [trace guide](ARCHITECTURE.md#reading-the-usage-trace) explains each timer.

## Day 9 step 7

The [six-question benchmark](ARCHITECTURE.md#comparing-retrieval-strategies) asks what the second search added. The single-search column uses the same first pass as the retry column. Both columns include drafting when the first review found enough evidence.

| Metric | One search | Up to two searches |
| --- | ---: | ---: |
| Correct outcomes | 4/6 | 6/6 |
| Correct cited answers | 2/4 | 4/4 |
| Correct abstentions | 2/2 | 2/2 |
| Initially missed facts recovered | 0/2 | 2/2 |
| Searches | 6 | 10 |
| Model calls | 8 | 13 |
| Tokens | 7,455 | 13,192 |
| Mean search plus model time | 9.24 s | 15.61 s |

The easy questions about reservation expiry and book selection were answered immediately. Two questions with distracting background details missed the laptop policy on the first search. The retry found the seven-day loan period and the technology desk return location. Both strategies abstained on the overdue fee and room capacity.

The capacity retry found no new text, so it added one local search and zero model calls. The fee retry triggered a second review costing 1,578 tokens and still produced no answer. Finding a different passage gives the model another chance, with no guarantee that the source contains the answer.

These six examples deliberately include two known retrieval misses. The 77% increase in tokens and 69% increase in mean time apply to this sample. The free router switched models. One loan request reached the output limit. The [saved run](examples/rag-benchmark.json) records that failure and uses the successful manual rerun for the comparison. The failed attempt's time and usage are excluded.

## Day 9 step 8

Follow the [graph diagram](ARCHITECTURE.md#langgraph-routing) from the original question to the saved answer. Three decisions control the work.

| Decision | Where to look | Example |
| --- | --- | --- |
| Did the search find new text? | [`route_retrieval`](../app/rag/graph.py) | The capacity retry returned the same passages, so the graph skipped another review. |
| Is there enough support to draft? | [`route_evidence`](../app/rag/graph.py) | The first laptop search missed the policy. A new query found it on the second search. |
| Does the draft have verifiable citations? | [`route_draft`](../app/rag/graph.py) and [`resolve_answer`](../app/rag/qa.py) | A blank draft returns no answer. A fabricated quote fails validation. |

An insufficient review can change the search query once within a graph run. A transient provider error can trigger a separate worker attempt starting from the original question. The two-search limit and reported usage apply to one graph run. Exact quote validation establishes that the source contains the words. Whether those words support the conclusion still requires judgment.

## Day 10 step 1

Run `uv run python -m scripts.bm25_search "book drop"`. Three of the four chunks contain “book”. Only the equipment policy contains “drop”, which helps it rank first. The [BM25 scorer](https://www.sqlite.org/fts5.html#the_bm25_function) considers how rare each term is across chunks, how often it appears within a chunk and how long that chunk is. Repetition helps less with each additional occurrence.

| Query | First BM25 match | First dense match |
| --- | --- | --- |
| `book drop` | [Borrowing equipment](examples/library.md#L13) | [Reading club](examples/library.md#L17) |
| `borrowed computer` | No matching terms | [Borrowing equipment](examples/library.md#L13) |
| `400 visitors` | [Sunday opening hours](examples/library.md#L9) | [Sunday opening hours](examples/library.md#L9) |

The policy says “Laptop loans last seven days.” The keyword search does not expand “computer” into “laptop” or “borrowed” into “loans”. Dense retrieval found the connection here. These are examples from the same four chunks. Run the [local search commands](ARCHITECTURE.md#local-bm25-search) or [offline tests](../tests/unit/test_bm25.py) to revisit them.

## Day 10 step 2

Run `uv run python -m scripts.compare_retrieval "book drop"` after [indexing the library](ARCHITECTURE.md#local-vector-search). Each row follows one passage through both rankings. Rank 1 means the best match for that method.

| Chunk | Passage | BM25 rank | Dense rank | Cosine |
| --- | --- | ---: | ---: | ---: |
| 0 | Study rooms | 2 | 3 | 0.2622 |
| 1 | Sunday opening hours | — | 4 | 0.0747 |
| 2 | Borrowing equipment | 1 | 2 | 0.2884 |
| 3 | Reading club | 3 | 1 | 0.2936 |

The [equipment policy](examples/library.md#L13) contains “outdoor book drop”. Only 0.0052 separates the top two displayed cosine scores, and the keyword ranking favors equipment. Try `borrowed computer` to see how the table handles a query with no keyword matches. A missing BM25 rank differs from a weak match.

The [comparison](ARCHITECTURE.md#comparing-bm25-and-dense-rankings) keeps both scores separate because they have different scales. The next step uses the two rank positions to combine the lists.

## Day 10 step 3

For “book drop”, the equipment policy and reading club each placed first in one list. The equipment policy won because its other rank was second while the reading club's was third.

[`reciprocal_rank_fusion`](../app/rag/fusion.py) uses each passage's position in each list. With `k = 60`, first place contributes `1/61`, second place contributes `1/62` and a missing match contributes zero.

| Final rank | Passage | BM25 + dense contribution | RRF score |
| ---: | --- | --- | ---: |
| 1 | Borrowing equipment | 1/61 + 1/62 | 0.03252247 |
| 2 | Reading club | 1/63 + 1/61 | 0.03226646 |
| 3 | Study rooms | 1/62 + 1/63 | 0.03200205 |
| 4 | Sunday opening hours | 0 + 1/64 | 0.01562500 |

Try `uv run python -m scripts.compare_retrieval "book drop" "borrowed computer"`. The second query has no BM25 matches, so the fused order follows the dense order. Repeat with `--rrf-k 1` to see the gap between the top two “book drop” scores grow. RRF scores express relative order within a query. They do not measure the probability that a passage answers the question.

## Day 10 step 4

The [hybrid retriever](../app/rag/hybrid.py) takes up to `candidates` passages from **each** search, fuses the lists, then keeps the first `limit` passages. Try the [two commands](ARCHITECTURE.md#hybrid-retrieval) with “book drop”.

| Candidates per method | BM25 list | Dense list | Fused outcome |
| ---: | --- | --- | --- |
| 1 | Equipment | Reading club | Each gets 1/61. Equipment comes first by chunk index. |
| 2 | Equipment, study rooms | Reading club, equipment | Equipment gets 1/61 + 1/62 and wins outright. |

With two candidates, four ranking entries refer to three distinct chunks. Setting `limit=1` still lets both rankings contribute to the winning score of 0.03252247. For “borrowed computer”, only dense retrieval found matches. The same equipment passage ranked first with 0.01639344.

## Day 10 step 5

[`LangChainLibrary.answer`](../app/llm/langchain_library.py) chooses a search function once per answer and passes it into the graph through `QAContext`. This keeps one set of rules for checking evidence, retrying and verifying quotes. The graph reads each hit's document. Dense hits keep their cosine similarity and hybrid hits keep their RRF score.

| Mode | First search | Retry |
| --- | --- | --- |
| `dense` (default) | Return up to three cosine matches. | Embed the new query and search the same source. |
| `hybrid` | Build the keyword index, fuse up to ten results per method and return up to three passages. | Reuse the keyword index and rerun both searches for the new query. |

In a [live hybrid run](ARCHITECTURE.md#grounded-answers), the reading-club question still needed a second search. The query “library laptop borrowing duration loan period” found [the seven-day policy](examples/library.md#L13). Two reviews and one draft used 2,265 tokens. This is one example, so compare the two methods on a shared set of questions before choosing a default.

The [offline tests](../tests/unit/test_hybrid_qa.py) cover a passage promoted from fourth place, a retry with reordered text, missing sources and cleanup after a provider error.

## Day 10 step 6

The [retrieval benchmark](ARCHITECTURE.md#retrieval-benchmark) checks whether the correct passage reaches the answer graph. Each of 16 queries searches the same four library chunks. No LLM judges the answers.

| Method | Hit@1 | Hit@3 | MRR | Mean warm search time |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 10/16 | 13/16 | 0.6979 | 0.357 ms |
| Dense | 11/16 | 14/16 | 0.8021 | 18.383 ms |
| Hybrid | 14/16 | 15/16 | 0.9115 | 20.701 ms |

For “book drop”, BM25 and hybrid placed the equipment policy first. Dense placed it second. The reciprocal ranks were 1, 1 and 0.5 respectively. For “borrowed computer”, BM25 found no match and contributed zero. Dense and hybrid both scored 1.

The graph sends three passages for review, so the cutoff matters. For the Sunday study-room question about returning a laptop, equipment and reading club tied at 0.03149802 under RRF. Equipment came third by chunk index. This tie accounts for hybrid's one extra Hit@3 over dense retrieval. For the reading-club question about loan duration, both methods put the policy fourth.

These are warm timings on one small document. A top-three hit here covers three quarters of the corpus. Use this sample to diagnose individual rankings and keep the default unchanged until testing on a larger, separate set.

## Day 10 step 7

The [tuning experiment](ARCHITECTURE.md#tuning-hybrid-retrieval) changes two things. Candidate depth controls which passages can earn points. RRF smoothing (`k`) controls how much more a higher rank earns. At `k = 0`, first place earns twice as much as second. At `k = 60`, first earns only about 1.6% more.

All three values of `k` (0, 5 and 60) gave the same target ranks at each depth. Here are the [saved results](examples/retrieval-tuning.json) for `k = 60`. Safe@1 and Safe@3 count hits that stay inside the cutoff even when the correct passage comes last in a tie.

| Candidates per method | Hit@1 | Safe@1 | Hit@3 | Safe@3 | MRR | Mean warm search time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 14/16 | 10/16 | 14/16 | 14/16 | 0.8750 | 8.606 ms |
| 2 | 14/16 | 11/16 | 14/16 | 14/16 | 0.8750 | 8.372 ms |
| 3 | 14/16 | 12/16 | 15/16 | 14/16 | 0.9115 | 7.119 ms |
| 4 | 14/16 | 12/16 | 15/16 | 14/16 | 0.9115 | 7.678 ms |
| 10 | 14/16 | 12/16 | 15/16 | 14/16 | 0.9115 | 7.017 ms |

For the Sunday study-room question about returning a laptop, the equipment policy ranks third in BM25 and fourth in dense search. Reading club has the reverse ranks. At depth 2 neither passage gets points. At depth 3 each earns `1/63`. At depth 4 each earns `1/63 + 1/64`. Equipment wins third place by chunk index in both ties. Changing `k` cannot separate two identical sums.

Two runs reproduced all 240 target ranks and worst ranks. The fastest setting changed between runs. With only four chunks, a request for ten candidates can return at most four per method. Keep `candidates = 10` and `k = 60` for now. To measure the benefit of searching deeper, use a larger corpus with held-out questions.

## Day 10 step 8

Follow one question through the [hybrid search diagram](ARCHITECTURE.md#hybrid-search-inside-an-answer).

```powershell
uv run python -m scripts.ask --trace --retrieval hybrid "How long can I borrow a laptop?"
```

In the live check, one search and two model calls produced “Seven days.” The graph verified the quote “Laptop loans last seven days.” on [line 13](examples/library.md#L13).

| Decision | Where to look | What happened |
| --- | --- | --- |
| Which passages can compete? | [HybridRetriever.search](../app/rag/hybrid.py) | Each method can contribute up to ten candidates from the same source. This document has four chunks. |
| Which passages reach review? | [Reciprocal rank fusion](../app/rag/fusion.py) | Matching source and chunk IDs share a score. The top three distinct passages reach the graph. |
| Which passages reach drafting? | [Evidence review](../app/rag/graph.py) | The reviewer selected supporting text on the first attempt. Only passages with verified quotes went to the drafting model. |
| Where does the citation come from? | [Quote validation](../app/rag/qa.py) | The application found the exact draft quote in the passage and computed its source lines from stored metadata. |

Adding Sunday and reading-club details to the question pushed the policy to fourth place in the [benchmark](#day-10-step-6). A reranker that sees only three passages cannot promote the fourth. To test a reranker, keep a wider candidate list and measure how often it contains the answer before measuring how often the answer reaches the final three.

## Day 11 step 1

**Find where the answer disappears.** The [tuning script](../scripts/tune_retrieval.py) already saves every fused rank before the graph takes three passages. Replay those ranks to compare candidate recall and Hit@3 on the same searches.

```powershell
uv run python -m scripts.tune_retrieval --replay docs/examples/retrieval-tuning.json
```

Each question has one labeled passage. Candidate recall here is the fraction of questions whose passage appeared in either candidate list. Hit@3 counts how many survived the final cutoff. Every query is counted exactly once across Missing, Below and Hit@3.

| Depth per method at k = 60 | Candidate recall | Missing from both lists | Below third | Hit@3 |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 14/16 (87.5%) | 2 | 0 | 14/16 |
| 3 | 16/16 (100%) | 0 | 1 | 15/16 |
| 10 | 16/16 (100%) | 0 | 1 | 15/16 |

“I am visiting the library on Sunday for reading club. How long may I borrow a laptop?” asks for the [equipment policy](examples/library.md#L13). At depth 2 the passage is absent. A broader search or a more focused query could bring it in. At depth 3 it appears in BM25, and the two lists together contain four distinct passages. Fusion places it fourth. A reranker could promote it only if it runs before the top-three cutoff.

With four chunks and a depth of ten, dense search alone can return the entire document. The 100% recall here tells us where this example failed. A larger collection with held-out questions is needed to estimate recall in practice.

## Day 11 step 2

**Change the search wording while keeping the question and relevance label fixed.** The [paired experiment](../scripts/compare_queries.py) tries a small English rule. When a personal statement beginning with “I” precedes a direct question, search using the question alone. Keep the whole input if the question contains a reference such as “it” or “them”. Four of the 16 queries changed.

> I am visiting the library on Sunday for reading club. How long may I borrow a laptop?

The focused query is “How long may I borrow a laptop?” Removing the aside takes Sunday and reading club out of the keyword and embedding inputs. Each pair uses the same indexed passages, candidate depth, RRF smoothing of 60 and top-three cutoff. Only the query text changes. The [saved results](examples/query-comparison.json) include both versions and their ranks.

| Depth per method | Candidate recall | Hit@3 | Hit@1 |
| ---: | ---: | ---: | ---: |
| 2 | 14/16 → 16/16 | 14/16 → 16/16 | 14/16 → 16/16 |
| 10 | 16/16 → 16/16 | 15/16 → 16/16 | 14/16 → 16/16 |

At depth 2 the equipment policy went from absent to first for both laptop questions. At depth 10 it moved from fourth to first for loan duration and third to first for returns. Only the duration question gained a top-three hit at depth 10.

The rule can drop essential context. For “I am a visiting student. How long may I borrow a laptop?” the borrower's status could change the policy. This experiment uses four chunks and familiar questions. Keep rewriting outside the answer graph until testing on unseen questions with important constraints. The existing graph can still request a different query after insufficient evidence.

Replay offline, or repeat the paired search against the indexed library. Neither command calls an LLM.

```powershell
uv run python -m scripts.compare_queries --replay docs/examples/query-comparison.json
uv run python -m scripts.compare_queries --save query-run.json
```

## Day 11 step 3

**Rerank before taking the top three.** The [comparison](../scripts/compare_reranking.py) keeps each original question and retrieves up to ten candidates per method. All four library chunks appear in the merged pool for every question. The [cross-encoder](../app/rag/rerank.py) reads each question and passage together, then sorts by relevance. Equal scores keep their RRF order.

> I am visiting the library on Sunday for reading club. How long may I borrow a laptop?

| Passage | RRF rank | Cross-encoder logit | New rank |
| --- | ---: | ---: | ---: |
| Reading club | 1 | −1.376 | 1 |
| Sunday opening hours | 2 | −1.874 | 3 |
| Study rooms | 3 | −5.140 | 4 |
| Borrowing equipment | 4 | −1.867 | 2 |

Higher logits rank first. The equipment policy narrowly beat Sunday hours. Cutting the list to three before scoring would have discarded the seven-day answer.

| Method | Candidate recall | Hit@1 | Hit@3 | MRR |
| --- | ---: | ---: | ---: | ---: |
| RRF | 16/16 | 14/16 | 15/16 | 0.9115 |
| Reranked | 16/16 | 13/16 | 16/16 | 0.8958 |

The question about who used the extra Sunday hours lost first place. The [saved run](examples/reranking-comparison.json) added 32.02 ms per question on average after warm-up. An offline repeat reproduced every target rank and averaged 28.56 ms. These four chunks give limited evidence for changing the default. A useful next comparison is to test rewriting and reranking together against each method alone.

```powershell
uv run --locked --extra rerank python -m scripts.compare_reranking --replay docs/examples/reranking-comparison.json
uv run --locked --extra rerank python -m scripts.compare_reranking
```

## Day 11 step 4

**Do rewriting and reranking help each other?** The [experiment](../scripts/compare_strategies.py) changes the search wording and switches the cross-encoder on or off independently. The encoder always sees the original question and the full merged pool. Depth limits each retrieval method separately. Hit@3 is measured after ordering the pool.

| Strategy | Depth 2 recall | Depth 2 Hit@1 | Depth 2 Hit@3 | Depth 10 recall | Depth 10 Hit@1 | Depth 10 Hit@3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid | 14 | 14 | 14 | 16 | 14 | 15 |
| Rewrite only | 16 | 16 | 16 | 16 | 16 | 16 |
| Rerank only | 14 | 13 | 14 | 16 | 13 | 16 |
| Both | 16 | 14 | 16 | 16 | 13 | 16 |

Counts are out of 16. At depth 2, rewriting recovered the missing laptop policy for both questions. The encoder then moved it from first to second in each case. At depth 10, both searches returned all four passages. The encoder saw the same question and passage pairs either way, so the rewrite lost its ranking advantage. Equal scores could still make the initial order matter because sorting is stable.

Two runs reproduced all 128 [target ranks](examples/strategy-comparison.json). Only four queries changed. These familiar questions measure evidence retrieval, and answer quality remains untested. Before changing defaults, try unseen questions where the opening sentence carries a constraint.

```powershell
uv run --locked --extra rerank python -m scripts.compare_strategies --replay docs/examples/strategy-comparison.json
uv run --locked --extra rerank python -m scripts.compare_strategies
```

## Day 11 step 5

**When rewriting drops a requirement.** The [standard library search](../scripts/stdlib_search.py) parses local Python source without executing it. On this Windows Python 3.15.2 installation, 590 files yielded 9,103 passages covering 8,420 distinct qualified names. This includes internal helpers and excludes compiled-only modules and third-party packages. Each passage records the file, docstring start line, symbol and part. Long docstrings split at 800 characters with up to 80 characters of overlap.

With the Compose vectors service running, use the first command once per Python version or to rebuild the index. It replaces only that version's source in the separate `stdlib_search` schema. The existing library demo and answer graph stay unchanged.

```powershell
uv run --locked --extra rerank python -m scripts.stdlib_search --index
uv run --locked --extra rerank python -m scripts.stdlib_search --compare
uv run --locked --extra rerank python -m scripts.stdlib_search "How do I open a bz2 file in text mode?"
```

Each question begins with “I use the gzip module.” or its bz2 or lzma equivalent. The rewrite reduces all three to “How do I open a compressed file in text mode?” With ten candidates per method, the first passage for each requested symbol ranked as follows.

| Target | Original rank | Rewritten rank |
| --- | ---: | ---: |
| gzip.open | 2 | 3 |
| bz2.open | 1 | 6 |
| lzma.open | 1 | 4 |

All three targets remained in the merged pool, but only one survived the top-three cutoff after rewriting. Keeping bz2 in a short query restored first place. These are three deliberately matched failure probes. They measure specific symbol ranks and cannot estimate general answer quality.

## Day 11 step 6

**Does a second query help more than a deeper search?** The [multi-query retriever](../app/rag/multi_query.py) takes ten hybrid hits per distinct wording, merges the lists with reciprocal rank fusion and deduplicates by source and chunk index. The cross-encoder scores the entire union against the original question before returning three passages. Blank or unchanged rewrites skip the second search.

The [benchmark](../scripts/benchmark_multi_query.py) uses 16 handpicked questions on 9,103 passages. A hit means any passage for the labeled Python symbol. Each depth sets both the BM25 and dense search limits and the hybrid output limit. The [saved run](examples/multi-query.json) includes retrieval and reranking time after model warm-up.

| Search | Targets found | Hit@3 before → after | Mean passages scored | Mean ms |
| --- | ---: | ---: | ---: | ---: |
| Original 10 | 12 | 9 → 11 | 10 | 311 |
| Rewrite 10 | 12 | 7 → 11 | 10 | 242 |
| Original 20 | 13 | 9 → 12 | 20 | 654 |
| Both 10 | 12 | 10 → 11 | 14.7 | 490 |

Two runs agreed on every target rank and pool size. For the JSON deserialization question, both ten-hit lists missed `json.loads`. Increasing depth per method changed the fusion inputs. The target then ranked fifth and the encoder promoted it to first. For `asyncio.tasks.sleep`, every pool contained the target but every reranked list missed the top three. These are different failure modes. Timing varies by machine and query. Keep this experiment separate from the answer graph.

```powershell
uv run --locked --extra rerank python -m scripts.stdlib_search --multi "I use the bz2 module. How do I open a compressed file in text mode?"
uv run --locked --extra rerank python -m scripts.benchmark_multi_query --replay docs/examples/multi-query.json
uv run --locked --extra rerank python -m scripts.benchmark_multi_query
```

## Day 11 step 7

**Which words changed the ranking?** The [diagnostic](../scripts/debug_reranker.py) retrieves the original hybrid top ten once per question. It scores the same passages twice, then compares the original logits, focused logits and their arithmetic mean. Higher scores rank first. Ties retain retrieval order.

> I am downloading a gzip file. How do I pause a coroutine for a given time?

| Passage | Original logit | Focused logit |
| --- | ---: | ---: |
| asyncio.staggered.staggered_race | −4.299 | 0.519 |
| gzip.GzipFile.rewind | −5.467 | −11.376 |
| gzip.GzipFile.__init__ | −5.578 | −10.512 |
| gzip.GzipFile | −5.883 | −11.448 |
| gzip | −5.921 | −11.456 |
| asyncio.tasks.sleep | −5.943 | 0.466 |

Removing just “gzip” moved sleep from sixth to second. Dropping the entire opening sentence had the same effect. The leading passage discusses coroutine functions and a delay between starts. Its score still narrowly beat sleep. With the same rewrite, sleep moved from seventh to second in the original top 20 and ninth to third in the merged pool.

| Original top ten, 16 questions | Hit@1 | Hit@3 | MRR |
| --- | ---: | ---: | ---: |
| Original | 11 | 11 | 0.6979 |
| Focused | 7 | 12 | 0.5938 |
| Mean | 11 | 12 | 0.7188 |

The focused input demoted gzip.open, lzma.open, zipfile.ZipFile.extractall and pathlib.Path.read_text from first to second. Averaging preserved their first places and recovered sleep. Four targets were absent throughout. The [saved scores](examples/reranker-debug.json) support a larger trial on unseen questions. Averaging doubles the scored pairs for changed queries, and score scales can differ across wordings.

```powershell
uv run --locked --extra rerank python -m scripts.debug_reranker --replay docs/examples/reranker-debug.json
uv run --locked --extra rerank python -m scripts.debug_reranker
```

## Day 11 step 8

**When is a second scoring pass worth the cost?** The [adaptive benchmark](../scripts/benchmark_adaptive.py) scores the original ten passages and subtracts the fourth-highest logit from the third. If the gap is below 1.0 and the rewrite changes the question, it scores the same passages again and averages the two logits for each passage. A gap of exactly 1.0 skips the second pass. The threshold is an experimental choice. A small gap indicates close competition at the cutoff, even when the best passage is already first.

| Policy | Hit@3 | MRR | Second passes | Pairs scored | Mean rerank time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Once | 11/16 | 0.6979 | 0 | 160 | 269.4 ms |
| Twice | 12/16 | 0.7188 | 16 | 320 | 536.6 ms |
| Adaptive | 12/16 | 0.7188 | 12 | 280 | 488.6 ms |

All three reached Hit@1 of 11/16. The [saved run](examples/adaptive-reranking.json) rotates policy order over three trials per question and averages the per-question median times. Retrieval and model loading are excluded. Pair counts describe one run per policy.

For asyncio.tasks.sleep the gap was 0.306 and the second pass moved the target from sixth to second. Seven other triggers already had a first-place target and four had no target in the pool. The rule saved 25% of second passes and 12.5% of total pairs versus always scoring twice. Only one question gained a top-three hit. Evaluate on unseen questions before adopting this threshold.

```powershell
uv run --locked --extra rerank python -m scripts.benchmark_adaptive --replay docs/examples/adaptive-reranking.json
uv run --locked --extra rerank python -m scripts.benchmark_adaptive
```

## Day 11 step 9

**Can a high relevance score justify an answer?** The [evidence benchmark](../scripts/benchmark_evidence.py) retrieves ten hybrid hits per question, reranks them and compares two decisions on the same top three passages. The local rule allows generation when the highest logit exceeds zero. The existing OpenRouter reviewer must approve the evidence and supply at least one exact quote. This measures the first review only. No answer was drafted and no alternative query was searched.

| Evidence in top three | Questions | Local approvals | Reviewer approvals |
| --- | ---: | ---: | ---: |
| Required fact present | 3 | 3 | 2 |
| Required fact elsewhere in index | 1 | 1 | 0 |
| Missing personal facts | 4 | 3 | 0 |
| Unrelated questions | 4 | 0 | 0 |

The Python index could answer four questions. We checked the expected phrases against the top three and inspected the two rejected cases. For shutil.copytree the best logit was 6.189, but the retrieved fragments described options and omitted the return value. For gzip.open the second passage explicitly supported binary and text modes, yet the reviewer withheld approval. Improving retrieval addresses the first failure. The second needs reviewer investigation.

The [saved run](examples/evidence-review.json) used the free router, which selected multiple models. Nine decisions succeeded on the first attempt. Invalid responses, truncated output and quote mismatches required six additional calls for three cases, totaling 18 attempts. The table counts final decisions. This small diagnostic cannot establish a production error rate. Exact quote checks verify that the text exists, leaving its meaning to the reviewer.

```powershell
uv run --locked --extra rerank python -m scripts.benchmark_evidence --replay docs/examples/evidence-review.json
uv run --locked --extra rerank python -m scripts.benchmark_evidence
```

The second command runs the local comparison. Adding `--live --save review.json` sends the synthetic questions and selected public docstrings to OpenRouter. Use `--retry-errors review.json --save review.json` to retry failed reviews on unchanged passages and retain their history.

## Day 11 step 10

**What does shutil.copytree return?** It returns the destination directory. Step 9 found chunks 2910 and 2911 from the function and 2916 from shutil.move. The answer was in chunk 2909. Expanding the same three hits recovered the sentence without another search.

The [search CLI](../scripts/stdlib_search.py) supports three context modes. Each starts with ten hybrid candidates and reranks them. Neighbors adds one part on either side of each selected chunk within the same source, file, symbol and definition line. It merges overlapping windows in reading order. Parent returns the complete original docstring once per definition, avoiding repeated overlap text. This local prototype reparses the installed Python sources and checks them against the index before using parents.

| Method | Reference phrases found | Tokens for copytree | Mean tokens across 12 questions |
| --- | ---: | ---: | ---: |
| Top three | 3/4 | 383 | 246.5 |
| Neighbors | 4/4 | 744 | 398.6 |
| Parent | 4/4 | 730 | 549.9 |

The [benchmark](../scripts/benchmark_context.py) checks each expected phrase within its labeled symbol. Only the four answerable questions have references. All twelve contribute to [context sizes](examples/context-expansion.json), measured with the reranker's tokenizer on passage text alone. These counts estimate context size. They exclude prompt overhead and do not measure billed tokens or generated answer quality. For gzip.open, full parents expanded 473 tokens to 1,870 even though the answer was already present. Try a bounded expansion only when the first review lacks evidence.

```powershell
uv run --locked --extra rerank python -m scripts.stdlib_search --context neighbors "What does shutil.copytree return?"
uv run --locked --extra rerank python -m scripts.stdlib_search --context parent "What does shutil.copytree return?"
uv run --locked --extra rerank python -m scripts.benchmark_context --replay docs/examples/context-expansion.json
```

## Day 12 step 1

**Define success before running retrieval.** The [starter golden set](examples/golden-queries.json) contains six questions with reference answers, named symbols and exact supporting phrases. Two more questions should produce abstentions. One asks for a private runtime value and the other is outside the indexed domain.

For example, `tempfile.mkdtemp` returns a directory pathname. The same documentation cannot tell us which path a particular run created. Both questions may retrieve the same passage, but only the first has sufficient evidence.

The [validator](../scripts/golden_queries.py) finds all passages with both the specified symbol and the reference phrase. Deriving chunk IDs from the current index allows overlapping chunks to count and catches missing references before evaluation. The two abstention cases have no expected passage and should be scored separately. Treat this sample as a development set. Keep future held-out questions separate from tuning.

```powershell
uv run --locked --extra rerank python -m scripts.golden_queries
```

Validation checks that the corpus contains the reference evidence. A retrieval benchmark still needs to run each question without its labels and check where the evidence ranks.

## Day 12 step 2

**How often does the answer reach the first three passages?** The [benchmark](../scripts/benchmark_golden.py) searched 9,103 Python 3.15.2 docstring passages using each original question. Hybrid search fused up to ten keyword and ten dense results with RRF (`k = 60`) and kept ten. The cross-encoder reordered those same ten passages. Both runs produced identical [saved results](examples/golden-retrieval.json).

| Ranking | Hit@1 | Hit@3 | Hit@10 | MRR@10 |
| --- | ---: | ---: | ---: | ---: |
| Hybrid | 3/6 | 3/6 | 6/6 | 0.5852 |
| Reranked | 5/6 | 5/6 | 6/6 | 0.8750 |

Hit@K counts a question once if any labeled passage appears in the first K results. Mean reciprocal rank (MRR) averages `1 / first matching rank`, with zero for a miss in the first ten. Only the six answerable questions enter either calculation.

The hybrid ranks in [question order](examples/golden-queries.json) were `1, 9, 1, 1, 5, 5`. Reranking promoted `textwrap.dedent` and `glob.glob` to first place. The resulting ranks were `1, 1, 1, 1, 1, 4`, giving `(5 + 1/4) / 6 = 0.875`. The last question still missed the top three. Chunk 7062 describes `Path.exists(follow_symlinks=False)`, but `genericpath.exists`, `genericpath.lexists` and `shutil.chown` ranked above it.

**Would the local rule abstain?** The Day 11 rule allows generation when the top cross-encoder score is positive. It refused zero of six answerable questions and correctly abstained on one of two unanswerable questions. It rejected the Eiffel Tower question but allowed the private-path question. Chunk 3463 explains what `tempfile.mkdtemp` returns. It cannot reveal the actual path created on a past run. No answers were generated, so faithfulness remains unmeasured.

Replay offline with the first command. The second runs a fresh comparison with the local standard library index and model weights.

```powershell
uv run --locked --extra rerank python -m scripts.benchmark_golden --replay docs/examples/golden-retrieval.json
uv run --locked --extra rerank python -m scripts.benchmark_golden
```

## Day 12 step 3

**Which claims does the passage support?** The [demo](../scripts/benchmark_faithfulness.py) uses controlled answers and the public Python 3.15.2 docstring that matched chunk 3463 in step 2. For the question about a previous run, the mixed answer makes two claims.

| Claim | Judge decision | Evidence |
| --- | --- | --- |
| `tempfile.mkdtemp` returns a directory path. | Supported | “The return value is the pathname of the directory.” |
| Your last run created `/tmp/tmp8x92abc`. | Insufficient | The passage contains no record of that run. |

One supported claim out of two gives **50% faithfulness**. The specific path is invented. The passage also supports a general answer that says nothing about the user's actual run. Such an answer could score 100% for faithfulness while failing to answer the question.

The [evaluator](../app/rag/faithfulness.py) first extracts atomic claims from the question and answer without showing the model the passage. A second call judges the numbered claims against the supplied passages. Pydantic parses both responses. Python requires one verdict per claim, checks each supporting or contradicting quote against its numbered passage and computes the fraction supported. An exact quote establishes that the words occur in the passage. The model can still misinterpret them or omit a claim during extraction.

| Controlled answer | Faithfulness | Judge tokens | Judge time |
| --- | ---: | ---: | ---: |
| Directory path | 1/1 | 2,427 | 11.96 s |
| Directory path plus invented runtime path | 1/2 | 1,103 | 13.12 s |
| An open file instead of a directory path | 0/2 | 1,312 | 15.39 s |
| Abstention | Unscored | 0 | 0 s |

These are final runs from the [saved report](examples/faithfulness.json). The supported case needed two retries after an unexpected finish reason and HTTP 429. Its two earlier extraction calls used another 743 tokens. Usage for the two failed verification calls is unavailable. All completed calls reported zero cost. The free router can select different models across stages. The benchmark leaves the answer graph unchanged.

Abstentions bypass the judge. Claim-free responses and judge failures also have no score, with separate statuses. Keep them visible when summarizing results. A zero score means the judge evaluated claims and found none supported.

Replay offline with the first command. The second sends the sample questions, synthetic answers, extracted claims and public docstring to free OpenRouter. The third retries only failed examples after checking that the inputs match.

```powershell
uv run --locked python -m scripts.benchmark_faithfulness --replay docs/examples/faithfulness.json
uv run --locked python -m scripts.benchmark_faithfulness --live --save judge-run.json
uv run --locked python -m scripts.benchmark_faithfulness --retry-errors judge-run.json --save judge-retry.json
```

## Day 12 step 4

**Does the answer address the user's request?** The [benchmark](../scripts/benchmark_relevance.py) kept the answer “`tempfile.mkdtemp` returns a directory path” fixed and changed the question.

| Question | Relevance judgment | What the answer supplies |
| --- | --- | --- |
| Does the function return an open file or a directory path? | Fully relevant | The requested return type |
| What exact path did it create on my last run? | Partially relevant | The type, with the specific path and run missing |

Adding “Your last run created /tmp/tmp8x92abc” made the second answer **fully relevant** to the request. Step 3 found evidence for only one of its two claims. The invented path demonstrates why relevance alone cannot determine whether to show an answer. With only the docstring available, AgentForge should abstain on the runtime question.

The [judge](../app/rag/relevance.py) receives the question and answer only. It checks the subject, intent, essential constraints and missing details. Python assigns an irrelevant label to an off-topic response, a partially relevant label to an on-topic answer missing required information, and a fully relevant label to a complete response. The validator rejects inconsistent reviews. Empty answers and AgentForge's standard abstention skip the judge. The report uses answerability labels to count justified and unnecessary refusals independently.

| [Saved results](examples/answer-relevance.json) | Full | Partial | Irrelevant | Correct abstentions | Unnecessary refusals |
| --- | ---: | ---: | ---: | ---: | ---: |
| Controlled examples | 2 | 1 | 1 | 1/3 | 1/3 |
| [Generated library responses](examples/rag-benchmark.json) | 3 | 1 | 0 | 2/2 | 0/4 |

The controlled cases deliberately include failures. Each row covers four judged answers and two abstentions. The two ratios use the counts of unanswerable and answerable questions respectively. A failed judgment contributes no relevance label.

**Review ambiguous decisions.** The library answer correctly directs laptop returns to the technology desk during staffed hours. The judge marked it partially relevant because it lacked Sunday staffing information. The question mentions a Sunday visit but asks where to return a laptop. The [library report](examples/library.md) gives no Sunday staffing schedule. A human reviewer could reasonably treat Sunday as background. Check such disagreements before using the judge to block answers.

The eight completed judgments used 8,599 tokens and 111.76 seconds of model time with zero reported cost. One invalid structured response required a retry and its usage is unavailable. The free router selected two different models, including different judges for the paired questions. These results describe this run only.

Replay offline with the first command. The second sends the sample questions and non-abstaining answers to free OpenRouter. The last command retries failed judgments after checking the rubric and inputs.

```powershell
uv run --locked python -m scripts.benchmark_relevance --replay docs/examples/answer-relevance.json
uv run --locked python -m scripts.benchmark_relevance --live --save relevance-run.json
uv run --locked python -m scripts.benchmark_relevance --retry-errors relevance-run.json --save relevance-retry.json
```

## Day 12 step 5

**Does the answer agree with the reference?** The [correctness evaluator](../app/rag/correctness.py) sends the question, reference and candidate answer to a structured judge. It accepts equivalent phrasing and records missing and contradictory facts separately. The controlled examples include a hypothetical policy change. The [sample library](examples/library.md) still specifies seven days.

| Candidate | Required facts | Verdict | Why |
| --- | --- | --- | --- |
| The maximum laptop borrowing period is one week. | Seven days | Correct | The durations are equivalent. |
| You can borrow a laptop for seven days. | Fourteen days under the hypothetical policy | Incorrect | The duration contradicts the reference. |
| A laptop and a charger. | Laptop, charger and protective sleeve | Partial | The sleeve is missing. |

Partial credit requires some correct information and no contradiction. Contradicting a required fact or answering none of them gives an incorrect verdict. Correctness depends on the quality of the reference. Check faithfulness separately to catch unsupported additions.

The evaluator compares bare whole-day and whole-week counts locally when both texts match that format. It sends sentences, ranges and qualifications such as “business days” to the judge. A null reference means the system should abstain. The benchmark records correct abstentions, unnecessary refusals and missed abstentions separately. A judge error gives no verdict and can be retried.

### Reading the results

The [benchmark](../scripts/benchmark_correctness.py) matched **13/13 expected outcomes** on five controlled library examples and eight controlled answers to the [golden questions](examples/golden-queries.json). Eight decisions came from the LLM, two from duration comparison and three from abstention checks. The controls included four incorrect answers, one partial answer, one unnecessary refusal and one missed abstention. Matching those labels measures the evaluator's agreement on a small development set.

For the six [saved library responses](examples/rag-benchmark.json), four answers matched the reference and both unanswerable questions received appropriate abstentions. The return-location answer passed because it named the technology desk and staffed hours. The relevance judge in step 4 had questioned Sunday availability. The reference requires the stated return policy and makes no assumption about Sunday staffing.

The [saved run](examples/answer-correctness.json) includes 12 completed judgments across two free models, 9,470 tokens, 70.10 seconds of summed judge latency and zero reported cost. One HTTP 429 required a retry. Usage for that failed request is unavailable. These figures exclude retrieval and answer generation.

Replay offline with the first command. The second sends the sample question, reference and answer triples that need semantic comparison to free OpenRouter. The third retries only failed cases with unchanged inputs and rubric.

```powershell
uv run --locked python -m scripts.benchmark_correctness --replay docs/examples/answer-correctness.json
uv run --locked python -m scripts.benchmark_correctness --live --save correctness-run.json
uv run --locked python -m scripts.benchmark_correctness --retry-errors correctness-run.json --save correctness-retry.json
```

## Day 12 step 6

### Where does a golden answer come from?

A golden reference is an answer key for a chosen question and source version. For the laptop question, [line 13](examples/library.md#L13) says “Laptop loans last seven days.” The [library answer key](examples/library-golden.json) records that quote and the expected answer “You can borrow a laptop for seven days.” An answer of “one week” conveys the same fact. Fourteen days appeared only in a simulated policy change.

The source gives no overdue fee. The fee case has a null reference and a reason for abstaining. This is different from an unlabeled question, where we have no basis to score correctness or reward a refusal.

For a real service, sample representative questions and have a reviewer check the applicable policy, database record or other authoritative source. Record the required facts, evidence, source version and any time or access constraints. A model can draft labels for review. Keep expected answers out of retrieval and drafting. For a new question without a reference, check relevance and faithfulness using the question and the actual drafting passages. Measure reference-based correctness once a trusted label exists.

The [correctness benchmark](../scripts/benchmark_correctness.py) looks up each reference by case and question and checks the source quote on its stated line. A changed or missing quote prompts review. A matching quote alone cannot detect an obsolete policy, a wrong interpretation or a newly documented answer to a previously unanswerable question. Revisit these labels when sources change.

### What contributes to response time?

The [timing report](../scripts/benchmark_latency.py) joins [saved graph traces](examples/rag-benchmark.json) to [relevance](examples/answer-relevance.json) and [correctness](examples/answer-correctness.json) by case, question and answer. Run it offline from the project root.

```powershell
python -m scripts.benchmark_latency
```

| Stage | Operations | Total seconds | Model tokens |
| --- | ---: | ---: | ---: |
| Dense retrieval | 10 | 0.79 | — |
| Evidence review | 9 | 76.61 | 10,182 |
| Drafting | 4 | 16.26 | 3,010 |
| Offline relevance | 4 | 72.23 | 3,857 |
| Offline correctness | 4 | 21.94 | 2,753 |

Six completed graph runs took 93.91 seconds in total, including orchestration. Mean latency was 15.65 seconds and median latency was 12.21 seconds. With six requests, nearest-rank p95 is the slowest run at 29.35 seconds. This sample is too small for a production tail estimate. The graph timer excludes model warm-up, API transport and queue wait. One earlier failed loan attempt had no saved timing or usage.

Evidence review decides whether to draft, search again or abstain, so the graph waits for it. It accounted for about 82% of measured graph time. The two offline judges used another 6,610 tokens and 94.17 seconds of summed model time after the answers were available. The faithfulness experiment used different inputs and is excluded. All measured calls reported zero provider cost. Local compute and unreported charges are outside this measurement.

## Day 12 step 7

**Can one model call review the evidence and draft a cited answer?** The [experimental graph](../scripts/combined_graph.py) requests a decision, answer, quotes and optional new query together. The production graph still reviews evidence first and drafts from the chosen passages. Both paths use the same dense top-three search, duplicate-passage check, two-search ceiling and exact citation validation. An unsupported answer can still trigger a second search. A valid empty response counts as abstention. Invalid structured output and fabricated quotes count as errors.

The [benchmark](../scripts/benchmark_combined.py) alternates which path goes first. It checks the ordered first-search chunk IDs before comparing a pair. Each path can suggest its own retry query. The combined writer sees all passages from the final search, while the separate writer sees the subset selected during review. The [completed run](examples/combined-generation-judged.json) records those contexts and actual model names.

| Completed pair | Separate | Combined | Outcome for both |
| --- | ---: | ---: | --- |
| Reservation expiry | 12.91 s | 4.83 s | 15 minutes |
| Book selection | 7.71 s | 3.92 s | Show of hands |
| Loan duration | 21.50 s | 11.96 s | Seven days after retry |
| Laptop return | 16.26 s | 10.23 s | Unnecessary abstention |
| Overdue fee | 12.61 s | 10.76 s | Correct abstention |
| Room capacity | 13.34 s | 12.05 s | Correct abstention |

| Across six completed pairs | Separate | Combined |
| --- | ---: | ---: |
| Mean graph latency | 14.06 s | 8.96 s |
| Median graph latency | 13.13 s | 10.50 s |
| Requests within five seconds | 0/6 | 2/6 |
| Searches | 10 | 10 |
| Model calls | 13 | 10 |
| Tokens | 11,909 | 7,804 |
| Correct cited answers | 3/4 | 3/4 |
| Correct abstentions on unanswerable questions | 2/2 | 2/2 |
| Mean automated faithfulness on three answers | 66.7% | 100% |
| Answers supported by direct inspection | 3/3 | 3/3 |

Mean latency fell 36.3% and token use fell 34.5%. Both paths reported zero cost on completed pairs. The free router varied the underlying model, so the experiment cannot isolate the effect of combining calls. Five pairs ran on 23 December 2026. Only the failed capacity pair ran again on 24 December. The two-hour limit in [line 5](examples/library.md#L5) describes booking duration. It gives no limit on the number of people.

**Where did the five-second budget go?** Six requests at five seconds each allow 30 seconds in total. The combined path took 53.75 seconds, including 53.08 seconds in model calls and 0.42 seconds in retrieval. The two single-search requests averaged 4.38 seconds. The four two-search requests averaged 11.25 seconds. Their second model calls alone took 25.82 seconds. Skipping all retries would also lose the loan answer, which needed a second search to find the seven-day rule.

**Why did identical answers get different scores?** Both paths answered “15 minutes” and had “Unclaimed reservations expire after 15 minutes.” in chunk 0. The [judge](../app/rag/faithfulness.py) first extracts claims from the question and answer, then checks each claim against the writer's passages. The extraction models differed.

| Path | Extracted claim | Verdict |
| --- | --- | --- |
| Separate | An unclaimed reservation expires 15 minutes before the relevant deadline. | Contradicted |
| Combined | An unclaimed reservation expires in 15 minutes. | Supported |

The first extractor invented a deadline. The score difference therefore gives no evidence that combining calls improved faithfulness. The remaining answers were identical across paths and matched the show-of-hands rule in chunk 3 and the seven-day loan in chunk 2. Direct inspection supports all three answers per path. Abstentions receive no faithfulness score. For a tighter comparison, extract claims once per identical question and answer, then verify them against each path's own passages.

**Why did both paths miss the laptop return?** The first search retrieved chunks `[1, 0, 3]`. Both retries put chunk 2 first. [Line 13](examples/library.md#L13) directs borrowers to return the complete kit to the technology desk during staffed hours. The separate graph stopped at evidence review without drafting. The combined graph also returned insufficient evidence. The trace localizes the failure to that decision. The reason remains unknown. To test whether the Sunday visit distracts the reviewer, hold the model and passages fixed and compare the original question with “Where should I return a laptop?” Keep production unchanged.

The [initial run](examples/combined-generation.json) recorded four failed capacity attempts. The completed report preserves them and one failed judge request. Graph statistics exclude these failures and the 12 successful judge calls (10,857 tokens, 95.03 seconds of model time, zero reported cost).

### Replay or resume

Replay the completed comparison offline. Prior errors appear for audit and do not cause a failed exit after recovery.

```powershell
uv run --locked python -m scripts.benchmark_combined --replay docs/examples/combined-generation-judged.json
```

To reproduce the recovery from the initial partial report, use the live commands below. The first retries missing or failed graph runs. The second judges answered pairs. Both use free OpenRouter and save new files. To retry a judge error, pass the most recent judged file to `--judge` and choose a new output file. Use `--live --save fresh.json` for a new comparison.

```powershell
uv run --locked python -m scripts.benchmark_combined --retry-errors docs/examples/combined-generation.json --save resumed.json
uv run --locked python -m scripts.benchmark_combined --judge resumed.json --save judged.json
```

## Day 13 step 1

**How does a new process know what “it” means?** The [conversation graph](../app/rag/conversation.py) uses LangGraph's `AsyncSqliteSaver`. Reusing the same thread ID and source loads a checkpoint. The resolver uses the saved subject to turn a supported follow-up into a standalone question. The existing answer graph retrieves evidence again.

| CLI run | Remembered subject at entry | Question sent to retrieval | Outcome |
| --- | --- | --- | --- |
| First turn | None | How long can I borrow a laptop? | Seven days, line 13 |
| New process, same thread | laptop | Where do I return the laptop? | Return the complete kit to the technology desk during staffed hours, line 13 |
| Separate empty thread | None | No search | Asked which item the user meant |

The two answered turns each used one search and two free OpenRouter calls with a temporary 60-second timeout. The first used 1,572 tokens and the second used 1,347. Both reported zero cost. The empty thread needed no provider call. [Run the demo](ARCHITECTURE.md#local-conversation-checkpoints).

**Why keep two graphs?** The [answer graph](../app/rag/graph.py) appends queries to `query_history` and adds token counts across retries. Carrying those fields into the next turn could exhaust its two-search allowance or count the first turn's tokens twice. The outer graph persists conversation state. The inner graph starts fresh even if both turns retrieve the same passage.

**Where does the rule break down?** “Can I borrow a laptop and a charger?” contains two recognized subjects. After that turn, “Where do I return it?” triggers a clarification. “Is it available on Sunday?” falls outside the current verb list and passes through unchanged. The [tests](../tests/unit/test_conversation.py) exercise the checkpoint boundary with real SQLite and simulated answers.

## Day 13 step 2

**What should follow a user into a new conversation?** In the [profile demo](ARCHITECTURE.md#local-answer-preferences), a user explicitly chooses short answers in Nepali. Those preferences apply to every thread for that profile. The meaning of “it” stays in the conversation where the user named the item.

| Profile | Thread | Input | Observed behavior |
| --- | --- | --- | --- |
| 42 | loan | How long can I borrow a laptop? | “सात दिन।” with the English quote from line 13 |
| 42 | rooms | How many minutes before an unclaimed reservation expires? | A short Nepali answer giving 15 minutes with the English quote from line 5 |
| 42 | fresh | Where do I return it? | Loaded both preferences and asked which item |
| 43 | loan | Where do I return it? | Loaded no preferences and asked which item |

The CLI ran in separate processes under a temporary demo profile. The [store](../app/rag/preferences.py) reads the same key for every thread belonging to user 42. The [checkpointer](../app/rag/conversation.py) looks up a different key for each combination of profile, source and thread. Clearing user 42's settings returned `{}` on the next read. A local profile ID selects records. Anyone using that OS account can select another profile, so the demo does not enforce RBAC.

**What can a preference guarantee?** The first free OpenRouter laptop draft hit the output limit. A retry mixed languages and repeated the English quote in the answer. After clarifying the prompt, another model returned “सात दिन।” with “Laptop loans last seven days.” in the evidence field. Both the prompt and model changed, so this run cannot isolate the effect of the prompt. The final laptop and earlier reservation runs used 1,954 and 1,657 tokens respectively, with zero reported cost. The application verifies exact quotes. Language and brevity still depend on the model.

## Day 13 step 3

**What happens when a preference expires?** [Preview the settings](ARCHITECTURE.md#preference-precedence) with `scripts.preferences --effective`. The [resolver](../app/rag/overrides.py) reads the current layers on each request. A temporary override never changes the saved record, so no background job needs to restore it.

| Observed in separate CLI processes | Language | Length |
| --- | --- | --- |
| Saved profile | Nepali | Short |
| English override with a 16-second TTL | English | Short |
| Preview one request with two explicit flags | Nepali | Normal |
| Next preview while the timer was active | English | Short |
| Another profile with no settings | English | Normal |
| Original profile after expiry | Nepali | Short |
| Original profile after clearing the saved record | English | Normal |

**Where does the clock live?** Redis attaches an expiry to each field when it processes `SET` with `EX`. In an isolated Redis container with append-only persistence, a 60-second override had 59,716 ms remaining before a clean restart and 58,236 ms afterward. Docker reassigned the published port. Once the CLI used the new port it read Nepali, then returned to English after clearing the override. This checks a clean restart with retained data. The [integration test](../tests/integration/test_preference_overrides.py) also verifies that a two-second language timer can expire while a longer length override stays active.

## Day 14 step 1

**What did MCP add to our existing Python tools?** The [client](../scripts/mcp_client.py) can discover a function's name and input schema, then ask another process to run it. The [server](../app/library_mcp.py) decides which functions are available, validates each call and returns structured data. The client imports neither the BM25 implementation nor the attendance calculator.

Run the [local demo](ARCHITECTURE.md#local-mcp-tools) from the repository root. Here are the two calls used to answer “What is the smallest possible attendance during the Sunday trial?”

```powershell
uv run --locked python -m scripts.mcp_client --trace search_library "Sunday visitors" --limit 1
uv run --locked python -m scripts.mcp_client --trace minimum_visitors 400 greater_than
```

| Observed step | What happened |
| --- | --- |
| Discovery | `tools/list` advertised `search_library` and `minimum_visitors`. |
| Search | `tools/call` returned lines 7–9, including “Over 400 visitors used the new hours”. |
| Interpretation | The person running the command supplied `400` and `greater_than` for the second call. |
| Calculation | The server returned `{"minimum": 401}`. The actual attendance remains unknown. |

Each CLI invocation starts its own server. The integration test also makes multiple calls within a single connection. No model chose a tool or inferred the arguments in this step. A future agent can make that choice while the server continues to enforce the same input restrictions.
