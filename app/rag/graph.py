"""Grounded answers with per-run retrieval history and citation checks."""

import operator
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from app.core.exceptions import PermanentTaskError
from app.rag.qa import (
    AnswerDraft,
    EvidenceReview,
    Passages,
    Search,
    locate_quote,
    resolve_answer,
    unanswered,
)

MAX_SEARCHES = 2


def combined_usage(previous: dict, current: dict) -> dict:
    """Reduce individual model updates into the running total in graph state."""
    if not previous:
        return current
    total = current.copy()
    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "latency_ms"):
        total[key] = previous[key] + current[key]
    total["cost"] = (
        None
        if previous["cost"] is None or current["cost"] is None
        else previous["cost"] + current["cost"]
    )
    models = previous["model"].split(" + ")
    if current["model"] not in models:
        models.append(current["model"])
    total["model"] = " + ".join(models)
    return total


class Question(TypedDict):
    question: str
    source: str


class Answer(TypedDict):
    result: dict


class QAState(Question, total=False):
    # Only the search query can change. Drafting always uses the user's question.
    search_query: str
    search_ms: float
    query_history: Annotated[list[str], operator.add]
    suggested_query: str | None
    hits: Passages
    has_new_passages: bool
    supporting_hits: Passages
    draft: AnswerDraft
    usage: Annotated[dict, combined_usage]
    result: dict


@dataclass(frozen=True)
class QAContext:
    """Request-specific operations stay outside the graph's data."""

    search: Search
    evaluate: Callable[
        [str, Passages, list[str]], Awaitable[tuple[EvidenceReview, dict]]
    ]
    generate: Callable[[str, Passages], Awaitable[tuple[AnswerDraft, dict]]]


async def retrieve(state: QAState, runtime: Runtime[QAContext]) -> dict:
    query = state.get("suggested_query") or state["question"]
    start = perf_counter()
    hits = await runtime.context.search(query, state["source"])
    search_ms = (perf_counter() - start) * 1000
    if not hits:
        raise PermanentTaskError(
            "No indexed passages for that source. Index it with scripts.vector_search first."
        )
    # The reviewer sees passage text. A new score or rank adds no evidence.
    previous = {hit.document.page_content for hit in state.get("hits", [])}
    return {
        "search_query": query,
        "search_ms": search_ms,
        "query_history": [query],
        "hits": hits,
        "has_new_passages": any(
            hit.document.page_content not in previous for hit in hits
        ),
    }


def route_retrieval(state: QAState) -> Literal["evaluate_evidence", "abstain"]:
    return "evaluate_evidence" if state["has_new_passages"] else "abstain"


async def evaluate_evidence(state: QAState, runtime: Runtime[QAContext]) -> dict:
    hits = state["hits"]
    review, usage = await runtime.context.evaluate(
        state["question"], hits, state["query_history"]
    )
    selected = set()
    if review.sufficient:
        for item in review.evidence:
            locate_quote(item, hits)
            selected.add(item.passage)
    # Preserve retrieval order, even when several quotes cite the same passage.
    supporting = [hit for i, hit in enumerate(hits, 1) if i in selected]
    # Only retrieve records completed searches. A suggestion is still a proposal.
    return {
        "supporting_hits": supporting,
        "suggested_query": None if review.sufficient else review.suggested_query,
        "usage": usage,
    }


def route_evidence(state: QAState) -> Literal["draft_answer", "retrieve", "abstain"]:
    if state["supporting_hits"]:
        return "draft_answer"
    suggestion = state["suggested_query"]
    history = state["query_history"]
    if not suggestion or len(history) >= MAX_SEARCHES:
        return "abstain"
    words = suggestion.casefold().split()
    if any(query.casefold().split() == words for query in history):
        return "abstain"
    return "retrieve"


async def draft_answer(state: QAState, runtime: Runtime[QAContext]) -> dict:
    draft, usage = await runtime.context.generate(
        state["question"], state["supporting_hits"]
    )
    return {"draft": draft, "usage": usage}


def route_draft(state: QAState) -> Literal["verify_citations", "abstain"]:
    return "verify_citations" if state["draft"].has_evidence else "abstain"


def verify_citations(state: QAState) -> Answer:
    validated = resolve_answer(state["draft"], state["supporting_hits"])
    return {"result": {**validated, "usage": state["usage"]}}


def abstain(state: QAState) -> Answer:
    return {"result": {**unanswered(), "usage": state["usage"]}}


def build_graph():
    graph = StateGraph(
        QAState, context_schema=QAContext, input_schema=Question, output_schema=Answer
    )
    graph.add_node(retrieve)
    graph.add_node(evaluate_evidence)
    graph.add_node(draft_answer)
    graph.add_node(verify_citations)
    graph.add_node(abstain)
    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges("retrieve", route_retrieval)
    graph.add_conditional_edges("evaluate_evidence", route_evidence)
    graph.add_conditional_edges("draft_answer", route_draft)
    graph.add_edge("verify_citations", END)
    graph.add_edge("abstain", END)
    # Even inside a checkpointed conversation, each question gets fresh QA state.
    return graph.compile(name="grounded_answer", checkpointer=False)


qa_graph = build_graph()
