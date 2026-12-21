"""Grounded answers with per-run retrieval history and citation checks."""

import operator
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from app.core.exceptions import PermanentTaskError
from app.rag.qa import AnswerDraft, resolve_answer, unanswered
from app.rag.store import SearchHit


class Question(TypedDict):
    question: str
    source: str


class Answer(TypedDict):
    result: dict


class QAState(Question, total=False):
    # Only the search query can change. Drafting always uses the user's question.
    search_query: str
    query_history: Annotated[list[str], operator.add]
    hits: list[SearchHit]
    draft: AnswerDraft
    usage: dict
    result: dict


@dataclass(frozen=True)
class QAContext:
    """Request-specific operations stay outside the graph's data."""

    search: Callable[[str, str], Awaitable[list[SearchHit]]]
    generate: Callable[[str, list[SearchHit]], Awaitable[tuple[AnswerDraft, dict]]]


async def retrieve(state: QAState, runtime: Runtime[QAContext]) -> dict:
    query = state.get("search_query", state["question"])
    hits = await runtime.context.search(query, state["source"])
    if not hits:
        raise PermanentTaskError(
            "No indexed passages for that source. Index it with scripts.vector_search first."
        )
    # LangGraph appends this one entry to the history via the reducer above.
    return {"search_query": query, "query_history": [query], "hits": hits}


async def draft_answer(state: QAState, runtime: Runtime[QAContext]) -> dict:
    draft, usage = await runtime.context.generate(state["question"], state["hits"])
    return {"draft": draft, "usage": usage}


def route_draft(state: QAState) -> Literal["verify_citations", "abstain"]:
    return "verify_citations" if state["draft"].has_evidence else "abstain"


def verify_citations(state: QAState) -> Answer:
    validated = resolve_answer(state["draft"], state["hits"])
    return {"result": {**validated, "usage": state["usage"]}}


def abstain(state: QAState) -> Answer:
    return {"result": {**unanswered(), "usage": state["usage"]}}


def build_graph():
    graph = StateGraph(
        QAState, context_schema=QAContext, input_schema=Question, output_schema=Answer
    )
    graph.add_node(retrieve)
    graph.add_node(draft_answer)
    graph.add_node(verify_citations)
    graph.add_node(abstain)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "draft_answer")
    graph.add_conditional_edges("draft_answer", route_draft)
    graph.add_edge("verify_citations", END)
    graph.add_edge("abstain", END)
    return graph.compile(name="grounded_answer")


qa_graph = build_graph()
