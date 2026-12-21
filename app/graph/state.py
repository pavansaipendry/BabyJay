"""
Graph state and the data contracts every piece of app/graph shares.

RouteResult is deliberately the same dict shape QueryRouter.route() already
returns, so tools can hand back the router's output unchanged and
QueryDecomposer.merge_sub_results() / ContextBuilder keep working on it.
"""

import operator
from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict


class RouteResult(TypedDict, total=False):
    """Output of one retrieval tool call. Same keys as QueryRouter.route()."""
    results: List[Dict[str, Any]]   # raw hits, ranked best first
    context: str                    # formatted text with [Source: ...] tags
    source: str                     # e.g. "faculty_searcher", "course_vector", "live_course_lookup"
    query_info: Dict[str, Any]      # the classification that picked this tool
    result_count: int
    prebuilt_context: bool          # context is final; ContextBuilder passes it through


class Classification(TypedDict, total=False):
    """Output of QueryClassifier.classify()."""
    intent: str
    entities: Dict[str, Any]
    scope: Literal["top_results", "complete_list"]
    confidence: float
    method: Literal["regex", "llm"]
    original_query: str


class Message(TypedDict):
    role: Literal["user", "assistant"]
    content: str


# How a turn ended up being answered. "rag" is the normal retrieval path.
ResponseKind = Literal["rag", "greeting", "about", "off_topic", "invalid"]


class BabyJayState(TypedDict, total=False):
    """State of the top-level graph for one user turn."""
    # ── input ──
    question: str                       # raw user text
    history: List[Message]              # prior turns, oldest first (may be empty)

    # ── pre-retrieval ──
    response_kind: ResponseKind
    search_query: str                   # after cleaning / follow-up rewrite
    sub_queries: List[str]              # after the compound-question splitter

    # ── retrieval ── fan-out branches append here, the reducer concatenates
    route_results: Annotated[List[RouteResult], operator.add]
    ku_retry_done: bool                 # the "KU <query>" retry runs at most once

    # ── output ──
    context: str                        # merged, capped context sent to the answer model
    source: str
    answer: str


class SubQueryState(TypedDict, total=False):
    """State of one retrieval branch (one per sub-query, sent with langgraph Send)."""
    query: str
    classification: Classification
    needs_live: bool                    # set from app/tools/intent_detector
    route_results: Annotated[List[RouteResult], operator.add]


class GraphOutput(TypedDict):
    """What app.graph.graph.ask() returns. LangSmith evals rely on these keys."""
    answer: str
    context: str
    source: str
    results: List[Dict[str, Any]]       # flattened RouteResult.results, ranked per branch
    response_kind: ResponseKind
    sub_queries: List[str]


def empty_route_result(classification: Optional[Dict[str, Any]] = None) -> RouteResult:
    """Same as QueryRouter._empty_result()."""
    return {
        "results": [],
        "context": "",
        "source": "none",
        "query_info": classification or {},
        "result_count": 0,
    }
