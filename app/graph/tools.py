"""
Retrieval steps as LangChain tools.                                  (tools piece)

Each tool wraps one of QueryRouter's existing strategies so behaviour matches
the production pipeline; the graph decides which tool to call from the
classifier's intent (INTENT_TO_TOOL below mirrors QueryRouter.route()).

Contract for every tool
-----------------------
    tool.invoke({"query": str, "classification": Classification | None}) -> RouteResult

- The graph always passes `classification` (QueryClassifier.classify()'s output
  for `query`) and the tool must not classify again. The ReAct agent passes
  only `query`; then the tool classifies it with the shared router's classifier.
- Tools never raise for "nothing found": they return empty_route_result().
- Tools that fall back to vector search do it themselves, exactly where the
  router does today (use_vector_fallback=True).
- The shared QueryRouter comes from app.graph.deps.get_router().

The tools are plain @tool functions; the ReAct agent (app/graph/agent.py) binds
ALL_TOOLS to a chat model as-is, so docstrings double as the tool descriptions
the model sees. Keep them accurate.
"""

import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from langchain_core.tools import BaseTool, tool

from app.graph.retriever import BabyJayRetriever, documents_to_results
from app.graph.state import RouteResult, empty_route_result


# ── shared plumbing ──────────────────────────────────────────────────────────

def _router() -> Any:
    """The shared QueryRouter. Imported lazily so importing this module never loads
    ChromaDB; tests monkeypatch this function with a fake router."""
    from app.graph.deps import get_router
    return get_router()


def _classify(router: Any, query: str, classification: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Use the graph's classification as-is; classify only when the ReAct agent sent none."""
    if classification:
        return classification
    return router.classifier.classify(query)


def _entities_and_scope(classification: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    return classification.get("entities") or {}, classification.get("scope", "top_results")


def _as_route_result(out: Optional[Dict[str, Any]], classification: Dict[str, Any]) -> RouteResult:
    """Router output with every RouteResult key present (the router's own dicts already are)."""
    if not out:
        return empty_route_result(classification)
    results = out.get("results") or []
    route: RouteResult = {
        "results": results,
        "context": out.get("context") or "",
        "source": out.get("source") or "none",
        "query_info": out.get("query_info") or classification,
        "result_count": out.get("result_count", len(results)),
    }
    if out.get("prebuilt_context"):
        route["prebuilt_context"] = True
    return route


# Campus intents → (ChromaDB sources, n for top_results, n for complete_list, label).
# Same numbers as QueryRouter._route_dining/_housing/_transit/_tuition. The label is
# what the router passes to ContextBuilder; the RouteResult source is "vector_<label>".
_CAMPUS_ROUTES: Dict[str, Tuple[Tuple[str, ...], int, int, str]] = {
    "dining_info": (("dining",), 5, 20, "dining"),
    "housing_info": (("housing",), 10, 50, "housing"),
    "transit_info": (("transit",), 5, 20, "transit"),
    "financial_info": (("tuition", "financial_aid"), 10, 30, "tuition"),
}
# The ReAct agent may call search_campus for a query the classifier didn't put in a
# campus intent. Then search every campus source, 5 hits each, and let rerank sort it out.
_ALL_CAMPUS = (("dining", "housing", "transit", "tuition", "financial_aid"), 5, 5, "campus")

_EECS_RESOURCE_INTENTS = frozenset({
    "eecs_research_info",
    "eecs_facility_info",
    "eecs_student_org_info",
    "eecs_grad_admissions_info",
    "eecs_scholarship_info",
    "eecs_career_info",
    "eecs_leadership_info",
    "eecs_advising_info",
})


def _campus_search(
    router: Any, query: str, sources: Sequence[str], n: int, label: str, classification: Dict[str, Any]
) -> RouteResult:
    """QueryRouter._route_campus_vector / _route_tuition, with the ChromaDB step
    going through BabyJayRetriever so it is traced as a retriever run."""
    hits: List[Dict[str, Any]] = []
    for source in sources:
        retriever = BabyJayRetriever(source_filter=source, k=n, backend=router.vector_retriever)
        hits.extend(documents_to_results(retriever.invoke(query)))
    hits = router._rerank(query, hits, top_k=min(n, 10))
    context = router.context_builder.build(
        query, {"results": hits, "source": label, "query_info": classification}
    )
    return {
        "results": hits,
        "context": context,
        "source": f"vector_{label}",
        "query_info": classification,
        "result_count": len(hits),
    }


# ── live classes.ku.edu lookup helpers ───────────────────────────────────────

_LIVE_SOURCE = "classes.ku.edu (live)"


def _live_enabled() -> bool:
    """BABYJAY_LIVE_LOOKUP=0 turns the live tool off (see app.graph.config)."""
    return os.getenv("BABYJAY_LIVE_LOOKUP", "1") != "0"


def _live_topic(query: str, classification: Dict[str, Any]) -> Optional[str]:
    """What to type into classes.ku.edu: the course code if there is one, otherwise
    the topic left after LiveCourseIntentDetector strips the filler words."""
    code = (classification.get("entities") or {}).get("course_code")
    if code:
        return code
    from app.tools.intent_detector import LiveCourseIntentDetector
    # _extract_topic only uses the module's regexes and word lists, so skip __init__,
    # which embeds the intent anchor phrases through the OpenAI API.
    detector = LiveCourseIntentDetector.__new__(LiveCourseIntentDetector)
    return detector._extract_topic(query)


def _live_careers(topic: str) -> List[str]:
    """Careers to search, in order. KU numbers undergraduate courses below 500;
    500+ can be either, so try Graduate (lookup_course's default) first."""
    number = re.search(r"\b(\d{3,4})\b", topic)
    if number and int(number.group(1)) < 500:
        return ["Undergraduate"]
    return ["Graduate", "Undergraduate"]


def _section_line(section: Dict[str, Any]) -> str:
    parts = [
        section.get("course") or "",
        section.get("topic") or "",
        section.get("type") or "",
        f"Instructor: {section['instructor']}" if section.get("instructor") else "",
        " ".join(p for p in (section.get("days"), section.get("time")) if p),
        section.get("location") or "",
        f"Seats: {section['seats']}" if section.get("seats") not in (None, "") else "",
        f"Class #{section['class_number']}" if section.get("class_number") else "",
    ]
    return " | ".join(p for p in parts if p)


# ── the tools ────────────────────────────────────────────────────────────────

@tool
def search_faculty(query: str, classification: Optional[Dict[str, Any]] = None) -> RouteResult:
    """Find KU faculty by exact name, full department list, or research area
    (JSON lookup + ChromaDB semantic search + cross-encoder rerank)."""
    router = _router()
    c = _classify(router, query, classification)
    entities, scope = _entities_and_scope(c)
    return _as_route_result(router._route_faculty(query, entities, scope, c, True), c)


@tool
def search_courses(query: str, classification: Optional[Dict[str, Any]] = None) -> RouteResult:
    """Look up KU courses: exact course code from the catalog JSON, otherwise
    hybrid vector + BM25 search over course descriptions."""
    router = _router()
    c = _classify(router, query, classification)
    entities, scope = _entities_and_scope(c)
    return _as_route_result(router._route_courses(query, entities, scope, c, True), c)


@tool
def search_campus(query: str, classification: Optional[Dict[str, Any]] = None) -> RouteResult:
    """Dining, housing, transit, tuition and financial aid, via BabyJayRetriever
    filtered to the matching source, then reranked."""
    router = _router()
    c = _classify(router, query, classification)
    sources, n_top, n_all, label = _CAMPUS_ROUTES.get(c.get("intent", ""), _ALL_CAMPUS)
    n = n_all if c.get("scope") == "complete_list" else n_top
    return _campus_search(router, query, sources, n, label, c)


@tool
def search_eecs(query: str, classification: Optional[Dict[str, Any]] = None) -> RouteResult:
    """EECS degree programs, research labs, facilities, student orgs, grad
    admissions, scholarships, careers, leadership and advising."""
    router = _router()
    c = _classify(router, query, classification)
    intent = c.get("intent", "")
    if intent in _EECS_RESOURCE_INTENTS:
        return _as_route_result(router._route_eecs_resources(intent, query, c, True), c)
    # eecs_program_info, or a non-EECS intent when the ReAct agent picked this tool.
    entities, scope = _entities_and_scope(c)
    return _as_route_result(router._route_eecs_program(query, entities, scope, c, True), c)


@tool
def search_buildings(query: str, classification: Optional[Dict[str, Any]] = None) -> RouteResult:
    """Campus offices and buildings from offices.json, falling back to vector search."""
    router = _router()
    c = _classify(router, query, classification)
    office = router._route_offices(query, c)
    if office.get("context"):
        return _as_route_result(office, c)
    return _as_route_result(router._route_vector_fallback(query, "building_info", c), c)


@tool
def vector_search(query: str, classification: Optional[Dict[str, Any]] = None) -> RouteResult:
    """General semantic search across the whole KU knowledge base (admissions,
    calendar, libraries, recreation, safety, anything unclassified)."""
    router = _router()
    c = _classify(router, query, classification)
    return _as_route_result(router._route_vector_fallback(query, c.get("intent", "general"), c), c)


@tool
def live_course_lookup(query: str, classification: Optional[Dict[str, Any]] = None) -> RouteResult:
    """Live seats, sections, instructors and meeting times from classes.ku.edu
    (app/tools/live_course_lookup.py). Returns an empty result on any network error."""
    # Doesn't need the router unless it has to classify, so ChromaDB isn't loaded for it.
    c = classification or _classify(_router(), query, None)
    if not _live_enabled():
        return empty_route_result(c)
    topic = _live_topic(query, c)
    if not topic:
        return empty_route_result(c)

    from app.tools import live_course_lookup as live

    for career in _live_careers(topic):
        try:
            found = live.lookup_course(topic, career=career)
        except Exception:
            found = {"success": False}
        if not (found.get("success") and found.get("sections")):
            continue
        meta = {"source": _LIVE_SOURCE, "semester": found.get("semester"),
                "career": career, "fetched_at": found.get("timestamp")}
        results = [
            {**section, "content": _section_line(section), "metadata": dict(meta)}
            for section in found["sections"]
        ]
        return {
            "results": results,
            "context": f"[Source: {_LIVE_SOURCE}]\n" + live.format_sections_for_chat(found),
            "source": "live_course_lookup",
            "query_info": c,
            "result_count": len(results),
        }
    return empty_route_result(c)


ALL_TOOLS: List[BaseTool] = [
    search_faculty,
    search_courses,
    search_campus,
    search_eecs,
    search_buildings,
    vector_search,
    live_course_lookup,
]
TOOLS_BY_NAME: Dict[str, BaseTool] = {t.name: t for t in ALL_TOOLS}

# Mirrors the if/elif chain in QueryRouter.route(). Anything not listed → DEFAULT_TOOL.
INTENT_TO_TOOL: Dict[str, str] = {
    "faculty_search": "search_faculty",
    "course_info": "search_courses",
    "dining_info": "search_campus",
    "housing_info": "search_campus",
    "transit_info": "search_campus",
    "financial_info": "search_campus",
    "building_info": "search_buildings",
    "eecs_program_info": "search_eecs",
    "eecs_research_info": "search_eecs",
    "eecs_facility_info": "search_eecs",
    "eecs_student_org_info": "search_eecs",
    "eecs_grad_admissions_info": "search_eecs",
    "eecs_scholarship_info": "search_eecs",
    "eecs_career_info": "search_eecs",
    "eecs_leadership_info": "search_eecs",
    "eecs_advising_info": "search_eecs",
}
DEFAULT_TOOL = "vector_search"
LIVE_TOOL = "live_course_lookup"   # added alongside the intent's tool when the live-intent detector fires


def tool_for_intent(intent: str) -> str:
    return INTENT_TO_TOOL.get(intent, DEFAULT_TOOL)
