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

from typing import Any, Dict, List, Optional

from langchain_core.tools import BaseTool, tool

from app.graph.state import RouteResult

_TODO = "implemented on the tools branch"


@tool
def search_faculty(query: str, classification: Optional[Dict[str, Any]] = None) -> RouteResult:
    """Find KU faculty by exact name, full department list, or research area
    (JSON lookup + ChromaDB semantic search + cross-encoder rerank)."""
    raise NotImplementedError(_TODO)


@tool
def search_courses(query: str, classification: Optional[Dict[str, Any]] = None) -> RouteResult:
    """Look up KU courses: exact course code from the catalog JSON, otherwise
    hybrid vector + BM25 search over course descriptions."""
    raise NotImplementedError(_TODO)


@tool
def search_campus(query: str, classification: Optional[Dict[str, Any]] = None) -> RouteResult:
    """Dining, housing, transit, tuition and financial aid, via BabyJayRetriever
    filtered to the matching source, then reranked."""
    raise NotImplementedError(_TODO)


@tool
def search_eecs(query: str, classification: Optional[Dict[str, Any]] = None) -> RouteResult:
    """EECS degree programs, research labs, facilities, student orgs, grad
    admissions, scholarships, careers, leadership and advising."""
    raise NotImplementedError(_TODO)


@tool
def search_buildings(query: str, classification: Optional[Dict[str, Any]] = None) -> RouteResult:
    """Campus offices and buildings from offices.json, falling back to vector search."""
    raise NotImplementedError(_TODO)


@tool
def vector_search(query: str, classification: Optional[Dict[str, Any]] = None) -> RouteResult:
    """General semantic search across the whole KU knowledge base (admissions,
    calendar, libraries, recreation, safety, anything unclassified)."""
    raise NotImplementedError(_TODO)


@tool
def live_course_lookup(query: str, classification: Optional[Dict[str, Any]] = None) -> RouteResult:
    """Live seats, sections, instructors and meeting times from classes.ku.edu
    (app/tools/live_course_lookup.py). Returns an empty result on any network error."""
    raise NotImplementedError(_TODO)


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
