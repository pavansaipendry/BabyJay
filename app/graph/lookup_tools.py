"""
Exact-lookup tools over the structured KU database, for the agentic variant.

Each tool takes typed arguments that Claude fills in (course codes, a person's
name, career and residency, a semester), runs one query in app.structured.store
and returns a RouteResult whose `results` are the exact rows and whose
`context` is those rows as text. search_knowledge_base wraps the existing
hybrid retrieval (QueryRouter.route: BM25 + vectors + cross-encoder rerank) for
everything that is not a table: descriptions of programs, dining, transit,
admissions, policies.

Tool docstrings and Field descriptions are what Claude reads when it picks a
tool, so keep them accurate and short. Tools never raise for "nothing found":
they return an empty RouteResult, which the agent sees as NO_ROWS.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from app.graph.state import RouteResult, empty_route_result
from app.structured import semantic, store

NO_ROWS = "No matching rows."
_DESC_CHARS = 350


def _line(parts: List[Optional[str]]) -> str:
    return " | ".join(p for p in parts if p)


def _as_result(source: str, label: str, rows: List[Dict[str, Any]], lines: List[str]) -> RouteResult:
    if not rows:
        return {**empty_route_result({}), "source": source}
    results = [{**r, "content": line, "metadata": {"source": source}} for r, line in zip(rows, lines)]
    return {
        "results": results,
        "context": f"[Source: {label}]\n" + "\n".join(f"- {l}" for l in lines),
        "source": source,
        "query_info": {},
        "result_count": len(results),
    }


# ── lookup_course ─────────────────────────────────────────────────────────────

class CourseArgs(BaseModel):
    codes: Optional[str] = Field(None, description='One or more course codes, e.g. "EECS 168" or "EECS 168, EECS 649".')
    query: Optional[str] = Field(None, description='Topic keywords to search course titles and descriptions, e.g. "computer networks".')
    subject: Optional[str] = Field(None, description='Subject code to limit a topic search, e.g. "EECS", "MATH".')
    level: Optional[str] = Field(None, description='"undergraduate" or "graduate", to limit a topic search.')
    prerequisite_chain_for: Optional[str] = Field(
        None, description="A course code; returns that course plus every course in its prerequisite chain.")


def _course_line(r: Dict[str, Any], full: bool) -> str:
    desc = r.get("description") or ""
    if not full and len(desc) > _DESC_CHARS:
        desc = desc[:_DESC_CHARS].rsplit(" ", 1)[0] + "..."
    return _line([
        f"{r['code']}: {r.get('title') or ''}",
        f"{r['credits']} credit hours" if r.get("credits") is not None else None,
        r.get("level"),
        f"Prerequisites: {r['prerequisites']}" if r.get("prerequisites") else "Prerequisites: none listed",
        f"Corequisites: {r['corequisites']}" if r.get("corequisites") else None,
        f"Prerequisite chain depth {r['chain_depth']}" if "chain_depth" in r else None,
        f"Description: {desc}" if desc else None,
    ])


def _lookup_course(codes: Optional[str] = None, query: Optional[str] = None, subject: Optional[str] = None,
                   level: Optional[str] = None, prerequisite_chain_for: Optional[str] = None) -> RouteResult:
    rows = store.lookup_course(codes=codes, query=query, subject=subject, level=level,
                               prerequisite_chain_for=prerequisite_chain_for)
    exact = bool(codes and store.course_codes(codes)) and not prerequisite_chain_for
    return _as_result("structured_courses", "KU course catalog", rows, [_course_line(r, exact) for r in rows])


lookup_course = StructuredTool.from_function(
    func=_lookup_course,
    name="lookup_course",
    description=(
        "KU course catalog rows: title, credit hours, level, prerequisites, corequisites, description. "
        "Give course codes for exact rows, prerequisite_chain_for for the full prerequisite chain, "
        "or query (+ subject / level) to find courses on a topic."
    ),
    args_schema=CourseArgs,
)


# ── find_faculty ──────────────────────────────────────────────────────────────

class FacultyArgs(BaseModel):
    name: Optional[str] = Field(None, description='Person\'s name or last name, e.g. "Fengjun Li".')
    research_area: Optional[str] = Field(None, description='Research topic keywords, e.g. "cybersecurity", "robotics".')
    department: Optional[str] = Field(None, description='Department, e.g. "EECS", "Mathematics". Use EECS for computer science.')


def _faculty_line(r: Dict[str, Any]) -> str:
    return _line([
        r["name"],
        r.get("department"),
        f"Email: {r['email']}" if r.get("email") else None,
        f"Phone: {r['phone']}" if r.get("phone") else None,
        f"Office: {r['office']}" if r.get("office") else None,
        f"Research: {r['research_interests']}" if r.get("research_interests") else None,
        f"Profile: {r['profile_url']}" if r.get("profile_url") else None,
    ])


def _find_faculty(name: Optional[str] = None, research_area: Optional[str] = None,
                  department: Optional[str] = None) -> RouteResult:
    hits = semantic.faculty_hits(research_area, department) if research_area and not name else []
    rows = store.find_faculty(name=name, research_area=research_area, department=department, semantic_hits=hits)
    return _as_result("structured_faculty", "KU faculty directory", rows, [_faculty_line(r) for r in rows])


find_faculty = StructuredTool.from_function(
    func=_find_faculty,
    name="find_faculty",
    description=(
        "KU faculty directory rows: name, department, email, phone, office, research interests, profile URL. "
        "Search by name, or by research_area (optionally within a department)."
    ),
    args_schema=FacultyArgs,
)


# ── get_tuition ───────────────────────────────────────────────────────────────

class TuitionArgs(BaseModel):
    career: Optional[str] = Field(None, description='"undergraduate", "graduate", "law" or "pharmd".')
    residency: Optional[str] = Field(None, description='"resident" (in-state) or "non_resident" (out-of-state).')
    credit_hours: Optional[float] = Field(
        None, description="Credit hours, to compute tuition plus mandatory fees for one semester.")
    term: Optional[str] = Field(None, description='"fall_spring" (default) or "summer".')
    school: Optional[str] = Field(None, description='School whose course fee to add, e.g. "engineering", "business".')
    topic: Optional[str] = Field(
        None, description='Other tuition facts to look up, e.g. "refund policy", "payment plan", "late fee", "cost of attendance".')


def _money(x: float) -> str:
    return f"${x:,.2f}"


def _get_tuition(career: Optional[str] = None, residency: Optional[str] = None, credit_hours: Optional[float] = None,
                 term: Optional[str] = None, school: Optional[str] = None, topic: Optional[str] = None) -> RouteResult:
    out = store.get_tuition(career=career, residency=residency, credit_hours=credit_hours,
                            term=term or "fall_spring", school=school, topic=topic)
    rows: List[Dict[str, Any]] = []
    lines: List[str] = []
    for r in out.get("rates", []):
        rows.append(r)
        lines.append(_line([
            f"Tuition {r['academic_year']}: {r['career'].replace('_', ' ')}, {r['residency'].replace('_', '-')}",
            f"{r['per_credit_hour_text']} per credit hour",
            f"estimated annual (30 hours): {r['annual_estimate_text']}" if r.get("annual_estimate_text") else None,
            r.get("note"),
        ]))
    for r in out.get("estimate", []):
        rows.append(r)
        lines.append(f"Estimate: {r['item']}: {_money(r['amount'])} ({r['calculation']})")
    if career or credit_hours:
        for r in out.get("mandatory_fees", []):
            rows.append(r)
            hi = f"{r['max_hours']:g}" if r["max_hours"] is not None else "+"
            bracket = f"{r['min_hours']:g}-{hi} hours" if r["max_hours"] is not None else f"{r['min_hours']:g}+ hours"
            lines.append(f"Mandatory fee: {r['fee'].replace('_', ' ')}, {r['career']}, {r['term'].replace('_', '/')}, "
                         f"{bracket}: {r['text']}")
    for r in out.get("college_fees", []):
        rows.append(r)
        lines.append(f"Course fee: {r['school'].replace('_', ' ')}: {r['text']} per credit hour")
    for r in out.get("facts", []):
        rows.append(r)
        lines.append(f"{r['section']} > {r['item']}: {r['value']}")
    return _as_result("structured_tuition", "KU tuition and fees", rows, lines)


get_tuition = StructuredTool.from_function(
    func=_get_tuition,
    name="get_tuition",
    description=(
        "KU tuition per credit hour by career and residency, mandatory fees, school course fees, and an "
        "itemized semester estimate when credit_hours is given. Use topic for refunds, payment plans, "
        "late fees and cost of attendance."
    ),
    args_schema=TuitionArgs,
)


# ── get_housing ───────────────────────────────────────────────────────────────

class HousingArgs(BaseModel):
    name: Optional[str] = Field(None, description='Hall or apartment name, e.g. "Corbin", "Jayhawker Towers".')
    category: Optional[str] = Field(None, description='"residence_hall", "scholarship_hall" or "apartment".')
    max_annual: Optional[float] = Field(None, description="Only rooms at or below this annual price in dollars.")
    topic: Optional[str] = Field(
        None, description='Other housing facts, e.g. "application deadline", "dining plan", "contact", "gender inclusive".')


def _get_housing(name: Optional[str] = None, category: Optional[str] = None, max_annual: Optional[float] = None,
                 topic: Optional[str] = None) -> RouteResult:
    out = store.get_housing(name=name, category=category, max_annual=max_annual, topic=topic)
    rows: List[Dict[str, Any]] = []
    lines: List[str] = []
    for r in out.get("rates", []):
        rows.append(r)
        lines.append(_line([
            f"{r['name']} ({r['category'].replace('_', ' ')})",
            r.get("room_type"),
            f"{r['annual_text']}/year" if r.get("annual_text") else None,
            f"{r['semester_text']}/semester" if r.get("semester_text") else None,
            f"Bath: {r['bath']}" if r.get("bath") else None,
            r.get("note"),
            f"rates for {r['academic_year']}" if r.get("academic_year") else None,
        ]))
    for r in out.get("facts", []):
        rows.append(r)
        lines.append(f"{r['section']} > {r['item']}: {r['value']}")
    return _as_result("structured_housing", "KU housing rates", rows, lines)


get_housing = StructuredTool.from_function(
    func=_get_housing,
    name="get_housing",
    description=(
        "KU on-campus housing rows: every residence hall, scholarship hall and apartment with room type, "
        "annual and semester price (cheapest first) and bath type. Filter by name, category or max_annual; "
        "use topic for applications, deadlines, dining plans and contacts. With no arguments, lists all rooms."
    ),
    args_schema=HousingArgs,
)


# ── get_academic_dates ────────────────────────────────────────────────────────

class DatesArgs(BaseModel):
    semester: Optional[str] = Field(None, description='e.g. "Spring 2026", "Fall 2025", "Summer 2026".')
    event: Optional[str] = Field(
        None, description='What date, e.g. "first day of classes", "finals", "last day to drop without a W", '
                          '"spring break", "refund", "graduation application".')


def _get_academic_dates(semester: Optional[str] = None, event: Optional[str] = None) -> RouteResult:
    rows = store.get_academic_dates(semester=semester, event=event)
    lines = [f"{r['semester']}: {r['event']}: {r['date_text']}" for r in rows]
    return _as_result("structured_calendar", "KU academic calendar", rows, lines)


get_academic_dates = StructuredTool.from_function(
    func=_get_academic_dates,
    name="get_academic_dates",
    description=(
        "KU academic calendar rows (Fall 2025 to Fall 2026): first and last day of classes, finals, breaks, "
        "add/drop and withdrawal deadlines, refund schedule, enrollment and graduation dates."
    ),
    args_schema=DatesArgs,
)


# ── search_knowledge_base (existing hybrid retrieval) ─────────────────────────

class SearchArgs(BaseModel):
    query: str = Field(description="A specific, standalone search query about one topic.")


def _search_knowledge_base(query: str) -> RouteResult:
    from app.graph.deps import get_router
    out = get_router().route(query) or {}
    results = out.get("results") or []
    if not (out.get("context") or "").strip():
        return empty_route_result(out.get("query_info") or {})
    return {
        "results": results,
        "context": out["context"],
        "source": out.get("source") or "knowledge_base",
        "query_info": out.get("query_info") or {},
        "result_count": out.get("result_count", len(results)),
    }


search_knowledge_base = StructuredTool.from_function(
    func=_search_knowledge_base,
    name="search_knowledge_base",
    description=(
        "Semantic + keyword search over all of KU's text: degree programs, research labs, dining, buses, "
        "libraries, admissions, offices, policies, and anything the lookup tools don't cover. "
        "One topic per call."
    ),
    args_schema=SearchArgs,
)


LOOKUP_TOOLS: List[BaseTool] = [lookup_course, find_faculty, get_tuition, get_housing, get_academic_dates]
AGENTIC_TOOLS: List[BaseTool] = LOOKUP_TOOLS + [search_knowledge_base]
FALLBACK_TOOL = "search_knowledge_base"


def agentic_tools(live: bool = False) -> List[BaseTool]:
    """The agentic variant's tools; live=True adds the classes.ku.edu lookup."""
    tools = list(AGENTIC_TOOLS)
    if live:
        from app.graph.tools import live_course_lookup
        tools.append(_live_tool(live_course_lookup))
    return tools


def _live_tool(tool: BaseTool) -> BaseTool:
    def _run(query: str) -> RouteResult:
        return tool.invoke({"query": query})

    return StructuredTool.from_function(
        func=_run,
        name=tool.name,
        description=(
            "Live classes.ku.edu data for the current semester only: sections, seats, instructors, "
            "meeting times. Not for credits or prerequisites (use lookup_course)."
        ),
        args_schema=SearchArgs,
    )
