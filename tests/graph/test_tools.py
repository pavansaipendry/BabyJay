"""
Tests for app/graph/retriever.py and app/graph/tools.py. Run offline.

The tools are tested against FakeRouter, which records every call the tools make
into QueryRouter, so these tests pin down that each tool hands the router the
same arguments QueryRouter.route() would. test_search_campus_matches_router_*
go one step further and compare against the real router code; they skip when
the production stack (chromadb, anthropic, ...) isn't installed.
"""

from typing import Any, Dict, List, Optional

import pytest
from langchain_core.documents import Document

from app.graph import tools
from app.graph.retriever import (
    BOOKKEEPING_KEY,
    BabyJayRetriever,
    documents_to_results,
    results_to_documents,
)
from app.graph.state import empty_route_result


# ── fakes ────────────────────────────────────────────────────────────────────

class FakeVectorBackend:
    """Stands in for app.rag.retriever.Retriever: search() returns canned hits per source."""

    def __init__(self, hits_by_source: Optional[Dict[Optional[str], List[Dict[str, Any]]]] = None):
        self.hits_by_source = hits_by_source or {}
        self.calls: List[Dict[str, Any]] = []

    def search(self, query, n_results=5, source_filter=None, min_relevance=0.25):
        self.calls.append({"query": query, "n_results": n_results,
                           "source_filter": source_filter, "min_relevance": min_relevance})
        return [dict(h) for h in self.hits_by_source.get(source_filter, [])][:n_results]


class FakeClassifier:
    def __init__(self, intent: str = "general", entities: Optional[Dict[str, Any]] = None):
        self.intent, self.entities = intent, entities or {}
        self.calls: List[str] = []

    def classify(self, query: str) -> Dict[str, Any]:
        self.calls.append(query)
        return {"intent": self.intent, "entities": self.entities, "scope": "top_results",
                "confidence": 0.9, "method": "regex", "original_query": query}


class FakeContextBuilder:
    def __init__(self):
        self.calls: List[tuple] = []

    def build(self, query, route_result):
        self.calls.append((query, route_result))
        return "".join(f"[Source: {route_result['source']}] {r['content']}\n" for r in route_result["results"])


class FakeRouter:
    """Records the QueryRouter methods the tools call. Every _route_* returns a
    one-hit result tagged with the method name so tests can see which ran."""

    def __init__(self, backend: Optional[FakeVectorBackend] = None, classifier: Optional[FakeClassifier] = None,
                 office_context: str = ""):
        self.vector_retriever = backend or FakeVectorBackend()
        self.classifier = classifier or FakeClassifier()
        self.context_builder = FakeContextBuilder()
        self.office_context = office_context
        self.calls: List[tuple] = []

    def _result(self, name, classification):
        return {"results": [{"content": name}], "context": f"ctx from {name}", "source": name,
                "query_info": classification, "result_count": 1}

    def _rerank(self, query, results, top_k=10):
        self.calls.append(("_rerank", query, top_k, len(results)))
        return results[:top_k]

    def _route_faculty(self, query, entities, scope, classification, use_vector_fallback):
        self.calls.append(("_route_faculty", query, entities, scope, use_vector_fallback))
        return self._result("faculty_searcher", classification)

    def _route_courses(self, query, entities, scope, classification, use_vector_fallback):
        self.calls.append(("_route_courses", query, entities, scope, use_vector_fallback))
        return self._result("course_vector", classification)

    def _route_eecs_program(self, query, entities, scope, classification, use_vector_fallback):
        self.calls.append(("_route_eecs_program", query, entities, scope, use_vector_fallback))
        return self._result("eecs_program_retriever", classification)

    def _route_eecs_resources(self, intent, query, classification, use_vector_fallback):
        self.calls.append(("_route_eecs_resources", intent, query, use_vector_fallback))
        return self._result("eecs_resources_retriever", classification)

    def _route_offices(self, query, classification):
        self.calls.append(("_route_offices", query))
        if self.office_context:
            return {**self._result("offices_retriever", classification), "context": self.office_context}
        return empty_route_result(classification)

    def _route_vector_fallback(self, query, intent, classification):
        self.calls.append(("_route_vector_fallback", query, intent))
        return self._result("vector_retriever", classification)


def classification(intent: str, scope: str = "top_results", **entities) -> Dict[str, Any]:
    return {"intent": intent, "entities": entities, "scope": scope, "confidence": 0.95,
            "method": "regex", "original_query": "q"}


@pytest.fixture
def router(monkeypatch):
    r = FakeRouter()
    monkeypatch.setattr(tools, "_router", lambda: r)
    return r


def needs_production_stack():
    """app.graph.deps imports app.rag.chat, which needs requirements.txt installed."""
    try:
        import app.graph.deps  # noqa: F401
    except ImportError as e:
        pytest.skip(f"production requirements not installed ({e.name})")


def hit(content, source="dining", **extra):
    return {"content": content, "metadata": {"source": source}, **extra}


# ── retriever ────────────────────────────────────────────────────────────────

ROUND_TRIP_CASES = [
    # vector-only hit
    [hit("Mrs. E's dining hall", relevance_score=0.81)],
    # hybrid_merge output: RRF score plus the per-list scores
    [hit("a", hybrid_score=0.03, relevance_score=0.7, bm25_score=4.2), hit("b", hybrid_score=0.01)],
    # BM25-only hit, no relevance_score at all
    [hit("bm25 only", bm25_score=2.0)],
    # a top-level key with the same name as a metadata key must not clobber it
    [{"content": "x", "metadata": {"source": "dining", "name": "inner"}, "name": "outer"}],
    # shapes other retrievers produce: no content, no metadata, None metadata, non-str content
    [{"name": "Dr. Smith", "email": "s@ku.edu"}],
    [{"content": "no metadata"}],
    [{"content": "none metadata", "metadata": None}],
    [{"content": 42, "metadata": {}}],
    [],
]


@pytest.mark.parametrize("hits", ROUND_TRIP_CASES)
def test_documents_round_trip_exactly(hits):
    docs = results_to_documents(hits)
    assert all(isinstance(d, Document) for d in docs)
    assert documents_to_results(docs) == hits


def test_document_carries_content_and_flattened_metadata():
    (doc,) = results_to_documents([hit("Mrs. E's", relevance_score=0.81)])
    assert doc.page_content == "Mrs. E's"
    assert doc.metadata["source"] == "dining"
    assert doc.metadata["relevance_score"] == 0.81
    assert BOOKKEEPING_KEY in doc.metadata


def test_foreign_document_converts_to_content_and_metadata():
    assert documents_to_results([Document(page_content="hi", metadata={"source": "x"})]) == [
        {"content": "hi", "metadata": {"source": "x"}}
    ]


def test_retriever_passes_filter_k_and_threshold_and_keeps_order():
    backend = FakeVectorBackend({"dining": [hit("first", hybrid_score=0.9), hit("second", hybrid_score=0.5)]})
    docs = BabyJayRetriever(source_filter="dining", k=5, backend=backend).invoke("where can I eat")
    assert [d.page_content for d in docs] == ["first", "second"]
    assert backend.calls == [{"query": "where can I eat", "n_results": 5,
                              "source_filter": "dining", "min_relevance": 0.25}]


def test_retriever_with_no_hits_returns_empty_list():
    assert BabyJayRetriever(source_filter="housing", backend=FakeVectorBackend()).invoke("x") == []


def test_retriever_defaults_to_shared_router(monkeypatch):
    needs_production_stack()
    import app.graph.deps as deps
    backend = FakeVectorBackend({None: [hit("anything")]})
    monkeypatch.setattr(deps, "get_router", lambda: FakeRouter(backend=backend))
    docs = BabyJayRetriever().invoke("library hours")
    assert [d.page_content for d in docs] == ["anything"]
    assert backend.calls[0]["source_filter"] is None


# ── classification handling ──────────────────────────────────────────────────

ROUTER_TOOLS = ["search_faculty", "search_courses", "search_campus", "search_eecs",
                "search_buildings", "vector_search"]


@pytest.mark.parametrize("name", ROUTER_TOOLS + ["live_course_lookup"])
def test_tools_do_not_reclassify_when_given_a_classification(router, monkeypatch, name):
    monkeypatch.setattr(tools, "_live_enabled", lambda: False)
    c = classification("dining_info")
    out = tools.TOOLS_BY_NAME[name].invoke({"query": "q", "classification": c})
    assert router.classifier.calls == []
    assert out["query_info"] == c


@pytest.mark.parametrize("name", ROUTER_TOOLS)
def test_tools_classify_once_when_react_agent_sends_only_query(router, name):
    out = tools.TOOLS_BY_NAME[name].invoke({"query": "where do I eat"})
    assert router.classifier.calls == ["where do I eat"]
    assert out["query_info"]["original_query"] == "where do I eat"


@pytest.mark.parametrize("name", ROUTER_TOOLS)
def test_tools_return_every_route_result_key(router, name):
    out = tools.TOOLS_BY_NAME[name].invoke({"query": "q", "classification": classification("general")})
    assert set(out) == {"results", "context", "source", "query_info", "result_count"}


# ── router-backed tools ──────────────────────────────────────────────────────

def test_search_faculty_hands_entities_and_scope_to_router(router):
    c = classification("faculty_search", scope="complete_list", department="eecs")
    out = tools.search_faculty.invoke({"query": "all EECS faculty", "classification": c})
    assert router.calls == [("_route_faculty", "all EECS faculty", {"department": "eecs"}, "complete_list", True)]
    assert out["source"] == "faculty_searcher"


def test_search_courses_hands_entities_and_scope_to_router(router):
    c = classification("course_info", course_code="EECS 168")
    tools.search_courses.invoke({"query": "EECS 168", "classification": c})
    assert router.calls == [("_route_courses", "EECS 168", {"course_code": "EECS 168"}, "top_results", True)]


@pytest.mark.parametrize("intent", sorted(tools._EECS_RESOURCE_INTENTS))
def test_search_eecs_sends_resource_intents_to_resources_retriever(router, intent):
    tools.search_eecs.invoke({"query": "q", "classification": classification(intent)})
    assert router.calls == [("_route_eecs_resources", intent, "q", True)]


@pytest.mark.parametrize("intent", ["eecs_program_info", "general"])
def test_search_eecs_sends_everything_else_to_program_retriever(router, intent):
    tools.search_eecs.invoke({"query": "q", "classification": classification(intent)})
    assert [call[0] for call in router.calls] == ["_route_eecs_program"]


def test_search_buildings_uses_offices_json_when_it_matches(router):
    router.office_context = "[Source: offices_retriever]\nOffice: Registrar"
    out = tools.search_buildings.invoke({"query": "registrar office", "classification": classification("building_info")})
    assert out["context"].startswith("[Source: offices_retriever]")
    assert [call[0] for call in router.calls] == ["_route_offices"]


def test_search_buildings_falls_back_to_vector_search(router):
    out = tools.search_buildings.invoke({"query": "where is Eaton", "classification": classification("building_info")})
    assert router.calls == [("_route_offices", "where is Eaton"),
                            ("_route_vector_fallback", "where is Eaton", "building_info")]
    assert out["source"] == "vector_retriever"


def test_vector_search_passes_the_intent_through(router):
    tools.vector_search.invoke({"query": "when is spring break", "classification": classification("calendar_info")})
    assert router.calls == [("_route_vector_fallback", "when is spring break", "calendar_info")]


# ── search_campus ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("intent,scope,sources,n,label", [
    ("dining_info", "top_results", ["dining"], 5, "dining"),
    ("dining_info", "complete_list", ["dining"], 20, "dining"),
    ("housing_info", "top_results", ["housing"], 10, "housing"),
    ("housing_info", "complete_list", ["housing"], 50, "housing"),
    ("transit_info", "top_results", ["transit"], 5, "transit"),
    ("financial_info", "top_results", ["tuition", "financial_aid"], 10, "tuition"),
    ("financial_info", "complete_list", ["tuition", "financial_aid"], 30, "tuition"),
])
def test_search_campus_matches_router_sources_and_sizes(router, intent, scope, sources, n, label):
    tools.search_campus.invoke({"query": "q", "classification": classification(intent, scope=scope)})
    assert [call["source_filter"] for call in router.vector_retriever.calls] == sources
    assert {call["n_results"] for call in router.vector_retriever.calls} == {n}
    assert {call["min_relevance"] for call in router.vector_retriever.calls} == {0.25}
    assert router.calls == [("_rerank", "q", min(n, 10), 0)]
    assert router.context_builder.calls[0][1]["source"] == label


def test_search_campus_merges_reranks_and_builds_context(router):
    router.vector_retriever.hits_by_source = {
        "tuition": [hit("tuition rate", source="tuition", relevance_score=0.8)],
        "financial_aid": [hit("FAFSA deadline", source="financial_aid", relevance_score=0.7)],
    }
    c = classification("financial_info")
    out = tools.search_campus.invoke({"query": "cost and aid", "classification": c})
    assert out["results"] == [hit("tuition rate", source="tuition", relevance_score=0.8),
                              hit("FAFSA deadline", source="financial_aid", relevance_score=0.7)]
    assert out["source"] == "vector_tuition"
    assert out["result_count"] == 2
    assert out["context"] == "[Source: tuition] tuition rate\n[Source: tuition] FAFSA deadline\n"
    assert out["query_info"] == c


def test_search_campus_with_non_campus_intent_searches_every_campus_source(router):
    tools.search_campus.invoke({"query": "q", "classification": classification("general")})
    assert [call["source_filter"] for call in router.vector_retriever.calls] == [
        "dining", "housing", "transit", "tuition", "financial_aid"]


def test_search_campus_with_nothing_found_returns_empty_result(router):
    out = tools.search_campus.invoke({"query": "q", "classification": classification("dining_info")})
    assert out["results"] == [] and out["result_count"] == 0 and out["context"] == ""


# ── live_course_lookup ───────────────────────────────────────────────────────

SECTION = {"course": "EECS 700", "type": "LEC", "topic": "Deep Reinforcement Learning",
           "instructor": "Smith, Jane", "credits": "3", "class_number": "12345", "seats": 4,
           "seats_status": "open", "enrolled": 26, "max_seats": 30,
           "days": "TuTh", "time": "11:00 AM - 12:15 PM", "location": "LEEP2 1415"}


@pytest.fixture
def live(monkeypatch, router):
    """Replaces the network call with a recorder; set .responses per career."""
    from app.tools import live_course_lookup as live_module

    class Live:
        calls: List[tuple] = []
        responses: Dict[str, Dict[str, Any]] = {}

    def fake_lookup(query, career="Graduate", semester=None, timeout=10.0):
        Live.calls.append((query, career))
        return Live.responses.get(career, {"success": True, "query": query, "career": career,
                                           "semester": "Spring 2026", "timestamp": "t", "sections": []})

    Live.calls, Live.responses = [], {}
    monkeypatch.setattr(live_module, "lookup_course", fake_lookup)
    monkeypatch.setattr(tools, "_live_enabled", lambda: True)
    return Live


def ok(career, sections):
    return {"success": True, "query": "EECS 700", "career": career, "semester": "Spring 2026",
            "timestamp": "2026-01-10 09:00:00", "sections": sections, "total_sections": len(sections)}


def test_live_lookup_formats_sections_into_route_result(live):
    live.responses = {"Graduate": ok("Graduate", [SECTION])}
    c = classification("course_info", course_code="EECS 700")
    out = tools.live_course_lookup.invoke({"query": "seats left in EECS 700?", "classification": c})
    assert live.calls == [("EECS 700", "Graduate")]
    assert out["source"] == "live_course_lookup"
    assert out["result_count"] == 1
    assert out["context"].startswith("[Source: classes.ku.edu (live)]\n")
    assert "Smith, Jane" in out["context"]
    (result,) = out["results"]
    assert result["class_number"] == "12345"
    assert "Instructor: Smith, Jane" in result["content"]
    assert result["metadata"]["source"] == "classes.ku.edu (live)"
    assert out["query_info"] == c


def test_live_lookup_searches_undergraduate_for_low_course_numbers(live):
    live.responses = {"Undergraduate": ok("Undergraduate", [SECTION])}
    tools.live_course_lookup.invoke({"query": "EECS 168 seats",
                                     "classification": classification("course_info", course_code="EECS 168")})
    assert live.calls == [("EECS 168", "Undergraduate")]


def test_live_lookup_tries_undergraduate_when_graduate_is_empty(live):
    live.responses = {"Undergraduate": ok("Undergraduate", [SECTION])}
    out = tools.live_course_lookup.invoke({"query": "EECS 581 seats",
                                           "classification": classification("course_info", course_code="EECS 581")})
    assert live.calls == [("EECS 581", "Graduate"), ("EECS 581", "Undergraduate")]
    assert out["result_count"] == 1


def test_live_lookup_extracts_topic_without_a_course_code(live):
    tools.live_course_lookup.invoke({"query": "how many seats are left in deep reinforcement learning?",
                                     "classification": classification("course_info")})
    topics = {query for query, _ in live.calls}
    assert len(topics) == 1
    assert "reinforcement learning" in topics.pop().lower()


@pytest.mark.parametrize("response", [
    {"success": False, "error": "Request timed out", "query": "EECS 700"},
    ok("Graduate", []),
])
def test_live_lookup_returns_empty_result_on_error_or_no_sections(live, response):
    live.responses = {"Graduate": response, "Undergraduate": response}
    c = classification("course_info", course_code="EECS 700")
    assert tools.live_course_lookup.invoke({"query": "q", "classification": c}) == empty_route_result(c)


def test_live_lookup_swallows_exceptions(monkeypatch, live):
    from app.tools import live_course_lookup as live_module

    def boom(*args, **kwargs):
        raise ConnectionError("no network")

    monkeypatch.setattr(live_module, "lookup_course", boom)
    c = classification("course_info", course_code="EECS 700")
    assert tools.live_course_lookup.invoke({"query": "q", "classification": c}) == empty_route_result(c)


def test_live_lookup_disabled_makes_no_request(live, monkeypatch):
    monkeypatch.setattr(tools, "_live_enabled", lambda: False)
    c = classification("course_info", course_code="EECS 700")
    assert tools.live_course_lookup.invoke({"query": "q", "classification": c}) == empty_route_result(c)
    assert live.calls == []


def test_live_enabled_reads_the_same_env_var_as_config(monkeypatch):
    monkeypatch.setenv("BABYJAY_LIVE_LOOKUP", "0")
    assert tools._live_enabled() is False
    monkeypatch.delenv("BABYJAY_LIVE_LOOKUP")
    assert tools._live_enabled() is True


# ── parity with the real QueryRouter (needs the production requirements) ─────

@pytest.fixture
def real_router(monkeypatch):
    needs_production_stack()
    import app.rag.router as router_module
    from app.rag.context_builder import ContextBuilder

    monkeypatch.setattr(router_module, "_get_reranker", lambda: None)   # no cross-encoder download
    r = router_module.QueryRouter.__new__(router_module.QueryRouter)    # skip __init__: no ChromaDB / JSON
    r._vector_retriever = FakeVectorBackend({
        "dining": [hit("Mrs. E's dining hall", relevance_score=0.8), hit("The Market", relevance_score=0.6)],
        "tuition": [hit("Resident tuition is $X per credit hour", source="tuition", relevance_score=0.7)],
        "financial_aid": [hit("FAFSA priority date", source="financial_aid", relevance_score=0.6)],
    })
    r.context_builder = ContextBuilder()
    monkeypatch.setattr(tools, "_router", lambda: r)
    return r


@pytest.mark.parametrize("intent,legacy", [("dining_info", "_route_dining"), ("financial_info", "_route_tuition")])
def test_search_campus_matches_router_output(real_router, intent, legacy):
    c = classification(intent)
    expected = getattr(real_router, legacy)("where can I eat and what does it cost", {}, "top_results", c)
    got = tools.search_campus.invoke({"query": "where can I eat and what does it cost", "classification": c})
    assert got == expected
