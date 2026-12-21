from app.graph import lookup_tools as lt
from app.graph.agentic import anthropic_tool_specs


def test_tools_return_route_results_with_exact_rows(db):
    out = lt.lookup_course.invoke({"codes": "EECS 678"})
    assert out["source"] == "structured_courses" and out["result_count"] == 1
    assert out["results"][0]["code"] == "EECS 678"
    assert "EECS 678: Introduction to Operating Systems | 4 credit hours" in out["context"]
    assert "Prerequisites: EECS 348 and upper-level EECS eligibility" in out["context"]
    assert out["context"].startswith("[Source: KU course catalog]")


def test_no_rows_is_an_empty_result_not_an_error(db):
    out = lt.find_faculty.invoke({"name": "Nobody Here"})
    assert out["results"] == [] and out["context"] == "" and out["result_count"] == 0
    assert out["source"] == "structured_faculty"


def test_faculty_tool_line(db):
    out = lt.find_faculty.invoke({"name": "Fengjun Li"})
    assert "Email: fli@eecs.ku.edu" in out["context"] and "Office: 2018 Eaton Hall" in out["context"]


def test_tuition_tool_shows_rate_estimate_and_fees(db):
    ctx = lt.get_tuition.invoke({"career": "graduate", "residency": "non_resident", "credit_hours": 9})["context"]
    assert "$1,117.10 per credit hour" in ctx
    assert "Estimate: Base tuition: $10,053.90 (9 credit hours x $1,117.10)" in ctx
    assert "Estimate: Estimated total: $10,613.40" in ctx
    assert "Mandatory fee: student fee, graduate, fall/spring, 6+ hours: $287.10 flat rate" in ctx


def test_tuition_topic_alone_skips_the_fee_table(db):
    ctx = lt.get_tuition.invoke({"topic": "refund policy"})["context"]
    assert "Refund policy" in ctx and "Mandatory fee" not in ctx


def test_housing_and_dates_tools(db):
    housing = lt.get_housing.invoke({"name": "Corbin"})["context"]
    assert "Corbin Hall (residence hall) | 2 person | $8,346/year | $4,173/semester | Bath: Community" in housing
    dates = lt.get_academic_dates.invoke({"semester": "Spring 2026", "event": "first day of classes"})
    assert dates["results"][0]["date_text"] == "Tuesday, January 20, 2026"
    assert "Spring 2026: First day of classes: Tuesday, January 20, 2026" in dates["context"]


def test_search_knowledge_base_wraps_the_router(monkeypatch):
    from app.graph import deps

    class FakeRouter:
        def route(self, query):
            return {"results": [{"content": f"hit {query}"}], "context": f"[Source: x]\nhit {query}",
                    "source": "vector_dining", "query_info": {"intent": "dining_info"}, "result_count": 1}

    monkeypatch.setattr(deps, "get_router", lambda: FakeRouter())
    out = lt.search_knowledge_base.invoke({"query": "weekend dining"})
    assert out["source"] == "vector_dining" and out["results"] == [{"content": "hit weekend dining"}]


def test_search_knowledge_base_empty_context_is_empty(monkeypatch):
    from app.graph import deps

    class EmptyRouter:
        def route(self, query):
            return {"results": [{"content": "x"}], "context": "", "source": "none"}

    monkeypatch.setattr(deps, "get_router", lambda: EmptyRouter())
    assert lt.search_knowledge_base.invoke({"query": "x"})["result_count"] == 0


def test_tool_list_and_live_tool():
    assert [t.name for t in lt.agentic_tools()] == [
        "lookup_course", "find_faculty", "get_tuition", "get_housing", "get_academic_dates", "search_knowledge_base"]
    assert [t.name for t in lt.agentic_tools(live=True)][-1] == "live_course_lookup"


def test_anthropic_specs_are_stable_and_cache_the_whole_tool_list():
    specs = anthropic_tool_specs(lt.agentic_tools())
    assert specs == anthropic_tool_specs(lt.agentic_tools())     # byte-identical prefix every call
    assert [("cache_control" in s) for s in specs] == [False] * (len(specs) - 1) + [True]
    course = specs[0]
    assert course["name"] == "lookup_course"
    assert set(course["input_schema"]["properties"]) == {"codes", "query", "subject", "level", "prerequisite_chain_for"}
    assert all(s["description"] for s in specs)
