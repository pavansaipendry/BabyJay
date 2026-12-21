"""Checks the shared contracts the parallel branches build against. Runs offline."""

from app.graph import tools
from app.graph.state import BabyJayState, GraphOutput, empty_route_result
from tests.graph.fakes import fake_classify, make_fake_deps


def test_every_mapped_intent_points_at_a_real_tool():
    for intent, name in tools.INTENT_TO_TOOL.items():
        assert name in tools.TOOLS_BY_NAME, intent
    assert tools.DEFAULT_TOOL in tools.TOOLS_BY_NAME
    assert tools.LIVE_TOOL in tools.TOOLS_BY_NAME


def test_unknown_intent_falls_back_to_vector_search():
    assert tools.tool_for_intent("calendar_info") == "vector_search"
    assert tools.tool_for_intent("general") == "vector_search"


def test_tools_share_one_input_schema():
    for t in tools.ALL_TOOLS:
        assert set(t.args) == {"query", "classification"}, t.name


def test_route_results_reducer_is_list_concat():
    # Fan-out branches append to route_results; the reducer must concatenate.
    reducer = BabyJayState.__annotations__["route_results"].__metadata__[0]
    assert reducer([1], [2]) == [1, 2]


def test_graph_output_keys_used_by_langsmith():
    assert {"answer", "context", "source", "results"} <= set(GraphOutput.__annotations__)


def test_fake_tools_record_calls_and_honour_empty_for():
    deps, calls = make_fake_deps(empty_for=lambda name, q: name == "vector_search")
    c = fake_classify("who teaches robotics professor")
    out = deps.tools["search_faculty"].invoke({"query": "robotics professor", "classification": c})
    assert out["result_count"] == 1 and out["source"] == "search_faculty"
    empty = deps.tools["vector_search"].invoke({"query": "x", "classification": c})
    assert empty == empty_route_result(c)
    assert calls == [("search_faculty", "robotics professor"), ("vector_search", "x")]


def test_prompt_variants_are_known():
    from app.graph.config import DEFAULT_VARIANT, PROMPT_VARIANTS
    assert DEFAULT_VARIANT in PROMPT_VARIANTS
    assert {"baseline", "few_shot", "cot", "few_shot_cot", "react", "agentic"} == set(PROMPT_VARIANTS)


def test_tools_accept_a_missing_classification_for_the_react_agent():
    deps, calls = make_fake_deps()
    out = deps.tools["search_courses"].invoke({"query": "EECS 168 course"})
    assert out["query_info"]["intent"] == "course_info"


def test_every_module_imports():
    import importlib
    for m in ["config", "state", "deps", "retriever", "tools", "chains", "prompts", "reasoning", "agent", "graph"]:
        importlib.import_module(f"app.graph.{m}")
    importlib.import_module("app.evals.langsmith_eval")
