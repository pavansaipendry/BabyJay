"""
Offline fakes for testing app/graph without ChromaDB, data/ or API keys.

    deps, calls = make_fake_deps()
    graph = build_graph(deps)
    ...
    assert calls == [("search_faculty", "who teaches robotics")]

Every piece's tests should build on these so they agree on behaviour.
"""

from typing import Any, Callable, Dict, List, Optional, Tuple

from langchain_core.runnables import RunnableLambda
from langchain_core.tools import BaseTool, tool

from app.graph.deps import Chains, GraphDeps
from app.graph.state import RouteResult, empty_route_result
from app.graph.tools import ALL_TOOLS

# Keyword → intent, enough to drive routing in tests.
_FAKE_INTENTS = [
    ("professor", "faculty_search"),
    ("faculty", "faculty_search"),
    ("eecs 1", "course_info"),
    ("eecs 2", "course_info"),
    ("course", "course_info"),
    ("dining", "dining_info"),
    ("eat", "dining_info"),
    ("bus", "transit_info"),
    ("tuition", "financial_info"),
    ("housing", "housing_info"),
]


def fake_classify(query: str) -> Dict[str, Any]:
    q = query.lower()
    intent = next((i for kw, i in _FAKE_INTENTS if kw in q), "general")
    return {
        "intent": intent,
        "entities": {},
        "scope": "top_results",
        "confidence": 0.9,
        "method": "regex",
        "original_query": query,
    }


def fake_route_result(tool_name: str, query: str, classification: Dict[str, Any]) -> RouteResult:
    return {
        "results": [{"content": f"{tool_name} hit for {query}", "metadata": {"source": tool_name}}],
        "context": f"[Source: {tool_name}]\n{tool_name} hit for {query}",
        "source": tool_name,
        "query_info": classification,
        "result_count": 1,
    }


def make_fake_tools(
    calls: List[Tuple[str, str]],
    empty_for: Optional[Callable[[str, str], bool]] = None,
) -> Dict[str, BaseTool]:
    """One fake per real tool name. Records (tool_name, query) in `calls`.
    `empty_for(tool_name, query)` → True makes that call return no results."""
    fakes: Dict[str, BaseTool] = {}
    for real in ALL_TOOLS:
        name = real.name

        def _run(query: str, classification: Optional[Dict[str, Any]] = None, _name: str = name) -> RouteResult:
            calls.append((_name, query))
            classification = classification or fake_classify(query)
            if empty_for and empty_for(_name, query):
                return empty_route_result(classification)
            return fake_route_result(_name, query, classification)

        fakes[name] = tool(name, description=real.description)(_run)
    return fakes


def make_fake_chains() -> Chains:
    return Chains(
        answer=RunnableLambda(lambda x: f"ANSWER({x['question']}) using {len(x.get('context', ''))} chars"),
        greeting=RunnableLambda(lambda x: "Hey! What can I help you with?"),
        about=RunnableLambda(lambda x: "I'm BabyJay, KU's campus assistant."),
        clean=RunnableLambda(lambda x: x["question"]),
        followup=RunnableLambda(lambda x: x["question"]),
        classify=RunnableLambda(lambda x: {**fake_classify(x["question"]), "method": "llm_few_shot"}),
        decompose=RunnableLambda(lambda x: [x["question"]]),
    )


def make_fake_deps(
    empty_for: Optional[Callable[[str, str], bool]] = None,
    live_for: Optional[Callable[[str], bool]] = None,
    variant: str = "baseline",
) -> Tuple[GraphDeps, List[Tuple[str, str]]]:
    calls: List[Tuple[str, str]] = []

    def detect_live(query: str) -> Dict[str, Any]:
        return {"needs_live": bool(live_for and live_for(query))}

    deps = GraphDeps(
        classify=fake_classify,
        classify_regex=fake_classify,
        detect_live_intent=detect_live,
        tools=make_fake_tools(calls, empty_for),
        chains=make_fake_chains(),
        variant=variant,
    )
    return deps, calls
