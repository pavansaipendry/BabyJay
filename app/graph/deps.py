"""
Everything the graph needs, bundled so tests can swap in fakes.

build_graph(deps) takes a GraphDeps; production code calls default_deps(),
tests build one from tests/graph/fakes.py. Nothing here touches the network
or ChromaDB until default_deps() / get_router() is actually called.
"""

from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Any, Callable, Dict, Mapping, TYPE_CHECKING

from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool

from app.graph.config import DEFAULT_VARIANT

if TYPE_CHECKING:
    from app.rag.router import QueryRouter


@dataclass(frozen=True)
class Chains:
    answer: Runnable
    greeting: Runnable
    about: Runnable
    clean: Runnable
    followup: Runnable
    classify: Runnable     # few-shot router fallback (reasoning.py), used by few_shot variants
    decompose: Runnable    # chain-of-thought splitter (reasoning.py), used by cot variants


@dataclass(frozen=True)
class GraphDeps:
    classify: Callable[[str], Dict[str, Any]]          # QueryClassifier.classify (regex + its own LLM fallback)
    classify_regex: Callable[[str], Dict[str, Any]]    # same, use_llm_fallback=False
    detect_live_intent: Callable[[str], Dict[str, Any]]  # app.tools.intent_detector.detect_live_course_intent
    tools: Mapping[str, BaseTool]                       # by tool name, see app.graph.tools.TOOLS_BY_NAME
    chains: Chains
    variant: str = DEFAULT_VARIANT                      # one of config.PROMPT_VARIANTS except "react"


@lru_cache(maxsize=1)
def get_router() -> "QueryRouter":
    """One QueryRouter per process: it loads ChromaDB, the faculty JSON and the reranker."""
    from app.rag.router import QueryRouter
    return QueryRouter()


def default_deps(variant: str = DEFAULT_VARIANT) -> GraphDeps:
    """Real dependencies: shared router/classifier, real tools and Claude-backed chains."""
    from app.graph import chains, reasoning, tools
    from app.graph.config import live_lookup_enabled
    from app.tools.intent_detector import detect_live_course_intent

    def _no_live(_query: str) -> Dict[str, Any]:
        return {"needs_live": False}

    classifier = get_router().classifier
    return GraphDeps(
        classify=classifier.classify,
        classify_regex=partial(classifier.classify, use_llm_fallback=False),
        detect_live_intent=detect_live_course_intent if live_lookup_enabled() else _no_live,
        tools=tools.TOOLS_BY_NAME,
        chains=Chains(
            answer=chains.build_answer_chain(),
            greeting=chains.build_greeting_chain(),
            about=chains.build_about_chain(),
            clean=chains.build_clean_chain(),
            followup=chains.build_followup_chain(),
            classify=reasoning.build_classify_chain(),
            decompose=reasoning.build_decompose_chain(),
        ),
        variant=variant,
    )
