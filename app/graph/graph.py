"""
The BabyJay StateGraph.                                              (graph piece)

Planned shape (one user turn):

    START → guard ──(greeting / about / off_topic / invalid)──→ canned_reply → END
              │ rag
              ▼
          rewrite        local QueryPreprocessor, clean chain, follow-up chain when history
              ▼
          split          QueryDecomposer + QueryRouter._detect_multi_domain, applied
              │          recursively like QueryRouter.route() does; in the cot
              │          variants, chains.decompose when the regexes decline
              │  Send("retrieve", SubQueryState) per sub-query  (map)
              ▼
          retrieve       subgraph: classify (deps.classify, or classify_regex then
              │          chains.classify below 0.7 confidence in the few_shot
              │          variants) → conditional edge on intent →
              │          tool node (INTENT_TO_TOOL), plus live_course_lookup when
              │          the live-intent detector fires
              ▼
          merge          QueryDecomposer.merge_sub_results + MAX_CONTEXT_CHARS cap  (reduce)
              │──(no context and not ku_retry_done)──→ ku_retry → split   (one retry loop)
              ▼
          answer         answer chain → END

Guard checks reuse BabyJayChat's own predicates (_is_greeting, _is_about_bot,
_is_off_topic, _is_simple_followup) rather than copying them.

Public API
----------
build_graph(deps=None)                         compiled graph; deps defaults to default_deps()
ask(question, history=None, variant="baseline") run one turn, return GraphOutput;
                                               variant="react" delegates to agent.ask_react
"""

from typing import List, Optional

from app.graph.config import DEFAULT_VARIANT
from app.graph.deps import GraphDeps
from app.graph.state import GraphOutput, Message

_TODO = "implemented on the graph branch"


def build_graph(deps: Optional[GraphDeps] = None):
    raise NotImplementedError(_TODO)


def ask(
    question: str,
    history: Optional[List[Message]] = None,
    variant: str = DEFAULT_VARIANT,
) -> GraphOutput:
    raise NotImplementedError(_TODO)
