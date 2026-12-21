"""
The BabyJay StateGraph.                                              (graph piece)

One user turn:

    START → guard ──(greeting / about / off_topic / invalid)──→ canned_reply → END
              │ rag
              ▼
          rewrite        local QueryPreprocessor, clean chain, follow-up chain when history
              ▼
          split          QueryDecomposer + QueryRouter._detect_multi_domain, applied
              │          recursively like QueryRouter.route() does; in the cot
              │          variants, chains.decompose when the regexes decline
              │  Send("retrieve", ...) per sub-query  (map)
              ▼
          retrieve       subgraph: classify (deps.classify, or classify_regex then
              │          chains.classify below 0.7 confidence in the few_shot
              │          variants) → conditional edge on intent →
              │          tool node (INTENT_TO_TOOL), plus live_course_lookup when
              │          the live-intent detector fires
              ▼
          merge          QueryDecomposer.merge_sub_results + ContextBuilder +
              │          MAX_CONTEXT_CHARS cap  (reduce)
              │──(no context and not ku_retry_done)──→ ku_retry → split   (one retry loop)
              ▼
          answer         answer chain → END

The graph only reaches the outside world through GraphDeps (classifier,
live-intent detector, tools, chains), so tests run it on tests/graph/fakes.py.
Guard checks reuse BabyJayChat's own predicates rather than copying them, and
the splitter reuses QueryDecomposer and QueryRouter._detect_multi_domain.

Not ported, because they need per-session state the graph doesn't keep: the
clarifying-question flow, the "only EECS" department filter and the fallback
to the previous turn's context. History is passed in on every call instead.

Public API
----------
build_graph(deps=None)                           compiled graph; deps defaults to default_deps()
run_turn(graph, question, history=None, config=None)
                                                 one turn on a compiled graph → GraphOutput
ask(question, history=None, variant="baseline")  one turn with real deps → GraphOutput;
                                                 variant="react" delegates to agent.ask_react,
                                                 variant="agentic" to agentic.ask_agentic
"""

import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.graph.config import DEFAULT_VARIANT, MAX_CONTEXT_CHARS, PROMPT_VARIANTS
from app.graph.deps import GraphDeps
from app.graph.state import (
    BabyJayState,
    Classification,
    GraphOutput,
    Message,
    RouteResult,
    SubQueryState,
    empty_route_result,
)
from app.graph.tools import LIVE_TOOL, tool_for_intent
from app.rag.chat import BabyJayChat
from app.rag.context_builder import ContextBuilder
from app.rag.query_decomposer import QueryDecomposer
from app.rag.router import QueryRouter

# ── variant switches ─────────────────────────────────────────────────────────
FEW_SHOT_VARIANTS = frozenset({"few_shot", "few_shot_cot"})
COT_VARIANTS = frozenset({"cot", "few_shot_cot"})
# react and agentic run their own graphs (agent.py, agentic.py), not this one.
GRAPH_VARIANTS = tuple(v for v in PROMPT_VARIANTS if v not in ("react", "agentic"))

# QueryClassifier.classify() asks its LLM below this regex confidence; the
# few_shot variants swap that LLM call for chains.classify at the same threshold.
LLM_CLASSIFY_BELOW = 0.7

# QueryRouter.route() recurses into every sub-query with no limit; cap it so a
# pathological split can't loop.
MAX_SPLIT_DEPTH = 4

# ── canned replies, word for word from BabyJayChat.ask() ─────────────────────
EMPTY_REPLY = "I'd be happy to help! What would you like to know about KU?"
INVALID_REPLY = "I didn't quite understand that. Could you rephrase your question?"
OFF_TOPIC_REPLY = (
    "That's a bit outside my area! I'm all about KU — courses, professors, "
    "campus life, dining, housing, and more. Is there anything KU-related I can help you with?"
)
GREETING_FALLBACK = "Hey! What can I help you with today?"
ABOUT_FALLBACK = (
    "I'm BabyJay, KU's campus assistant! I can help you with courses, professors, dining, housing, transit, and more. "
    "I can even check live seat availability and who's teaching a course this semester."
)
ANSWER_ERROR_REPLY = "Sorry, I'm having trouble right now. Please try again in a moment!"
TRUNCATION_NOTE = "\n\n[...additional results truncated for brevity]"

_KU_WORD_RE = re.compile(r"\b(ku|kansas)\b", re.IGNORECASE)

# Every RouteResult in state carries this key while the turn runs:
# (retry round, sub-query index, 0 for the intent's tool / 1 for the live lookup).
# Parallel branches can land in any order; merge sorts on it and strips it.
_ORDER_KEY = "_order"


# ── reuse of the legacy pipeline's own logic ─────────────────────────────────

def _chat_view(history: Optional[List[Message]]) -> BabyJayChat:
    """A BabyJayChat with only its history set, for calling its predicates.

    Skips __init__, which would open Redis, build a QueryRouter and an Anthropic
    client. The predicates used here only read _conversation_history and class
    constants.
    """
    chat = BabyJayChat.__new__(BabyJayChat)
    chat._conversation_history = list(history or [])
    chat.debug = False
    return chat


# _detect_multi_domain only reads the class-level _MULTI_DOMAIN_PAIRS, so an
# uninitialised QueryRouter is enough (no ChromaDB, no JSON, no reranker).
_ROUTER_VIEW = QueryRouter.__new__(QueryRouter)
_DECOMPOSER = QueryDecomposer()
_CONTEXT_BUILDER = ContextBuilder(max_chars=MAX_CONTEXT_CHARS)


def _bot_asked_question(history: Optional[List[Message]]) -> bool:
    """Same rule as BabyJayChat.ask(): the last turn is the bot's and contains a '?'."""
    if not history or history[-1].get("role") != "assistant":
        return False
    return "?" in history[-1].get("content", "")


def _is_followup(question: str, history: Optional[List[Message]]) -> bool:
    if not history:
        return False
    return _chat_view(history)._is_simple_followup(question) or _bot_asked_question(history)


def split_query(query: str, depth: int = 0) -> List[str]:
    """Regex splitter, applied recursively exactly where QueryRouter.route() recurses."""
    if depth < MAX_SPLIT_DEPTH:
        if _DECOMPOSER.should_decompose(query):
            parts = _DECOMPOSER.decompose(query)
            if len(parts) > 1:
                return [sq for p in parts for sq in split_query(p, depth + 1)]
        parts = _ROUTER_VIEW._detect_multi_domain(query)
        if parts:
            return [sq for p in parts for sq in split_query(p, depth + 1)]
    return [query]


def cap_context(context: str, limit: int = MAX_CONTEXT_CHARS) -> str:
    """BabyJayChat.ask()'s cap: cut at the last newline before the limit."""
    if not context or len(context) <= limit:
        return context
    cut = context.rfind("\n", 0, limit)
    if cut == -1:
        cut = limit
    return context[:cut] + TRUNCATION_NOTE


def _round(state: BabyJayState) -> int:
    return 1 if state.get("ku_retry_done") else 0


def _current_results(state: BabyJayState) -> List[RouteResult]:
    """This round's RouteResults in sub-query order, with the order tag stripped."""
    rnd = _round(state)
    mine = [r for r in state.get("route_results", []) if r.get(_ORDER_KEY, (0,))[0] == rnd]
    mine.sort(key=lambda r: r.get(_ORDER_KEY, (rnd, 0, 0)))
    return [{k: v for k, v in r.items() if k != _ORDER_KEY} for r in mine]


def _merged(state: BabyJayState) -> RouteResult:
    results = _current_results(state)
    if not results:
        return empty_route_result()
    if len(results) == 1:
        return results[0]
    return _DECOMPOSER.merge_sub_results(results)


def _invoke_or(chain, payload: Dict[str, Any], config: Optional[RunnableConfig], fallback: str) -> str:
    try:
        return chain.invoke(payload, config) or fallback
    except Exception:
        return fallback


def classify_turn(question: str, history: Optional[List[Message]] = None) -> str:
    """The guard: "rag", or the canned kind (greeting / about / off_topic / invalid).

    Same checks, in the same order, as BabyJayChat.ask(). Shared with the agentic variant.
    """
    question = (question or "").strip()
    history = history or []
    chat = _chat_view(history)
    if not question or not chat._validate_query(question):
        return "invalid"
    # Follow-ups skip greeting/about/off-topic ("his number?" starts with "hi").
    if not _is_followup(question, history):
        if chat._is_greeting(question):
            return "greeting"
        if chat._is_about_bot(question):
            return "about"
        if chat._is_off_topic(question):
            return "off_topic"
    return "rag"


def canned_answer(kind: Optional[str], question: str, chains, config: Optional[RunnableConfig] = None) -> str:
    """The reply for a non-rag turn kind (greeting and about go through their chains)."""
    question = (question or "").strip()
    if kind == "greeting":
        return _invoke_or(chains.greeting, {"question": question}, config, GREETING_FALLBACK)
    if kind == "about":
        return _invoke_or(chains.about, {"question": question}, config, ABOUT_FALLBACK)
    if kind == "off_topic":
        return OFF_TOPIC_REPLY
    return EMPTY_REPLY if not question else INVALID_REPLY


class _BranchInput(TypedDict):
    """Payload of one Send to the retrieve node."""
    query: str
    index: int
    round: int


# ── graph ────────────────────────────────────────────────────────────────────

def build_retrieve_subgraph(deps: GraphDeps):
    """classify → the intent's tool (+ live_course_lookup) for one sub-query."""
    few_shot = deps.variant in FEW_SHOT_VARIANTS

    def classify(state: SubQueryState, config: RunnableConfig) -> Dict[str, Any]:
        query = state["query"]
        if few_shot:
            classification = deps.classify_regex(query)
            if classification.get("confidence", 0.0) < LLM_CLASSIFY_BELOW:
                try:
                    llm = deps.chains.classify.invoke({"question": query}, config)
                    if (
                        isinstance(llm, dict)
                        and llm.get("intent")
                        and llm.get("confidence", 0.0) > classification.get("confidence", 0.0)
                    ):
                        classification = llm
                except Exception:
                    pass  # like QueryClassifier: keep the regex result
        else:
            classification = deps.classify(query)
        try:
            needs_live = bool(deps.detect_live_intent(query).get("needs_live"))
        except Exception:
            needs_live = False
        return {"classification": classification, "needs_live": needs_live}

    def pick_tools(state: SubQueryState) -> List[str]:
        intent = (state.get("classification") or {}).get("intent", "general")
        names = [tool_for_intent(intent)]
        if state.get("needs_live") and LIVE_TOOL not in names and LIVE_TOOL in deps.tools:
            names.append(LIVE_TOOL)
        return names

    def make_tool_node(name: str):
        tool = deps.tools[name]
        rank = 1 if name == LIVE_TOOL else 0

        def run_tool(state: SubQueryState, config: RunnableConfig) -> Dict[str, Any]:
            classification: Classification = state.get("classification") or {}
            try:
                result = tool.invoke({"query": state["query"], "classification": classification}, config)
            except Exception:
                # Tools return an empty result for "nothing found"; a crash
                # (network, missing data) must not sink the whole turn either.
                result = empty_route_result(classification)
            return {"route_results": [{**result, _ORDER_KEY: rank}]}

        return run_tool

    sub = StateGraph(SubQueryState)
    sub.add_node("classify", classify)
    for name in deps.tools:
        sub.add_node(name, make_tool_node(name))
        sub.add_edge(name, END)
    sub.add_edge(START, "classify")
    sub.add_conditional_edges("classify", pick_tools, list(deps.tools))
    return sub.compile()


def build_graph(deps: Optional[GraphDeps] = None):
    """Compile the BabyJay graph. deps defaults to default_deps() (real tools and Claude)."""
    if deps is None:
        from app.graph.deps import default_deps
        deps = default_deps()
    if deps.variant not in GRAPH_VARIANTS:
        raise ValueError(f"graph variant must be one of {GRAPH_VARIANTS}, got {deps.variant!r}")

    chains = deps.chains
    cot = deps.variant in COT_VARIANTS
    retrieve_subgraph = build_retrieve_subgraph(deps)

    # ── nodes ──

    def guard(state: BabyJayState) -> Dict[str, Any]:
        return {"response_kind": classify_turn(state.get("question") or "", state.get("history") or [])}

    def canned_reply(state: BabyJayState, config: RunnableConfig) -> Dict[str, Any]:
        answer = canned_answer(state.get("response_kind"), state.get("question") or "", chains, config)
        return {"answer": answer, "context": "", "source": "none", "sub_queries": []}

    def rewrite(state: BabyJayState, config: RunnableConfig) -> Dict[str, Any]:
        question = state["question"].strip()
        history = state.get("history") or []
        chat = _chat_view(history)
        query = question

        # 1. Typos / text-speak: local preprocessor first, the clean chain only if it found nothing.
        if chat._needs_cleaning(query):
            cleaned = None
            try:
                from app.rag.query_preprocessor import QueryPreprocessor
                pre = QueryPreprocessor().preprocess(query)
                if pre.get("corrections"):
                    cleaned = pre.get("processed") or None
            except Exception:
                cleaned = None
            if cleaned is None:
                try:
                    llm = chains.clean.invoke({"question": query}, config)
                    if llm and len(llm) < len(query) * 3:
                        cleaned = llm.strip()
                except Exception:
                    pass
            if cleaned:
                query = cleaned

        # 2. Follow-ups (or answers to the bot's own question) → standalone question.
        if history and len(query) >= 3 and (chat._is_simple_followup(query) or _bot_asked_question(history)):
            try:
                expanded = chains.followup.invoke({"question": query, "history": history}, config)
                # BabyJayChat keeps the rewrite only when it added something.
                if expanded and len(expanded) > len(query):
                    query = expanded.strip()
            except Exception:
                pass

        return {"search_query": query}

    def split(state: BabyJayState, config: RunnableConfig) -> Dict[str, Any]:
        query = state["search_query"]
        sub_queries = split_query(query)
        if cot and len(sub_queries) == 1:
            try:
                parts = chains.decompose.invoke({"question": query}, config)
                parts = [p.strip() for p in parts if isinstance(p, str) and p.strip()]
                if len(parts) > 1:
                    sub_queries = list(dict.fromkeys(parts))
            except Exception:
                pass
        return {"sub_queries": sub_queries}

    def fan_out(state: BabyJayState) -> List[Send]:
        rnd = _round(state)
        return [
            Send("retrieve", {"query": q, "index": i, "round": rnd})
            for i, q in enumerate(state["sub_queries"])
        ]

    def retrieve(payload: _BranchInput, config: RunnableConfig) -> Dict[str, Any]:
        out = retrieve_subgraph.invoke({"query": payload["query"]}, config)
        return {
            "route_results": [
                {**r, _ORDER_KEY: (payload["round"], payload["index"], r.get(_ORDER_KEY, 0))}
                for r in out.get("route_results", [])
            ]
        }

    def merge(state: BabyJayState) -> Dict[str, Any]:
        merged = _merged(state)
        if state.get("ku_retry_done"):
            # BabyJayChat uses the retry's raw context, without ContextBuilder.
            context = merged.get("context", "")
        else:
            context = _CONTEXT_BUILDER.build(state["search_query"], merged) or merged.get("context", "")
        return {"context": cap_context(context), "source": merged.get("source", "none")}

    def after_merge(state: BabyJayState) -> str:
        if state.get("context") or state.get("ku_retry_done"):
            return "answer"
        query = state["search_query"]
        if _KU_WORD_RE.search(query) or _chat_view(None)._is_off_topic(query):
            return "answer"
        return "ku_retry"

    def ku_retry(state: BabyJayState) -> Dict[str, Any]:
        return {"search_query": f"KU {state['search_query']}", "ku_retry_done": True}

    def answer(state: BabyJayState, config: RunnableConfig) -> Dict[str, Any]:
        context = state.get("context", "")
        payload = {
            "question": state["question"].strip(),
            "context": context,
            "history": state.get("history") or [],
        }
        try:
            text = chains.answer.invoke(payload, config)
        except Exception:
            if context:
                text = (
                    "I found some information but had trouble formatting it. "
                    f"Here's what I have:\n\n{context[:1500]}"
                )
            else:
                text = ANSWER_ERROR_REPLY
        return {"answer": text}

    # ── wiring ──

    g = StateGraph(BabyJayState)
    g.add_node("guard", guard)
    g.add_node("canned_reply", canned_reply)
    g.add_node("rewrite", rewrite)
    g.add_node("split", split)
    g.add_node("retrieve", retrieve)
    g.add_node("merge", merge)
    g.add_node("ku_retry", ku_retry)
    g.add_node("answer", answer)

    g.add_edge(START, "guard")
    g.add_conditional_edges(
        "guard",
        lambda s: "rewrite" if s.get("response_kind") == "rag" else "canned_reply",
        ["rewrite", "canned_reply"],
    )
    g.add_edge("canned_reply", END)
    g.add_edge("rewrite", "split")
    g.add_conditional_edges("split", fan_out, ["retrieve"])
    g.add_edge("retrieve", "merge")
    g.add_conditional_edges("merge", after_merge, ["answer", "ku_retry"])
    g.add_edge("ku_retry", "split")
    g.add_edge("answer", END)
    return g.compile()


def run_turn(
    graph,
    question: str,
    history: Optional[List[Message]] = None,
    config: Optional[RunnableConfig] = None,
) -> GraphOutput:
    """Run one turn on a compiled graph and shape the final state as GraphOutput."""
    state = graph.invoke({"question": question or "", "history": list(history or [])}, config)
    kind = state.get("response_kind", "rag")
    results = list(_merged(state).get("results", [])) if kind == "rag" else []
    return {
        "answer": state.get("answer", ""),
        "context": state.get("context", ""),
        "source": state.get("source", "none"),
        "results": results,
        "response_kind": kind,
        "sub_queries": list(state.get("sub_queries", [])),
    }


@lru_cache(maxsize=len(GRAPH_VARIANTS))
def _graph_for(variant: str):
    from app.graph.deps import default_deps
    return build_graph(default_deps(variant))


def ask(
    question: str,
    history: Optional[List[Message]] = None,
    variant: str = DEFAULT_VARIANT,
) -> GraphOutput:
    """Answer one turn with the real tools and Claude. Graphs are built once per variant."""
    if variant not in PROMPT_VARIANTS:
        raise ValueError(f"variant must be one of {PROMPT_VARIANTS}, got {variant!r}")
    if variant == "react":
        from app.graph.agent import ask_react
        return ask_react(question, history)
    if variant == "agentic":
        from app.graph.agentic import ask_agentic
        return ask_agentic(question, history)
    config: RunnableConfig = {
        "run_name": f"babyjay:{variant}",
        "tags": ["babyjay", variant],
        "metadata": {"variant": variant},
    }
    return run_turn(_graph_for(variant), question, history, config)
