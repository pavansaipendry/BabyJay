"""
Agentic RAG variant: Claude picks exact-lookup tools, then answers from their rows.

    START → guard ──(greeting / about / off_topic / invalid)──→ canned → END
              │ rag
              ▼
            select    SELECTOR_MODEL (Haiku) with the tools bound. It may call several
              │       tools in one turn, one per part of the question.
              ▼
            tools     every tool call of that turn, run in parallel
              │──→ select   (again, only when a call found nothing or failed, while
              │              rounds remain; when every call returned rows, go to answer)
              ▼
            answer    ANSWER_MODEL (Sonnet): SYSTEM_PROMPT + ANSWER_RULES, with every
                      tool's rows as the KU database info

Tools are app.graph.lookup_tools.AGENTIC_TOOLS: lookup_course, find_faculty,
get_tuition, get_housing and get_academic_dates over the structured SQLite
data, plus search_knowledge_base (the existing BM25 + vector + reranker
pipeline) for fuzzy questions. When the selector calls nothing on its first
turn, or fails, the question goes to search_knowledge_base as is.

Cost
----
* The selector is Haiku and never writes the answer; its turns are short.
* The selector's system prompt and the answer's system prompt are each sent as a
  content block with cache_control, and the tool list is fixed and sorted the
  same way every call, so the cached prefix (tools + system) is identical across
  questions. Anthropic only caches a prefix above a per-model minimum (4096
  tokens on Haiku 4.5, 1024 on Sonnet 4.6); below it the marker is a no-op.
  `usage` in the output reports cache reads and writes per model so this can be
  checked, not assumed.

Output: GraphOutput (same keys as graph.ask) plus `usage`. `results` interleaves
the tool calls' rows round-robin (first row of each call, then the second, ...),
so every part of a multi-part question is represented near the top.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.runnables.config import get_executor_for_config
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph

from app.graph.config import ANSWER_MAX_TOKENS, ANSWER_MODEL, ANSWER_TEMPERATURE, SELECTOR_MODEL, live_lookup_enabled
from app.graph.lookup_tools import FALLBACK_TOOL, NO_ROWS, agentic_tools
from app.graph.state import GraphOutput, Message, RouteResult, empty_route_result
from app.rag.chat import SYSTEM_PROMPT

MAX_SELECT_ROUNDS = 3          # selector turns per question
MAX_TOOL_CALLS = 8             # tool calls per question, over all rounds
OBSERVATION_CHARS = 3500       # what the selector sees of one tool result
AGENTIC_CONTEXT_CHARS = 10000  # KU database info sent to the answer model, shared by all calls
SELECTOR_MAX_TOKENS = 1024
CACHE = {"type": "ephemeral"}

SELECTOR_SYSTEM_PROMPT = """You plan retrieval for BabyJay, the University of Kansas (KU) campus assistant. You never answer the student yourself. Your job is to call the tools that fetch the KU data needed to answer the student's latest message.

How to choose tools:
- Split the question into its parts and call a tool for every part. A question with two parts (an email and housing options, a start date and a list of courses, tuition and the cheapest dorm) needs at least two tool calls. Make all the calls you can in the same turn; they run in parallel.
- Use the exact-lookup tools for anything that lives in a table:
  - lookup_course: a course's title, credit hours, prerequisites or description (pass the codes); courses on a topic (pass query, and subject="EECS" for computing topics); everything a student must take before a course (prerequisite_chain_for).
  - find_faculty: a person's email, phone, office or research (pass name); who works on a research area (pass research_area, and department="EECS" for computing topics).
  - get_tuition: tuition per credit hour by career and residency, mandatory fees, and an itemized estimate when the student gives credit hours (pass credit_hours). Use topic for refunds, payment plans, late fees and cost of attendance.
  - get_housing: residence halls, scholarship halls and apartments with room types, prices (cheapest first) and bath type. Use topic for applications, deadlines, dining plans and contacts.
  - get_academic_dates: first and last day of classes, finals, breaks, add/drop, withdrawal and refund deadlines, by semester.
- Use search_knowledge_base for everything else (degree programs, research labs, dining, buses, libraries, admissions, offices, policies, advice), and as a second try when a lookup returns "No matching rows."
- Fill arguments with the specific values in the question: course codes, names, semesters, career and residency. Resolve pronouns from the conversation.
- After you see the results, call more tools only for a part that is still not covered. When every part is covered, reply with the single word DONE and no tool calls. Never answer the question in text.
- If the message is not about KU, reply DONE."""

ANSWER_RULES = """

KU DATABASE INFO IN THIS CONVERSATION:
- The database info comes from one or more lookups, one block per lookup. Rows from the course catalog, faculty directory, tuition table, housing rates and academic calendar are exact: use their numbers, names, emails and dates as written.
- Answer every part of the student's question. Say you don't have something only for a part that no block covers.
- When the question needs arithmetic (tuition for some hours, totals, differences, weeks between dates), do it from the rows and show the short calculation."""

ANSWER_ERROR_REPLY = "Sorry, I'm having trouble right now. Please try again in a moment!"
ANSWER_FALLBACK_PREFIX = "I found some information but had trouble formatting it. Here's what I have:\n\n"


# ── dependencies ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class AgenticDeps:
    selector: Runnable                 # list[BaseMessage] → AIMessage (tools already bound)
    answer_model: Runnable             # list[BaseMessage] → AIMessage
    tools: Mapping[str, BaseTool]
    greeting: Runnable                 # chains.build_greeting_chain()
    about: Runnable                    # chains.build_about_chain()
    enhance_prompt: Callable[[str, str], str] = field(default=lambda base, _q: base)


def anthropic_tool_specs(tools: Sequence[BaseTool]) -> List[Dict[str, Any]]:
    """Tools in Anthropic format, in a fixed order, with a cache breakpoint on the last one."""
    from langchain_anthropic.chat_models import convert_to_anthropic_tool
    specs = [dict(convert_to_anthropic_tool(t)) for t in tools]
    if specs:
        specs[-1]["cache_control"] = CACHE
    return specs


def build_selector(model: Optional[BaseChatModel] = None, tools: Optional[Sequence[BaseTool]] = None) -> Runnable:
    tools = list(tools if tools is not None else agentic_tools(live_lookup_enabled()))
    if model is None:
        from langchain_anthropic import ChatAnthropic
        model = ChatAnthropic(model=SELECTOR_MODEL, temperature=0.0, max_tokens=SELECTOR_MAX_TOKENS)
        return model.bind_tools(anthropic_tool_specs(tools)).with_config(run_name="select_tools")
    return model.bind_tools(tools).with_config(run_name="select_tools")


def default_agentic_deps() -> AgenticDeps:
    from app.graph import chains
    from langchain_anthropic import ChatAnthropic

    tools = agentic_tools(live_lookup_enabled())
    return AgenticDeps(
        selector=build_selector(tools=tools),
        answer_model=ChatAnthropic(model=ANSWER_MODEL, temperature=ANSWER_TEMPERATURE,
                                   max_tokens=ANSWER_MAX_TOKENS).with_config(run_name="answer_model"),
        tools={t.name: t for t in tools},
        greeting=chains.build_greeting_chain(),
        about=chains.build_about_chain(),
        enhance_prompt=chains._default_enhance_prompt,
    )


# ── helpers ──────────────────────────────────────────────────────────────────

def selector_system_message() -> SystemMessage:
    return SystemMessage(content=[{"type": "text", "text": SELECTOR_SYSTEM_PROMPT, "cache_control": CACHE}])


def answer_system_message(question: str, enhance: Callable[[str, str], str]) -> SystemMessage:
    """SYSTEM_PROMPT + ANSWER_RULES as one cached block; whatever RLHFOptimizer adds
    for this question goes in a second, uncached block so it can't break the cache."""
    base = SYSTEM_PROMPT + ANSWER_RULES
    blocks: List[Dict[str, Any]] = [{"type": "text", "text": base, "cache_control": CACHE}]
    try:
        enhanced = enhance(base, question) or base
    except Exception:
        enhanced = base
    extra = enhanced[len(base):] if enhanced.startswith(base) else ""
    if extra.strip():
        blocks.append({"type": "text", "text": extra.strip()})
    return SystemMessage(content=blocks)


def _text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")


def _call_label(call: Mapping[str, Any]) -> str:
    args = {k: v for k, v in (call.get("args") or {}).items() if v not in (None, "")}
    return f"{call.get('name')}({', '.join(f'{k}={v!r}' for k, v in args.items())})"


def _observation(result: RouteResult) -> str:
    context = (result.get("context") or "").strip()
    if not context or not result.get("result_count", len(result.get("results") or [])):
        return NO_ROWS
    return context[:OBSERVATION_CHARS]


def share_budget(texts: Sequence[str], budget: int) -> List[str]:
    """Cut each text so all fit in `budget` chars: short ones whole, the rest split
    what is left evenly. Cuts end at a line break when there is one."""
    out = list(texts)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    remaining = budget
    for n, i in enumerate(order):
        share = remaining // (len(order) - n)
        t = texts[i]
        if len(t) > share:
            cut = t.rfind("\n", 0, share)
            t = t[: cut if cut > share // 2 else share] + "\n[...more rows truncated]"
        out[i] = t
        remaining -= min(len(t), remaining)
    return out


def interleave(lists: Sequence[Sequence[Any]]) -> List[Any]:
    """Round-robin merge: first item of each list, then the second of each, ..."""
    out: List[Any] = []
    for i in range(max((len(l) for l in lists), default=0)):
        out.extend(l[i] for l in lists if i < len(l))
    return out


def _add_usage(totals: Dict[str, Dict[str, int]], role: str, message: Any) -> None:
    meta = getattr(message, "usage_metadata", None) or {}
    if not meta:
        return
    t = totals.setdefault(role, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_read": 0, "cache_creation": 0})
    details = meta.get("input_token_details") or {}
    t["calls"] += 1
    t["input_tokens"] += int(meta.get("input_tokens") or 0)
    t["output_tokens"] += int(meta.get("output_tokens") or 0)
    t["cache_read"] += int(details.get("cache_read") or 0)
    t["cache_creation"] += int(details.get("cache_creation") or 0)


# ── graph ────────────────────────────────────────────────────────────────────

class AgenticState(TypedDict, total=False):
    question: str
    history: List[Message]
    response_kind: str
    transcript: List[BaseMessage]     # selector turns and tool messages, this question only
    calls: List[Dict[str, Any]]       # every tool call made, in order
    route_results: List[RouteResult]  # one per call, same order
    rounds: int
    last_round_calls: int             # tool calls made in the latest round
    usage: Dict[str, Dict[str, int]]
    context: str
    answer: str


def _history_messages(history: Optional[List[Message]]) -> List[BaseMessage]:
    from app.graph.agent import _history_messages as convert
    return convert(history)


def build_agentic_graph(deps: Optional[AgenticDeps] = None):
    deps = deps or default_agentic_deps()

    def guard(state: AgenticState) -> Dict[str, Any]:
        from app.graph.graph import classify_turn
        return {"response_kind": classify_turn(state.get("question") or "", state.get("history") or [])}

    def canned(state: AgenticState, config: RunnableConfig) -> Dict[str, Any]:
        from app.graph.graph import canned_answer
        return {"answer": canned_answer(state.get("response_kind"), state.get("question") or "", deps, config),
                "context": ""}

    def select(state: AgenticState, config: RunnableConfig) -> Dict[str, Any]:
        transcript = list(state.get("transcript") or [])
        usage = {k: dict(v) for k, v in (state.get("usage") or {}).items()}
        rounds = state.get("rounds", 0) + 1
        first = not state.get("calls")
        messages = ([selector_system_message()] + _history_messages(state.get("history"))
                    + [HumanMessage(state["question"].strip())] + transcript)
        try:
            msg = deps.selector.invoke(messages, config)
            _add_usage(usage, "selector", msg)
        except Exception:
            msg = AIMessage("")
        calls = list(msg.tool_calls or []) if isinstance(msg, AIMessage) else []
        budget = MAX_TOOL_CALLS - len(state.get("calls") or [])
        calls = [c for c in calls if c.get("name") in deps.tools][:max(budget, 0)]
        if first and not calls:
            # Nothing picked (or the call failed): search the question as asked.
            calls = [{"name": FALLBACK_TOOL, "args": {"query": state["question"].strip()},
                      "id": "fallback-0", "type": "tool_call"}]
        # Text only: the tool_use blocks are rebuilt from `calls` (which may have been trimmed).
        msg = AIMessage(content=_text(msg) if isinstance(msg, AIMessage) else "", tool_calls=calls)
        return {"transcript": transcript + [msg], "rounds": rounds, "usage": usage}

    def after_select(state: AgenticState) -> str:
        last = (state.get("transcript") or [None])[-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else "answer"

    def run_tools(state: AgenticState, config: RunnableConfig) -> Dict[str, Any]:
        calls = list(state["transcript"][-1].tool_calls)

        def run(call: Dict[str, Any]) -> RouteResult:
            try:
                return deps.tools[call["name"]].invoke(call.get("args") or {}, config)
            except Exception as exc:
                return {**empty_route_result({}), "source": call["name"], "error": f"{type(exc).__name__}: {exc}"}

        with get_executor_for_config(config) as pool:
            results = list(pool.map(run, calls))
        tool_messages = [
            ToolMessage(
                content=(f"Tool error: {r['error']}" if r.get("error") else _observation(r)),
                tool_call_id=c["id"], name=c["name"],
            )
            for c, r in zip(calls, results)
        ]
        return {
            "transcript": list(state["transcript"]) + tool_messages,
            "calls": list(state.get("calls") or []) + calls,
            "route_results": list(state.get("route_results") or []) + results,
            "last_round_calls": len(calls),
        }

    def after_tools(state: AgenticState) -> str:
        if state.get("rounds", 0) >= MAX_SELECT_ROUNDS or len(state.get("calls") or []) >= MAX_TOOL_CALLS:
            return "answer"
        # Plan again only when a call of this round found nothing or failed; when every
        # call returned rows, the selector would just say DONE, so skip that Haiku call.
        n = state.get("last_round_calls", 0)
        latest = (state.get("route_results") or [])[-n:] if n else []
        if latest and all(_observation(r) != NO_ROWS and not r.get("error") for r in latest):
            return "answer"
        return "select"

    def answer(state: AgenticState, config: RunnableConfig) -> Dict[str, Any]:
        from app.graph.chains import build_answer_messages
        question = state["question"].strip()
        blocks = [
            (f"[Lookup: {_call_label(c)}]\n{r['context'].strip()}", c)
            for c, r in zip(state.get("calls") or [], state.get("route_results") or [])
            if (r.get("context") or "").strip()
        ]
        context = "\n\n".join(share_budget([b for b, _ in blocks], AGENTIC_CONTEXT_CHARS))
        usage = {k: dict(v) for k, v in (state.get("usage") or {}).items()}
        messages = [answer_system_message(question, deps.enhance_prompt)] + build_answer_messages(
            question, context, state.get("history"))
        try:
            msg = deps.answer_model.invoke(messages, config)
            _add_usage(usage, "answer", msg)
            text = _text(msg).strip() if isinstance(msg, BaseMessage) else str(msg)
        except Exception:
            text = ""
        if not text:
            text = ANSWER_FALLBACK_PREFIX + context[:1500] if context else ANSWER_ERROR_REPLY
        return {"answer": text, "context": context, "usage": usage}

    g = StateGraph(AgenticState)
    g.add_node("guard", guard)
    g.add_node("canned", canned)
    g.add_node("select", select)
    g.add_node("tools", run_tools)
    g.add_node("answer", answer)
    g.add_edge(START, "guard")
    g.add_conditional_edges("guard", lambda s: "select" if s.get("response_kind") == "rag" else "canned",
                            ["select", "canned"])
    g.add_edge("canned", END)
    g.add_conditional_edges("select", after_select, ["tools", "answer"])
    g.add_conditional_edges("tools", after_tools, ["select", "answer"])
    g.add_edge("answer", END)
    return g.compile()


def agentic_output(state: Mapping[str, Any]) -> GraphOutput:
    kind = state.get("response_kind", "rag")
    calls = state.get("calls") or []
    rrs = state.get("route_results") or []
    sources: List[str] = []
    for r in rrs:
        s = r.get("source")
        if s and s != "none" and s not in sources:
            sources.append(s)
    out: Dict[str, Any] = {
        "answer": state.get("answer", ""),
        "context": state.get("context", ""),
        "source": ", ".join(sources) if sources else "none",
        "results": interleave([list(r.get("results") or []) for r in rrs]) if kind == "rag" else [],
        "response_kind": kind,
        "sub_queries": [_call_label(c) for c in calls],
        "usage": state.get("usage") or {},
    }
    return out  # type: ignore[return-value]


@lru_cache(maxsize=1)
def _default_graph():
    return build_agentic_graph()


def ask_agentic(question: str, history: Optional[List[Message]] = None, *, graph=None) -> GraphOutput:
    """One turn through the agentic graph (real tools and Claude unless `graph` is given)."""
    graph = graph if graph is not None else _default_graph()
    config: RunnableConfig = {"run_name": "babyjay:agentic", "tags": ["babyjay", "agentic"],
                              "metadata": {"variant": "agentic", "selector_model": SELECTOR_MODEL}}
    state = graph.invoke({"question": question or "", "history": list(history or [])}, config)
    return agentic_output(state)
