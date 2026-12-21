"""
ReAct agent path.                                                (prompts piece)

The "react" prompt variant: instead of the fixed router graph, a tool-calling
agent (langchain.agents.create_agent, which runs on LangGraph) reasons, picks
tools from app.graph.tools.ALL_TOOLS, observes the results and repeats until it
can answer. Same tools, same data, same answer rules (REACT_SYSTEM_PROMPT), so
the LangSmith experiment shows what a free-form agent costs or gains against
the deterministic router.

Contract
--------
build_react_agent(tools=None, model=None)   compiled agent; defaults to ALL_TOOLS and
                                            ANSWER_MODEL. Cap the loop with a
                                            recursion limit so it can't run away.
ask_react(question, history=None)           GraphOutput, same keys as graph.ask():
                                            context = the tool observations joined,
                                            results = the tools' results in call order,
                                            response_kind = "rag".

How the tools are exposed
-------------------------
The model sees each tool with a single `query` argument (the graph-only
`classification` argument is hidden, so the agent never invents one; the tool
classifies the query itself). Each call returns the tool's formatted context as
the observation the model reads, and keeps the full RouteResult as the
ToolMessage artifact, which is how ask_react() rebuilds `results` exactly.
"""

import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel, Field

from app.graph.config import (
    ANSWER_MAX_TOKENS,
    MAX_CONTEXT_CHARS,
    MAX_HISTORY_MESSAGES,
)
from app.graph.prompts import REACT_GIVE_UP_ANSWER, REACT_MAX_TOOL_CALLS, REACT_SYSTEM_PROMPT
from app.graph.state import GraphOutput, Message, RouteResult, empty_route_result

# One agent step is a model call or a tool round, so this allows exactly REACT_MAX_TOOL_CALLS
# tool rounds plus the model call that writes the final answer.
REACT_RECURSION_LIMIT: int = 2 * REACT_MAX_TOOL_CALLS + 1
# Tool-use turns want a steadier model than free-form chat; the answer rules are
# in the system prompt.
REACT_TEMPERATURE: float = 0.3

NO_RESULTS_OBSERVATION = "No results in the KU database for this search."
_CONTEXT_SEPARATOR = "\n\n---\n\n"
_THOUGHT_LINE_RE = re.compile(r"^\s*(?:\*\*)?thought(?:\*\*)?\s*:.*$", re.IGNORECASE | re.MULTILINE)


class _QueryOnly(BaseModel):
    query: str = Field(
        description="A specific, standalone search query: spell out course codes, "
        "names and places, and don't use pronouns."
    )


def _observation(result: RouteResult) -> str:
    context = (result.get("context") or "").strip()
    if not context or not result.get("result_count", len(result.get("results") or [])):
        return NO_RESULTS_OBSERVATION
    return context[:MAX_CONTEXT_CHARS]


def as_agent_tool(tool: BaseTool) -> BaseTool:
    """Same tool, as the agent sees it: query in, context out, RouteResult kept as artifact."""

    def _run(query: str) -> Tuple[str, RouteResult]:
        try:
            result = tool.invoke({"query": query})
        except Exception as exc:  # a failing source shouldn't end the whole answer
            result = empty_route_result()
            return f"The search failed ({type(exc).__name__}). Try another tool or other words.", result
        return _observation(result), result

    return StructuredTool.from_function(
        func=_run,
        name=tool.name,
        description=tool.description,
        args_schema=_QueryOnly,
        response_format="content_and_artifact",
    )


def _default_answer_model() -> BaseChatModel:
    from app.graph.chains import get_chat_model  # chains piece; imported lazily
    return get_chat_model("answer", temperature=REACT_TEMPERATURE, max_tokens=ANSWER_MAX_TOKENS)


def build_react_agent(
    tools: Optional[Sequence[BaseTool]] = None,
    model: Optional[BaseChatModel] = None,
):
    """Compiled ReAct agent, capped at REACT_RECURSION_LIMIT steps."""
    from langchain.agents import create_agent

    if tools is None:
        from app.graph.tools import ALL_TOOLS
        tools = ALL_TOOLS
    agent = create_agent(
        model or _default_answer_model(),
        tools=[as_agent_tool(t) for t in tools],
        system_prompt=REACT_SYSTEM_PROMPT,
        name="babyjay_react",
    )
    return agent.with_config(
        recursion_limit=REACT_RECURSION_LIMIT, run_name="react_agent", tags=["prompt:react"]
    )


@lru_cache(maxsize=1)
def _default_agent():
    return build_react_agent()


# ─────────────────────────────────────────────────────────────────────────────
# Running it
# ─────────────────────────────────────────────────────────────────────────────

def _history_messages(history: Optional[List[Message]]) -> List[BaseMessage]:
    out: List[BaseMessage] = []
    for m in (history or [])[-MAX_HISTORY_MESSAGES:]:
        content = (m.get("content") or "").strip()
        if not content:
            continue
        out.append(HumanMessage(content) if m.get("role") == "user" else AIMessage(content))
    return out


def _text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)


def strip_thoughts(text: str) -> str:
    """Drop any "Thought: ..." lines the model left in its final answer."""
    return _THOUGHT_LINE_RE.sub("", text).strip()


def react_output(new_messages: Sequence[BaseMessage], hit_limit: bool = False) -> GraphOutput:
    """The agent's messages for this turn → GraphOutput."""
    queries: List[str] = []
    results: List[Dict[str, Any]] = []
    contexts: List[str] = []
    sources: List[str] = []
    answer = ""

    for msg in new_messages:
        if isinstance(msg, AIMessage):
            if msg.tool_calls:
                queries.extend(str(tc["args"].get("query", "")) for tc in msg.tool_calls)
            else:
                answer = strip_thoughts(_text(msg))
        elif isinstance(msg, ToolMessage):
            rr = msg.artifact if isinstance(msg.artifact, dict) else None
            if rr is None:
                continue
            results.extend(rr.get("results") or [])
            if (rr.get("context") or "").strip():
                contexts.append(rr["context"].strip())
            source = rr.get("source")
            if source and source != "none" and source not in sources:
                sources.append(source)

    if hit_limit or not answer:
        answer = REACT_GIVE_UP_ANSWER

    return {
        "answer": answer,
        "context": _CONTEXT_SEPARATOR.join(contexts),
        "source": ", ".join(sources) if sources else "none",
        "results": results,
        "response_kind": "rag",
        "sub_queries": [q for q in queries if q],
    }


def ask_react(
    question: str,
    history: Optional[List[Message]] = None,
    *,
    agent=None,
) -> GraphOutput:
    """Run one turn through the ReAct agent. `agent` is for tests; defaults to the
    process-wide agent over the real tools and ANSWER_MODEL."""
    agent = agent if agent is not None else _default_agent()
    inputs = _history_messages(history) + [HumanMessage(question)]

    last_state: Dict[str, Any] = {"messages": inputs}
    hit_limit = False
    try:
        # Stream state snapshots so a run that hits the step limit still leaves
        # behind everything it retrieved.
        for state in agent.stream({"messages": inputs}, stream_mode="values"):
            last_state = state
    except GraphRecursionError:
        hit_limit = True

    return react_output(last_state.get("messages", [])[len(inputs):], hit_limit=hit_limit)
