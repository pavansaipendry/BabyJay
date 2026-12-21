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
"""

from typing import List, Optional, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool

from app.graph.state import GraphOutput, Message

_TODO = "implemented on the prompts branch"


def build_react_agent(
    tools: Optional[Sequence[BaseTool]] = None,
    model: Optional[BaseChatModel] = None,
):
    raise NotImplementedError(_TODO)


def ask_react(question: str, history: Optional[List[Message]] = None) -> GraphOutput:
    raise NotImplementedError(_TODO)
