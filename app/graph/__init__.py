"""
BabyJay on LangGraph
====================
A LangGraph port of the existing pipeline in app/rag (chat.py → router.py →
retrievers → context_builder). The original modules stay untouched and do the
real retrieval; this package only re-expresses the control flow as a graph and
exposes the retrieval steps as LangChain tools, so every step shows up as its
own run in LangSmith.

Module layout (each piece is owned by one branch, see the PR that added this):

    config.py     shared constants: models, env var names, dataset name   (scaffold)
    state.py      graph state + the RouteResult / GraphOutput contracts    (scaffold)
    deps.py       GraphDeps: what the graph needs injected (for tests)     (scaffold)
    retriever.py  BabyJayRetriever, a LangChain BaseRetriever over ChromaDB (tools piece)
    tools.py      @tool wrappers around the router's retrieval strategies  (tools piece)
    chains.py     ChatAnthropic wrappers + prompt templates + LCEL chains   (chains piece)
    graph.py      StateGraph: guard → split → classify/route → tools → answer (graph piece)
    prompts.py    few-shot examples, CoT and ReAct prompts                   (prompts piece)
    reasoning.py  few-shot classify chain + chain-of-thought decompose chain (prompts piece)
    agent.py      ReAct tool-calling agent over the same tools               (prompts piece)

Prompt variants (config.PROMPT_VARIANTS) are compared as LangSmith experiments.
LangSmith dataset, evaluators and experiment runner live in app/evals.
"""
