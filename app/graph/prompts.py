"""
Prompt-engineering assets.                                       (prompts piece)

All experimental prompts live here so they can be versioned, diffed and
compared as LangSmith experiments (see PROMPT_VARIANTS in config.py). The
production prompts that only got ported (SYSTEM_PROMPT, greeting, cleaning, ...)
stay in app/rag/chat.py and are used from chains.py.

Contents
--------
ROUTER_FEW_SHOT_EXAMPLES   list of {"question", "label"} pairs, label being the JSON
                           QueryClassifier returns. Cover every intent in
                           app.graph.tools.INTENT_TO_TOOL, including the hard cases
                           the regex gets wrong (bare department names, "history of
                           KU", person-name + email). Must not reuse any question
                           from the 46-case eval set, or the eval is contaminated.
ROUTER_SYSTEM_PROMPT       intents, entity fields and output format (from
                           QueryClassifier._classify_with_llm, extended).
DECOMPOSE_COT_PROMPT       think step by step about which separate facts the
                           question needs, then emit a final JSON list of
                           standalone sub-questions. Only the final list is parsed;
                           the reasoning stays in the LangSmith trace.
DECOMPOSE_FEW_SHOT_EXAMPLES  a handful of worked compound questions with reasoning.
REACT_SYSTEM_PROMPT        system prompt for the ReAct agent: KU-only scope, one tool
                           per fact, stop when the context answers the question, same
                           accuracy and formatting rules as SYSTEM_PROMPT.
"""

from typing import Dict, List

ROUTER_SYSTEM_PROMPT: str = ""
ROUTER_FEW_SHOT_EXAMPLES: List[Dict[str, str]] = []

DECOMPOSE_COT_PROMPT: str = ""
DECOMPOSE_FEW_SHOT_EXAMPLES: List[Dict[str, str]] = []

REACT_SYSTEM_PROMPT: str = ""
