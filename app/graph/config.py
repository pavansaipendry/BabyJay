"""
Shared configuration for the LangGraph port and its LangSmith evals.

Everything secret comes from the environment; nothing here should ever hold a key.

Environment variables
---------------------
ANTHROPIC_API_KEY      Claude, for the classifier fallback, rewrite steps and answers
OPENAI_API_KEY         embeddings for the ChromaDB collection (same as app/rag)
LANGSMITH_API_KEY      LangSmith; tracing and evals are skipped when it's unset
LANGSMITH_TRACING      "true" to send traces (LangChain / LangGraph read this directly)
LANGSMITH_PROJECT      project the traces go to (default below)
BABYJAY_LIVE_LOOKUP    "0" to disable the live classes.ku.edu tool (default on)
BABYJAY_SELECTOR_MODEL model id for the agentic variant's tool selection (default FAST_MODEL)
BABYJAY_STRUCTURED_DB  path of the structured SQLite database (default data/structured/babyjay.db)
"""

import os
from typing import Literal, Tuple

# Reuse the exact model ids the production chat uses so the port is comparable.
from app.rag.chat import HAIKU_MODEL, SONNET_MODEL

FAST_MODEL: str = HAIKU_MODEL      # classifier fallback, cleaning, follow-up rewrite, greetings
ANSWER_MODEL: str = SONNET_MODEL   # final grounded answer
# Tool selection in the agentic variant. Haiku by default; BABYJAY_SELECTOR_MODEL overrides it.
SELECTOR_MODEL: str = os.getenv("BABYJAY_SELECTOR_MODEL", FAST_MODEL)

# Same limits as app/rag/chat.py so answers match the legacy pipeline.
MAX_CONTEXT_CHARS: int = 4000
MAX_HISTORY_MESSAGES: int = 10
ANSWER_TEMPERATURE: float = 0.7
ANSWER_MAX_TOKENS: int = 1500

# Prompt-engineering variants. Each one is run as its own LangSmith experiment on
# the same dataset so the README can report the difference with real numbers.
#   baseline      production behaviour: regex classifier with its own LLM fallback,
#                 regex-only compound-question splitter
#   few_shot      router LLM fallback replaced by the few-shot classify chain
#   cot           regex splitter, plus the chain-of-thought decompose chain for
#                 compound questions the regexes miss
#   few_shot_cot  both of the above
#   react         no fixed graph: a ReAct tool-calling agent over the same tools
#   agentic       agentic RAG (app/graph/agentic.py): SELECTOR_MODEL picks exact-lookup
#                 tools over the structured SQLite data plus the hybrid retriever,
#                 one or more per question part; ANSWER_MODEL writes the answer
PromptVariant = Literal["baseline", "few_shot", "cot", "few_shot_cot", "react", "agentic"]
PROMPT_VARIANTS: Tuple[str, ...] = ("baseline", "few_shot", "cot", "few_shot_cot", "react", "agentic")
DEFAULT_VARIANT: str = "baseline"

# LangSmith
DEFAULT_LANGSMITH_PROJECT: str = "babyjay-langgraph"
DATASET_NAME: str = "babyjay-rag-46"          # built from app/scripts/eval_rag.py QA_PAIRS
HELDOUT_DATASET_NAME: str = "babyjay-heldout-30"  # app/evals/heldout.py; never tune against it
# Per-PR smoke eval (.github/workflows/eval-smoke.yml): the 10 easy single-hop
# questions of the 46-question set (never the held-out set), no LLM judges.
CI_DATASET_NAME: str = "babyjay-ci-10"
CI_QA_IDS: Tuple[str, ...] = ("E01", "E02", "E03", "E04", "E05", "E06", "E07", "E08", "E09", "E10")
MIN_CI_ENTITY_PRECISION: float = 0.9          # 9 of 10; one miss is allowed for model variance
MIN_ENTITY_PRECISION: float = 0.93            # CI gate; matches the current 43/46 baseline


def langsmith_project() -> str:
    return os.getenv("LANGSMITH_PROJECT", DEFAULT_LANGSMITH_PROJECT)


def langsmith_enabled() -> bool:
    return bool(os.getenv("LANGSMITH_API_KEY"))


def live_lookup_enabled() -> bool:
    return os.getenv("BABYJAY_LIVE_LOOKUP", "1") != "0"
