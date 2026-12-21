"""
Chat model wrappers, prompt templates and LCEL chains.              (chains piece)

Every LLM call the graph makes goes through one of these chains, each built as
ChatPromptTemplate | ChatAnthropic | StrOutputParser, so prompts and outputs are
traced in LangSmith. Prompts are copied from app/rag/chat.py (SYSTEM_PROMPT,
the greeting / about prompts, the cleaning and follow-up rewrite prompts) so
answers stay comparable with the legacy pipeline.

Chain contracts (input dict → str)
----------------------------------
answer     {"question", "context", "history"}  final answer. System prompt is
           SYSTEM_PROMPT run through RLHFOptimizer.enhance_prompt(); the user turn
           wraps context exactly like BabyJayChat.ask() (and uses the "no KU
           database results" wording when context is empty). History is the last
           MAX_HISTORY_MESSAGES, with consecutive same-role turns merged because
           Anthropic needs alternating roles. Model: ANSWER_MODEL.
greeting   {"question"}                         short greeting reply. FAST_MODEL.
about      {"question"}                         "who are you" reply. FAST_MODEL.
clean      {"question"}                         typo / text-speak fix, LLM fallback
           after the local QueryPreprocessor. FAST_MODEL, temperature 0.
followup   {"question", "history"}              rewrite a follow-up into a standalone
           question. FAST_MODEL, temperature 0.

The few-shot classify chain and the chain-of-thought decompose chain are prompt
experiments and live in app/graph/reasoning.py with their prompts in prompts.py.

Prompt templates must not parse braces inside SYSTEM_PROMPT or retrieved context:
pass them in as variables, never format them into the template string.
"""

from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

_TODO = "implemented on the chains branch"


def get_chat_model(kind: Literal["fast", "answer"], **overrides) -> BaseChatModel:
    """ChatAnthropic for FAST_MODEL or ANSWER_MODEL; reads ANTHROPIC_API_KEY from env."""
    raise NotImplementedError(_TODO)


def build_answer_chain(model: BaseChatModel | None = None) -> Runnable:
    raise NotImplementedError(_TODO)


def build_greeting_chain(model: BaseChatModel | None = None) -> Runnable:
    raise NotImplementedError(_TODO)


def build_about_chain(model: BaseChatModel | None = None) -> Runnable:
    raise NotImplementedError(_TODO)


def build_clean_chain(model: BaseChatModel | None = None) -> Runnable:
    raise NotImplementedError(_TODO)


def build_followup_chain(model: BaseChatModel | None = None) -> Runnable:
    raise NotImplementedError(_TODO)
