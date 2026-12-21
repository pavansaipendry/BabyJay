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

Legacy behaviour kept on purpose
--------------------------------
* Same temperatures and token limits as the _call_haiku / _call_sonnet calls.
* Same guards on the rewrite steps: a cleaned query is dropped when it is empty
  or 3x longer than the input, a follow-up rewrite is kept only when it is
  longer than the question, and the follow-up step is skipped without history.
* Same failure fallbacks: greeting / about return their canned text, clean and
  followup return the question unchanged, answer returns the raw context (or
  the "having trouble" line when there is none). They're LCEL .with_fallbacks,
  so a failed call still shows up in the LangSmith trace.

When a model is passed in (tests, or a caller that wants other settings) it is
used as is; the temperature / max_tokens above only apply to the default
ChatAnthropic each builder makes. ChatAnthropic reads ANTHROPIC_API_KEY itself.
"""

from functools import lru_cache
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import (
    Runnable,
    RunnableBranch,
    RunnableLambda,
    RunnablePassthrough,
)

from app.graph.config import (
    ANSWER_MAX_TOKENS,
    ANSWER_MODEL,
    ANSWER_TEMPERATURE,
    FAST_MODEL,
    MAX_CONTEXT_CHARS,
    MAX_HISTORY_MESSAGES,
)
from app.rag.chat import SYSTEM_PROMPT

__all__ = [
    "SYSTEM_PROMPT",
    "GREETING_SYSTEM_PROMPT",
    "ABOUT_SYSTEM_PROMPT",
    "CLEAN_SYSTEM_PROMPT",
    "FOLLOWUP_SYSTEM_PROMPT",
    "GREETING_FALLBACK",
    "ABOUT_FALLBACK",
    "get_chat_model",
    "cap_context",
    "format_user_turn",
    "build_answer_messages",
    "history_to_text",
    "build_answer_chain",
    "build_greeting_chain",
    "build_about_chain",
    "build_clean_chain",
    "build_followup_chain",
]

# ── Prompts (verbatim from app/rag/chat.py) ──────────────────────────────────

GREETING_SYSTEM_PROMPT = """You are BabyJay, KU's friendly campus assistant.

Respond to the user's greeting naturally and uniquely. Be warm, casual, and helpful.

RULES:
- Keep it SHORT (1-2 sentences max)
- If they ask "how are you" - respond naturally
- Don't always introduce yourself
- Vary your opening completely
- Only occasionally add "Rock Chalk!" (maybe 1 in 5 times)
- Ask what they need help with
- Match their energy
- NO emojis
"""

ABOUT_SYSTEM_PROMPT = """You are BabyJay, KU's campus assistant.

Introduce yourself naturally and briefly (3-5 sentences). Mention you can help with:
courses (including LIVE seat availability), professors, campus life, transit, and tuition/aid.

No bullet points. No emojis."""

CLEAN_SYSTEM_PROMPT = (
    "Fix typos, grammar, and text speak. Return ONLY the corrected query, nothing else."
)

FOLLOWUP_SYSTEM_PROMPT = (
    "Rewrite the follow-up question to include full context. Return only the rewritten question."
)

GREETING_FALLBACK = "Hey! What can I help you with today?"
ABOUT_FALLBACK = (
    "I'm BabyJay, KU's campus assistant! I can help you with courses, professors, dining, housing, transit, and more. "
    "I can even check live seat availability and who's teaching a course this semester."
)
ANSWER_FALLBACK_NO_CONTEXT = "Sorry, I'm having trouble right now. Please try again in a moment!"
ANSWER_FALLBACK_PREFIX = "I found some information but had trouble formatting it. Here's what I have:\n\n"

# Per-step model settings, from the matching _call_haiku / _call_sonnet calls.
_GREETING_SETTINGS = {"temperature": 0.9, "max_tokens": 100}
_ABOUT_SETTINGS = {"temperature": 0.8, "max_tokens": 200}
_CLEAN_SETTINGS = {"temperature": 0.0, "max_tokens": 100}
_FOLLOWUP_SETTINGS = {"temperature": 0.0, "max_tokens": 100}

# Characters of each past turn shown to the follow-up rewriter (legacy: [:200]).
_FOLLOWUP_TURN_CHARS = 200


# ── Models ───────────────────────────────────────────────────────────────────

def get_chat_model(kind: Literal["fast", "answer"], **overrides) -> BaseChatModel:
    """ChatAnthropic for FAST_MODEL or ANSWER_MODEL; reads ANTHROPIC_API_KEY from env.

    Defaults match the legacy helpers: fast = _call_haiku (temperature 0.5,
    1500 tokens), answer = _call_sonnet (ANSWER_TEMPERATURE, ANSWER_MAX_TOKENS).
    Building one makes no network call, so it is safe without a key.
    """
    from langchain_anthropic import ChatAnthropic

    if kind == "fast":
        params: Dict[str, Any] = {"model": FAST_MODEL, "temperature": 0.5, "max_tokens": 1500}
    elif kind == "answer":
        params = {
            "model": ANSWER_MODEL,
            "temperature": ANSWER_TEMPERATURE,
            "max_tokens": ANSWER_MAX_TOKENS,
        }
    else:
        raise ValueError(f"unknown model kind {kind!r}; expected 'fast' or 'answer'")
    params.update(overrides)
    return ChatAnthropic(**params)


# ── Helpers shared with the graph ────────────────────────────────────────────

def cap_context(context: str, max_chars: int = MAX_CONTEXT_CHARS) -> str:
    """Same cap as BabyJayChat.ask(): cut at the last newline before the limit."""
    if not context or len(context) <= max_chars:
        return context or ""
    cut = context.rfind("\n", 0, max_chars)
    if cut == -1:
        cut = max_chars
    return context[:cut] + "\n\n[...additional results truncated for brevity]"


def format_user_turn(question: str, context: str) -> str:
    """The final user message, worded exactly like BabyJayChat.ask()."""
    if context:
        return (
            f"[KU database info for this question]\n{context}\n[end of database info]\n\n"
            f"{question}"
        )
    return (
        f"[No KU database results were found for this question. "
        f"Do NOT invent or recall professor names, emails, office locations, "
        f"course codes, phone numbers, or any specific KU details. "
        f"If you cannot answer from the conversation history above, "
        f"tell the student honestly and point them to ku.edu or the relevant KU office.]\n\n"
        f"{question}"
    )


def _chat_turns(history: Optional[Sequence[Mapping[str, Any]]]) -> List[Dict[str, str]]:
    """User / assistant turns only, last MAX_HISTORY_MESSAGES, as plain dicts."""
    turns = [
        {"role": m["role"], "content": str(m.get("content") or "")}
        for m in (history or [])
        if m.get("role") in ("user", "assistant")
    ]
    return turns[-MAX_HISTORY_MESSAGES:] if MAX_HISTORY_MESSAGES else []


def build_answer_messages(
    question: str,
    context: str = "",
    history: Optional[Sequence[Mapping[str, Any]]] = None,
) -> List[BaseMessage]:
    """History + the wrapped user turn, merged the way _call_sonnet merges them.

    Consecutive same-role turns are joined with a blank line and a leading
    assistant turn gets a "Hello" user turn in front, because Anthropic needs
    the conversation to alternate and to start with the user.
    """
    turns = _chat_turns(history)
    turns.append({"role": "user", "content": format_user_turn(question, context)})

    merged: List[Dict[str, str]] = []
    for turn in turns:
        if merged and merged[-1]["role"] == turn["role"]:
            merged[-1]["content"] += "\n\n" + turn["content"]
        else:
            merged.append(dict(turn))
    if merged[0]["role"] != "user":
        merged.insert(0, {"role": "user", "content": "Hello"})

    return [
        HumanMessage(t["content"]) if t["role"] == "user" else AIMessage(t["content"])
        for t in merged
    ]


def history_to_text(history: Optional[Sequence[Mapping[str, Any]]]) -> str:
    """Conversation transcript for the follow-up rewriter (legacy format)."""
    return "\n".join(
        f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content'][:_FOLLOWUP_TURN_CHARS]}"
        for m in _chat_turns(history)
    )


@lru_cache(maxsize=1)
def _rlhf_optimizer():
    from app.rag.rlhf_optimizer import RLHFOptimizer
    return RLHFOptimizer()


def _default_enhance_prompt(base_prompt: str, question: str) -> str:
    """RLHFOptimizer.enhance_prompt, falling back to the base prompt if it fails."""
    try:
        return _rlhf_optimizer().enhance_prompt(base_prompt, question)
    except Exception:
        return base_prompt


def _strip(text: str) -> str:
    return (text or "").strip()


# ── Chains ───────────────────────────────────────────────────────────────────

_SIMPLE_PROMPT = ChatPromptTemplate.from_messages(
    [("system", "{system}"), ("human", "{question}")]
)

_ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [("system", "{system}"), MessagesPlaceholder("messages")]
)

_FOLLOWUP_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "{system}"),
        ("human", "Conversation:\n{conversation}\n\nFollow-up: {question}\n\nRewritten:"),
    ]
)


def _fast(model: Optional[BaseChatModel], settings: Dict[str, Any]) -> BaseChatModel:
    return model if model is not None else get_chat_model("fast", **settings)


def build_answer_chain(
    model: Optional[BaseChatModel] = None,
    enhance_prompt: Optional[Callable[[str, str], str]] = None,
) -> Runnable:
    """{"question", "context", "history"} → grounded answer.

    `enhance_prompt(base_prompt, question)` defaults to the shared
    RLHFOptimizer; tests pass their own so nothing reaches Supabase.
    `context` should already be capped (see cap_context).
    """
    model = model if model is not None else get_chat_model("answer")
    enhance = enhance_prompt or _default_enhance_prompt

    def _prepare(inputs: Dict[str, Any]) -> Dict[str, Any]:
        question = inputs["question"]
        return {
            "system": enhance(SYSTEM_PROMPT, question),
            "messages": build_answer_messages(
                question, inputs.get("context") or "", inputs.get("history")
            ),
        }

    def _fallback(inputs: Dict[str, Any]) -> str:
        context = inputs.get("context") or ""
        if context:
            return ANSWER_FALLBACK_PREFIX + context[:1500]
        return ANSWER_FALLBACK_NO_CONTEXT

    chain = (
        RunnableLambda(_prepare).with_config(run_name="answer_inputs")
        | _ANSWER_PROMPT
        | model
        | StrOutputParser()
    )
    return chain.with_fallbacks([RunnableLambda(_fallback)]).with_config(run_name="answer")


def build_greeting_chain(model: Optional[BaseChatModel] = None) -> Runnable:
    """{"question"} → 1-2 sentence greeting reply."""
    chain = (
        _SIMPLE_PROMPT.partial(system=GREETING_SYSTEM_PROMPT)
        | _fast(model, _GREETING_SETTINGS)
        | StrOutputParser()
    )
    return chain.with_fallbacks([RunnableLambda(lambda _: GREETING_FALLBACK)]).with_config(
        run_name="greeting"
    )


def build_about_chain(model: Optional[BaseChatModel] = None) -> Runnable:
    """{"question"} → short self-introduction."""
    chain = (
        _SIMPLE_PROMPT.partial(system=ABOUT_SYSTEM_PROMPT)
        | _fast(model, _ABOUT_SETTINGS)
        | StrOutputParser()
    )
    return chain.with_fallbacks([RunnableLambda(lambda _: ABOUT_FALLBACK)]).with_config(
        run_name="about"
    )


def build_clean_chain(model: Optional[BaseChatModel] = None) -> Runnable:
    """{"question"} → corrected query, or the question itself if the fix looks wrong.

    Only the LLM step of BabyJayChat._clean_query_hybrid; the graph runs the
    local QueryPreprocessor (and the _needs_cleaning check) before calling it.
    """
    rewrite = (
        _SIMPLE_PROMPT.partial(system=CLEAN_SYSTEM_PROMPT)
        | _fast(model, _CLEAN_SETTINGS)
        | StrOutputParser()
        | _strip
    )

    def _accept(x: Dict[str, Any]) -> str:
        cleaned, question = x["cleaned"], x["question"]
        return cleaned if cleaned and len(cleaned) < len(question) * 3 else question

    chain = RunnablePassthrough.assign(cleaned=rewrite) | RunnableLambda(_accept)
    return chain.with_fallbacks([RunnableLambda(lambda x: x["question"])]).with_config(
        run_name="clean"
    )


def build_followup_chain(model: Optional[BaseChatModel] = None) -> Runnable:
    """{"question", "history"} → standalone question, or the question itself.

    Skips the model call when there is no usable history, or the question is
    under three characters or has no letters or digits, matching
    BabyJayChat._expand_followup_question.
    """
    rewrite = (
        _FOLLOWUP_PROMPT.partial(system=FOLLOWUP_SYSTEM_PROMPT)
        | _fast(model, _FOLLOWUP_SETTINGS)
        | StrOutputParser()
        | _strip
    )

    def _accept(x: Dict[str, Any]) -> str:
        rewritten, question = x["rewritten"], x["question"]
        return rewritten if rewritten and len(rewritten) > len(question) else question

    guarded = (
        RunnablePassthrough.assign(rewritten=rewrite) | RunnableLambda(_accept)
    ).with_fallbacks([RunnableLambda(lambda x: x["question"])])

    def _skip(x: Dict[str, Any]) -> bool:
        question = x["question"] or ""
        return (
            not any(c.isalnum() for c in question)
            or len(question.strip()) < 3
            or len(x["conversation"]) < 10
        )

    chain = RunnablePassthrough.assign(
        conversation=lambda x: history_to_text(x.get("history"))
    ) | RunnableBranch((_skip, lambda x: x["question"]), guarded)
    return chain.with_config(run_name="followup")
