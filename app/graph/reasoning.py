"""
Few-shot routing and chain-of-thought decomposition chains.     (prompts piece)

classify chain   {"question"} → Classification
                 FewShotChatMessagePromptTemplate over ROUTER_FEW_SHOT_EXAMPLES |
                 FAST_MODEL | JSON parser. Used only where the regex classifier is
                 unsure (confidence < 0.7), in the few_shot variants. Applies the
                 same faculty-cue guard as QueryClassifier.classify(), and returns
                 method="llm_few_shot".
decompose chain  {"question"} → List[str]
                 DECOMPOSE_COT_PROMPT (+ few-shot worked examples) | FAST_MODEL |
                 parser that keeps only the final JSON list. Returns [question]
                 when the question isn't compound or the output doesn't parse.
                 Used in the cot variants after the regex splitter declines.

Both chains never raise on bad model output: a classification that can't be
parsed comes back as intent "general" with confidence 0.0, so the graph keeps
the regex result; a split that can't be parsed comes back as [question].
"""

import json
import re
from typing import Any, Dict, List, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough

from app.graph.prompts import (
    DECOMPOSE_COT_PROMPT,
    DECOMPOSE_FEW_SHOT_EXAMPLES,
    DECOMPOSE_MAX_SUB_QUESTIONS,
    ROUTER_FEW_SHOT_EXAMPLES,
    ROUTER_INTENTS,
    ROUTER_SYSTEM_PROMPT,
)
from app.graph.state import Classification
from app.rag.classifier import QueryClassifier

CLASSIFY_METHOD = "llm_few_shot"
_SCOPES = ("top_results", "complete_list")
# Same regex QueryClassifier.classify() uses for its guard, so both fallbacks agree.
_FACULTY_CUE_RE = QueryClassifier._FACULTY_CUE_RE


def _default_fast_model(max_tokens: int) -> BaseChatModel:
    from app.graph.chains import get_chat_model  # chains piece; imported lazily
    return get_chat_model("fast", temperature=0, max_tokens=max_tokens)


# ─────────────────────────────────────────────────────────────────────────────
# Prompts (system prompts go in as message objects, so their braces are never
# parsed as template variables)
# ─────────────────────────────────────────────────────────────────────────────

def build_classify_prompt() -> ChatPromptTemplate:
    few_shot = FewShotChatMessagePromptTemplate(
        examples=ROUTER_FEW_SHOT_EXAMPLES,
        example_prompt=ChatPromptTemplate.from_messages([("human", "{question}"), ("ai", "{label}")]),
    )
    return ChatPromptTemplate.from_messages(
        [SystemMessage(content=ROUTER_SYSTEM_PROMPT), few_shot, ("human", "{question}")]
    )


def build_decompose_prompt() -> ChatPromptTemplate:
    few_shot = FewShotChatMessagePromptTemplate(
        examples=DECOMPOSE_FEW_SHOT_EXAMPLES,
        example_prompt=ChatPromptTemplate.from_messages([("human", "{question}"), ("ai", "{answer}")]),
    )
    return ChatPromptTemplate.from_messages(
        [SystemMessage(content=DECOMPOSE_COT_PROMPT), few_shot, ("human", "{question}")]
    )


# ─────────────────────────────────────────────────────────────────────────────
# Parsers
# ─────────────────────────────────────────────────────────────────────────────

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _first_json_object(text: str) -> Optional[Dict[str, Any]]:
    """The first {...} in text that parses as a JSON object."""
    text = _FENCE_RE.sub("", text.strip())
    decoder = json.JSONDecoder()
    for start in (m.start() for m in re.finditer(r"\{", text)):
        try:
            obj, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def parse_classification(question: str, raw: str) -> Classification:
    """Model output → Classification, normalised and guarded like QueryClassifier."""
    obj = _first_json_object(raw or "")
    if obj is None:
        return {
            "intent": "general",
            "entities": {},
            "scope": "top_results",
            "confidence": 0.0,
            "method": CLASSIFY_METHOD,
            "original_query": question,
        }

    intent = obj.get("intent")
    if intent not in ROUTER_INTENTS:
        intent = "general"
    entities = obj.get("entities") if isinstance(obj.get("entities"), dict) else {}
    scope = obj.get("scope") if obj.get("scope") in _SCOPES else "top_results"
    try:
        confidence = min(max(float(obj.get("confidence", 0.5)), 0.0), 1.0)
    except (TypeError, ValueError):
        confidence = 0.5

    # Same guard as QueryClassifier.classify(): no faculty roster dump unless the
    # question itself has a faculty cue ("physics", "history of KU", ...).
    if intent == "faculty_search" and not _FACULTY_CUE_RE.search(question.lower()):
        intent, entities = "general", {}

    return {
        "intent": intent,
        "entities": entities if intent in ("faculty_search", "course_info") else {},
        "scope": scope,
        "confidence": confidence,
        "method": CLASSIFY_METHOD,
        "original_query": question,
    }


_SUBS_TAG_RE = re.compile(r"<sub_questions>(.*?)</sub_questions>", re.DOTALL | re.IGNORECASE)
_JSON_LIST_RE = re.compile(r"\[[^\[\]]*\]", re.DOTALL)


def parse_sub_questions(question: str, raw: str) -> List[str]:
    """Keep only the final list of the chain-of-thought output.

    Takes the last <sub_questions> block (or, if the model dropped the tags, the
    last JSON list after the reasoning). Anything that isn't a list of two or
    more distinct non-empty strings means "don't split": returns [question].
    """
    raw = raw or ""
    blocks = _SUBS_TAG_RE.findall(raw)
    if blocks:
        candidate = blocks[-1]
    else:
        tail = raw.rsplit("</reasoning>", 1)[-1]
        lists = _JSON_LIST_RE.findall(tail)
        if not lists:
            return [question]
        candidate = lists[-1]

    try:
        subs = json.loads(candidate.strip())
    except json.JSONDecodeError:
        return [question]
    if not isinstance(subs, list):
        return [question]

    cleaned: List[str] = []
    seen = set()
    for s in subs:
        if not isinstance(s, str):
            continue
        s = " ".join(s.split())
        if s and s.lower() not in seen:
            seen.add(s.lower())
            cleaned.append(s)

    if len(cleaned) < 2:
        return [question]
    return cleaned[:DECOMPOSE_MAX_SUB_QUESTIONS]


# ─────────────────────────────────────────────────────────────────────────────
# Chains
# ─────────────────────────────────────────────────────────────────────────────

def build_classify_chain(model: BaseChatModel | None = None) -> Runnable:
    """{"question"} → Classification (few-shot router fallback)."""
    model = model or _default_fast_model(max_tokens=200)
    raw = build_classify_prompt() | model | StrOutputParser()
    chain = RunnablePassthrough.assign(raw=raw) | RunnableLambda(
        lambda x: parse_classification(x["question"], x["raw"]), name="parse_classification"
    )
    return chain.with_config(run_name="few_shot_classify", tags=["prompt:few_shot"])


def build_decompose_chain(model: BaseChatModel | None = None) -> Runnable:
    """{"question"} → List[str] (chain-of-thought compound-question splitter)."""
    model = model or _default_fast_model(max_tokens=600)
    raw = build_decompose_prompt() | model | StrOutputParser()
    chain = RunnablePassthrough.assign(raw=raw) | RunnableLambda(
        lambda x: parse_sub_questions(x["question"], x["raw"]), name="parse_sub_questions"
    )
    return chain.with_config(run_name="cot_decompose", tags=["prompt:cot"])
