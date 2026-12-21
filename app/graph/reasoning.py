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
"""

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

_TODO = "implemented on the prompts branch"


def build_classify_chain(model: BaseChatModel | None = None) -> Runnable:
    raise NotImplementedError(_TODO)


def build_decompose_chain(model: BaseChatModel | None = None) -> Runnable:
    raise NotImplementedError(_TODO)
