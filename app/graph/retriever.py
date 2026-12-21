"""
LangChain retriever over BabyJay's ChromaDB collection.            (tools piece)

Wraps app.rag.retriever.Retriever.search() (vector + BM25 hybrid with RRF)
as a langchain_core BaseRetriever, so retrieval is a first-class LangChain
component and shows up as a "retriever" run in LangSmith.

Contract
--------
- BabyJayRetriever(source_filter="dining", k=5).invoke("where can I eat")
  returns List[Document], best first.
- Document.page_content = the hit's "content".
- Document.metadata    = the hit's "metadata" plus every other key the hit
  carried (relevance_score, hybrid_score, ...), so documents_to_results()
  can rebuild the original dict exactly. Rerank and ContextBuilder expect that
  dict shape, so tools convert back before calling them.
"""

from typing import Any, Dict, List, Optional

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever


class BabyJayRetriever(BaseRetriever):
    """Hybrid (ChromaDB vector + BM25) search over one source of the KU knowledge base."""

    source_filter: Optional[str] = None   # "course", "dining", "housing", "transit", "tuition", ... or None for all
    k: int = 5
    min_relevance: float = 0.25           # same default as Retriever.search()

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        raise NotImplementedError("BabyJayRetriever is implemented on the tools branch")


def results_to_documents(results: List[Dict[str, Any]]) -> List[Document]:
    """Retriever.search() hits → Documents (lossless, see module docstring)."""
    raise NotImplementedError("implemented on the tools branch")


def documents_to_results(docs: List[Document]) -> List[Dict[str, Any]]:
    """Inverse of results_to_documents()."""
    raise NotImplementedError("implemented on the tools branch")
