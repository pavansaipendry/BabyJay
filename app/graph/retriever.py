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

The round trip is exact: documents_to_results(results_to_documents(hits)) == hits.
The bookkeeping that makes it exact lives under one reserved metadata key,
BOOKKEEPING_KEY, which documents_to_results() removes again.
"""

from typing import Any, Dict, List, Optional

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

# Reserved Document.metadata key. Holds what documents_to_results() needs to undo
# the flattening: which keys were top-level on the hit, metadata values that a
# top-level key of the same name overwrote, and whether content/metadata existed.
BOOKKEEPING_KEY = "_babyjay_hit"


class BabyJayRetriever(BaseRetriever):
    """Hybrid (ChromaDB vector + BM25) search over one source of the KU knowledge base."""

    source_filter: Optional[str] = None   # "course", "dining", "housing", "transit", "tuition", ... or None for all
    k: int = 5
    min_relevance: float = 0.25           # same default as Retriever.search()

    # Anything with Retriever.search()'s signature. None means the shared router's
    # vector retriever (app.graph.deps.get_router().vector_retriever), which loads
    # ChromaDB on first use. Tests pass a fake.
    backend: Any = None

    def _backend(self) -> Any:
        if self.backend is not None:
            return self.backend
        from app.graph.deps import get_router
        return get_router().vector_retriever

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        hits = self._backend().search(
            query,
            n_results=self.k,
            source_filter=self.source_filter,
            min_relevance=self.min_relevance,
        )
        return results_to_documents(hits or [])


def _hit_to_document(hit: Dict[str, Any]) -> Document:
    inner = hit.get("metadata")
    metadata: Dict[str, Any] = dict(inner) if isinstance(inner, dict) else {}
    extra_keys = [key for key in hit if key not in ("content", "metadata")]

    book: Dict[str, Any] = {"extra_keys": extra_keys}
    shadowed = {key: metadata[key] for key in extra_keys if key in metadata}
    if shadowed:
        book["shadowed"] = shadowed
    if "metadata" not in hit:
        book["no_metadata"] = True
    elif not isinstance(inner, dict):
        book["raw_metadata"] = inner

    content = hit.get("content")
    if "content" not in hit:
        book["no_content"] = True
        page_content = ""
    elif isinstance(content, str):
        page_content = content
    else:
        book["raw_content"] = content
        page_content = "" if content is None else str(content)

    for key in extra_keys:
        metadata[key] = hit[key]
    metadata[BOOKKEEPING_KEY] = book
    return Document(page_content=page_content, metadata=metadata)


def _document_to_hit(doc: Document) -> Dict[str, Any]:
    metadata = dict(doc.metadata)
    book = metadata.pop(BOOKKEEPING_KEY, None)
    if not isinstance(book, dict):
        # A Document that didn't come from results_to_documents(): best effort.
        return {"content": doc.page_content, "metadata": metadata}

    extras = {key: metadata.pop(key) for key in book.get("extra_keys", []) if key in metadata}
    metadata.update(book.get("shadowed", {}))

    hit: Dict[str, Any] = {}
    if not book.get("no_content"):
        hit["content"] = book["raw_content"] if "raw_content" in book else doc.page_content
    if not book.get("no_metadata"):
        hit["metadata"] = book["raw_metadata"] if "raw_metadata" in book else metadata
    hit.update(extras)
    return hit


def results_to_documents(results: List[Dict[str, Any]]) -> List[Document]:
    """Retriever.search() hits → Documents (lossless, see module docstring)."""
    return [_hit_to_document(hit) for hit in results]


def documents_to_results(docs: List[Document]) -> List[Dict[str, Any]]:
    """Inverse of results_to_documents()."""
    return [_document_to_hit(doc) for doc in docs]
