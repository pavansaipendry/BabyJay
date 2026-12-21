"""
QueryRouter._route_vector_fallback must report the documents its context came from.

When the intent's own smart_search bucket is empty, the router answers from
smart_search's combined context. It used to return results=[] alongside that
context, so retrieval_precision@5 / recall@5 / MRR scored 0 on answers that were
correct. No ChromaDB, network or data/ folder needed: the vector retriever is faked.
"""

from app.evals.langsmith_eval import retrieval_scores
from app.rag.context_builder import ContextBuilder
from app.rag.retriever import smart_search_hits
from app.rag.router import QueryRouter

HOURS = {"content": "Watson Library hours: 8am to midnight", "metadata": {"source": "libraries"}}
FAQ = {"content": "Reserve a study room through the KU Libraries site", "metadata": {"source": "faq"}}


class _FakeVector:
    def __init__(self, buckets):
        self.buckets = buckets

    def smart_search(self, query):
        out = {k: [] for k in ("libraries", "faqs", "faculty", "courses")}
        out.update(self.buckets)
        out["context"] = "\n\n".join(r["content"] for r in smart_search_hits(out))
        return out


def _router(buckets):
    router = QueryRouter.__new__(QueryRouter)
    router._vector_retriever = _FakeVector(buckets)
    router.context_builder = ContextBuilder()
    router._rerank = lambda query, results, top_k=10: results[:top_k]
    return router


def test_general_intent_reports_the_docs_behind_the_context():
    router = _router({"libraries": [HOURS], "faqs": [FAQ]})
    out = router._route_vector_fallback("when does watson close", "general", {"intent": "general"})

    assert "8am to midnight" in out["context"]
    # Same order as smart_search's context: FAQ sections come before LIBRARY.
    assert out["results"] == [FAQ, HOURS]
    assert out["result_count"] == 2
    assert out["prebuilt_context"] is True

    s = retrieval_scores(out["results"], r"midnight")
    assert s == {"precision": 0.5, "recall": 1.0, "mrr": 0.5}


def test_prebuilt_context_is_passed_through_unchanged():
    router = _router({"libraries": [HOURS], "faqs": [FAQ]})
    out = router._route_vector_fallback("when does watson close", "general", {"intent": "general"})
    # chat.py and the graph's merge step both run ContextBuilder over the route
    # result; the answer must still see exactly smart_search's text.
    assert ContextBuilder().build("when does watson close", out) == out["context"]


def test_intent_bucket_hit_keeps_the_old_shape():
    router = _router({"libraries": [HOURS], "faqs": [FAQ]})
    out = router._route_vector_fallback("watson hours", "library_info", {"intent": "library_info"})
    assert out["results"] == [HOURS]
    assert "prebuilt_context" not in out


def test_nothing_found_stays_empty():
    router = _router({})
    out = router._route_vector_fallback("zzz", "general", {"intent": "general"})
    assert out["results"] == [] and out["context"] == ""
    assert "prebuilt_context" not in out
