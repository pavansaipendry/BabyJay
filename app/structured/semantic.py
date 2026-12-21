"""
The semantic half of find_faculty: the existing faculty vector search
(app/rag/faculty_search.FacultySearcher, ChromaDB + OpenAI embeddings).

faculty_hits(query, department) returns people best first, as dicts with name,
email and department, for store.find_faculty to match to rows and fuse with its
keyword search. It never raises: with no OPENAI_API_KEY, with
BABYJAY_FACULTY_SEMANTIC=0, or on any error it returns [], and find_faculty falls
back to keyword search alone.
"""

from __future__ import annotations

import os
import sys
import threading
from typing import Any, Dict, List, Optional

POOL = 50            # people taken from the vector search
DEPARTMENT_POOL = 400  # with a department, the search is filtered afterwards, so cast wider

_LOCK = threading.Lock()
_STATE: Dict[str, Any] = {}


def enabled() -> bool:
    return os.getenv("BABYJAY_FACULTY_SEMANTIC", "1") != "0" and bool(os.getenv("OPENAI_API_KEY"))


def _searcher():
    if "searcher" not in _STATE:
        with _LOCK:
            if "searcher" not in _STATE:
                try:
                    from app.rag.faculty_search import FacultySearcher
                    _STATE["searcher"] = FacultySearcher()
                except Exception as e:
                    print(f"[faculty semantic search unavailable: {type(e).__name__}: {e}]", file=sys.stderr)
                    _STATE["searcher"] = None
    return _STATE["searcher"]


def faculty_hits(query: Optional[str], department: Optional[str] = None) -> List[Dict[str, Any]]:
    if not query or not str(query).strip() or not enabled():
        return []
    searcher = _searcher()
    if searcher is None:
        return []
    try:
        hits = searcher.search(str(query), top_k=DEPARTMENT_POOL if department else POOL)
    except Exception as e:
        print(f"[faculty semantic search failed: {type(e).__name__}: {e}]", file=sys.stderr)
        return []
    return [{"name": h.get("name"), "email": h.get("email"), "department": h.get("department")} for h in hits]
