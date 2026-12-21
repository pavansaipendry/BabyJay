"""app/structured/semantic.py: the vector-search half of find_faculty, offline."""

from app.graph import lookup_tools
from app.structured import semantic


class FakeSearcher:
    def __init__(self, hits=None, error=None):
        self.hits, self.error, self.calls = hits or [], error, []

    def search(self, query, top_k=5, department_filter=None):
        self.calls.append((query, top_k))
        if self.error:
            raise self.error
        return self.hits


def _use(monkeypatch, searcher, key="sk-test"):
    monkeypatch.setenv("OPENAI_API_KEY", key)
    monkeypatch.delenv("BABYJAY_FACULTY_SEMANTIC", raising=False)
    monkeypatch.setattr(semantic, "_STATE", {"searcher": searcher})


def test_hits_keep_rank_order_and_cast_wider_with_a_department(monkeypatch):
    fake = FakeSearcher([{"name": "A", "email": "a@ku.edu", "department": "X", "score": 0.9}])
    _use(monkeypatch, fake)
    assert semantic.faculty_hits("security") == [{"name": "A", "email": "a@ku.edu", "department": "X"}]
    semantic.faculty_hits("security", department="EECS")
    assert fake.calls == [("security", semantic.POOL), ("security", semantic.DEPARTMENT_POOL)]


def test_off_without_key_when_disabled_or_on_error(monkeypatch):
    fake = FakeSearcher([{"name": "A"}])
    _use(monkeypatch, fake, key="")
    assert semantic.faculty_hits("security") == []
    _use(monkeypatch, fake)
    monkeypatch.setenv("BABYJAY_FACULTY_SEMANTIC", "0")
    assert semantic.faculty_hits("security") == []
    assert fake.calls == []
    _use(monkeypatch, FakeSearcher(error=RuntimeError("chroma down")))
    assert semantic.faculty_hits("security") == []
    _use(monkeypatch, None)  # searcher failed to load
    assert semantic.faculty_hits("security") == []


def test_find_faculty_tool_fuses_semantic_hits(db, monkeypatch):
    _use(monkeypatch, FakeSearcher([{"name": "Fengjun Li", "email": "fli@eecs.ku.edu"}]))
    out = lookup_tools.find_faculty.invoke({"research_area": "cybersecurity", "department": "EECS"})
    assert "Alexandru Bardas" in out["context"] and "Fengjun Li" in out["context"]


def test_find_faculty_tool_by_name_skips_the_vector_search(db, monkeypatch):
    fake = FakeSearcher([{"name": "Lisa Example"}])
    _use(monkeypatch, fake)
    lookup_tools.find_faculty.invoke({"name": "Fengjun Li"})
    assert fake.calls == []
