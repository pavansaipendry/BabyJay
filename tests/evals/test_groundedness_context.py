"""The groundedness judge reads the whole retrieved context, the same way for every target."""

from app.scripts import eval_rag


def test_groundedness_judge_sees_context_past_1500_characters(monkeypatch):
    prompts = []
    monkeypatch.setattr(eval_rag, "_judge", lambda p: prompts.append(p) or {"score": 1.0, "explanation": ""})
    context = "filler " * 600 + "Fengjun Li's email is fli@ku.edu."
    assert len(context) > 3000
    eval_rag.eval_groundedness("What is Fengjun Li's email?", context, "fli@ku.edu")
    assert context in prompts[0]


def test_retrieval_relevance_judge_is_unchanged(monkeypatch):
    """Only groundedness changed; the retrieval-relevance judge still reads 1500 characters."""
    prompts = []
    monkeypatch.setattr(eval_rag, "_judge", lambda p: prompts.append(p) or {"score": 1.0, "explanation": ""})
    context = "a" * 1500 + "TAIL"
    eval_rag.eval_retrieval_relevance("q", context)
    assert "a" * 1500 in prompts[0] and "TAIL" not in prompts[0]
