"""
The plain Anthropic SDK calls in app/rag must only pass arguments the installed
SDK's messages.create() accepts. anthropic 2.x dropped `temperature`, and passing
it raised a TypeError that BabyJayChat swallowed into a canned fallback answer.
Offline: the client is a fake whose create() binds its kwargs to the real signature.
"""

import inspect
from types import SimpleNamespace

import pytest

anthropic = pytest.importorskip("anthropic")
from anthropic.resources.messages import Messages  # noqa: E402

from app.rag import chat  # noqa: E402

CREATE_SIGNATURE = inspect.signature(Messages.create)


class StrictMessages:
    """Raises TypeError, as the real SDK does, on any argument create() does not take."""

    def __init__(self, text="ok"):
        self.calls = []
        self.text = text

    def create(self, **kwargs):
        CREATE_SIGNATURE.bind(None, **kwargs)
        self.calls.append(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(text=self.text)])


def _client(text="ok"):
    return SimpleNamespace(messages=StrictMessages(text))


def test_strict_fake_rejects_what_the_sdk_rejects():
    """Guards the guard: an argument the SDK does not take must fail here too."""
    with pytest.raises(TypeError):
        StrictMessages().create(model="m", max_tokens=1, messages=[], not_a_param=1)


@pytest.mark.parametrize("helper", [chat._call_haiku, chat._call_sonnet])
def test_chat_helpers_pass_only_supported_arguments(helper):
    client = _client("answer")
    out = helper(client, "system", [{"role": "user", "content": "hi"}], max_tokens=50)
    assert out == "answer"
    assert "temperature" not in client.messages.calls[0]


def test_classifier_llm_call_passes_only_supported_arguments(monkeypatch):
    from app.rag import classifier as classifier_mod

    monkeypatch.setattr(classifier_mod, "anthropic_client", lambda **_: _client(
        '{"intent": "course_info", "entities": {}, "scope": "top_results", "confidence": 0.9}'))
    clf = classifier_mod.QueryClassifier()
    result = clf._classify_with_llm("tell me about EECS 168")
    assert result is not None and result["intent"] == "course_info"
    assert len(clf.client.messages.calls) == 1
