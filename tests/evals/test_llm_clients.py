"""
app/llm_clients.py: plain SDK clients wrapped for LangSmith. Offline: the HTTP
transport is mocked and the LangSmith client is a MagicMock.
"""

import importlib
import inspect
import sys
from unittest.mock import MagicMock

import pytest

from app import llm_clients

pytest.importorskip("langsmith")
from langsmith import traceable, tracing_context  # noqa: E402
from langsmith.run_helpers import get_current_run_tree  # noqa: E402


def _http_module(sdk_base_client_module: str):
    """The httpx flavour an SDK imports (anthropic 1.x+ uses httpx2, older ones httpx)."""
    src = inspect.getsource(importlib.import_module(sdk_base_client_module))
    return importlib.import_module("httpx2" if "import httpx2" in src else "httpx")


def _patched(resource) -> bool:
    """wrap_anthropic / wrap_openai set `create` on the resource instance; plain clients only have the method."""
    return "create" in vars(resource)


ANTHROPIC_RESPONSE = {
    "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-4-5-20251001",
    "content": [{"type": "text", "text": "hello"}], "stop_reason": "end_turn", "stop_sequence": None,
    "usage": {"input_tokens": 12, "output_tokens": 3, "cache_read_input_tokens": 0,
              "cache_creation_input_tokens": 0},
}


def _mock_anthropic(calls):
    httpx = _http_module("anthropic._base_client")

    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(200, json=ANTHROPIC_RESPONSE)

    return llm_clients.anthropic_client(api_key="test", max_retries=0,
                                        http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def _ask(client):
    return client.messages.create(model="claude-haiku-4-5-20251001", max_tokens=10,
                                  messages=[{"role": "user", "content": "hi"}])


def _child_runs():
    """Call the client under a traceable parent and return the parent's child runs."""
    seen = {}

    @traceable(name="parent")
    def parent(client):
        out = _ask(client)
        seen["tree"] = get_current_run_tree()
        return out

    return parent, seen


def test_anthropic_client_is_wrapped_and_still_works():
    calls = []
    client = _mock_anthropic(calls)
    assert _patched(client.messages)
    assert _ask(client).content[0].text == "hello"
    assert calls == ["/v1/messages"]


def test_with_tracing_off_nothing_is_traced(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    ls = MagicMock()
    calls = []
    client = _mock_anthropic(calls)
    parent, seen = _child_runs()
    with tracing_context(enabled=False, client=ls):
        assert parent(client).content[0].text == "hello"
    assert seen["tree"] is None          # no run was created at all
    assert ls.method_calls == []         # and nothing was sent to LangSmith
    assert calls == ["/v1/messages"]


def test_with_tracing_on_the_call_is_an_llm_run_with_token_usage():
    ls = MagicMock()
    parent, seen = _child_runs()
    with tracing_context(enabled=True, client=ls):
        parent(_mock_anthropic([]))
    (child,) = seen["tree"].child_runs
    assert child.run_type == "llm"
    usage = child.outputs["usage_metadata"]
    assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (12, 3, 15)
    assert child.extra["metadata"]["ls_provider"] == "anthropic"
    assert child.extra["metadata"]["ls_model_name"] == "claude-haiku-4-5-20251001"


def test_openai_client_is_wrapped():
    httpx = _http_module("openai._base_client")
    client = llm_clients.openai_client(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={}))))
    assert _patched(client.chat.completions)


def test_without_langsmith_the_plain_client_is_returned(monkeypatch):
    monkeypatch.setitem(sys.modules, "langsmith", None)   # import langsmith → ImportError
    client = llm_clients.anthropic_client(api_key="test")
    assert not _patched(client.messages)


def test_every_plain_client_goes_through_the_helper():
    """No module builds an unwrapped Anthropic / OpenAI client any more."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "app"
    pattern = re.compile(r"\b(anthropic\.Anthropic|AsyncAnthropic|OpenAI|AsyncOpenAI)\(")
    offenders = [
        str(p.relative_to(root.parent))
        for p in root.rglob("*.py")
        if p.name not in ("llm_clients.py", "chat_backup.py") and pattern.search(p.read_text(encoding="utf-8"))
    ]
    assert offenders == []
