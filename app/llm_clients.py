"""
Anthropic and OpenAI clients wrapped for LangSmith tracing.

Every place that builds a plain SDK client goes through here, so its calls show
up in LangSmith as LLM runs with token counts and cost (a plain client is
invisible to LangSmith, which is why those traces showed 0 tokens and $0).

    anthropic_client(**kwargs)   anthropic.Anthropic(**kwargs), wrapped with wrap_anthropic
    openai_client(**kwargs)      openai.OpenAI(**kwargs), wrapped with wrap_openai

With tracing off nothing is sent anywhere: the wrappers check whether tracing is
enabled on every call (LANGSMITH_TRACING, or a tracing_context) and otherwise
call the SDK method directly. Wrapping always, rather than only when tracing is
on at construction time, matters because some clients are built at import time,
before .env or the eval runner turns tracing on. If langsmith is not installed
(the production requirements.txt doesn't pin it), the plain client is returned.

Not covered: wrap_openai traces chat completions and the Responses API, not
embeddings, so the OpenAI embedding calls (the only OpenAI calls the app makes)
still show no tokens. Code that calls Claude through LangChain's ChatAnthropic
(app/graph) is traced by LangChain already and must not be wrapped again, or
each call would be counted twice.
"""

from __future__ import annotations

from typing import Any


def _wrap(client: Any, kind: str) -> Any:
    try:
        from langsmith import wrappers
    except ImportError:
        return client
    wrap = wrappers.wrap_anthropic if kind == "anthropic" else wrappers.wrap_openai
    return wrap(client)


def anthropic_client(**kwargs: Any) -> Any:
    import anthropic
    return _wrap(anthropic.Anthropic(**kwargs), "anthropic")


def openai_client(**kwargs: Any) -> Any:
    from openai import OpenAI
    return _wrap(OpenAI(**kwargs), "openai")
