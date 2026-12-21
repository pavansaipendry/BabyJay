"""Tests for app/graph/chains.py. Runs offline: no API key, no network, no Supabase."""

from typing import Any, List, Optional

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from app.graph import chains
from app.graph.config import (
    ANSWER_MAX_TOKENS,
    ANSWER_MODEL,
    ANSWER_TEMPERATURE,
    FAST_MODEL,
    MAX_HISTORY_MESSAGES,
)
from app.graph.deps import Chains
from app.rag.chat import SYSTEM_PROMPT
from tests.graph.fakes import make_fake_chains


class RecordingChatModel(BaseChatModel):
    """Returns canned replies in order and keeps every prompt it was sent."""

    responses: List[str] = Field(default_factory=lambda: ["ok"])
    fail: bool = False
    calls: List[List[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "recording-fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        self.calls.append(list(messages))
        if self.fail:
            raise RuntimeError("simulated API failure")
        text = self.responses[min(len(self.calls), len(self.responses)) - 1]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


def no_enhance(base_prompt: str, question: str) -> str:
    return base_prompt


@pytest.fixture(autouse=True)
def _no_keys(monkeypatch):
    # Nothing here may depend on a real key or reach Supabase.
    for var in ("ANTHROPIC_API_KEY", "SUPABASE_URL", "SUPABASE_KEY", "SUPABASE_SERVICE_KEY"):
        monkeypatch.delenv(var, raising=False)


# ── get_chat_model ───────────────────────────────────────────────────────────

def test_fast_model_matches_legacy_haiku_settings():
    m = chains.get_chat_model("fast")
    assert m.model == FAST_MODEL
    assert m.temperature == 0.5
    assert m.max_tokens == 1500


def test_answer_model_matches_legacy_sonnet_settings():
    m = chains.get_chat_model("answer")
    assert m.model == ANSWER_MODEL
    assert m.temperature == ANSWER_TEMPERATURE
    assert m.max_tokens == ANSWER_MAX_TOKENS


def test_get_chat_model_overrides_and_reads_key_from_env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    m = chains.get_chat_model("fast", temperature=0, max_tokens=100)
    assert (m.temperature, m.max_tokens) == (0, 100)
    assert m.anthropic_api_key.get_secret_value() == "sk-test-not-real"


def test_get_chat_model_rejects_unknown_kind():
    with pytest.raises(ValueError):
        chains.get_chat_model("huge")  # type: ignore[arg-type]


def test_default_builders_construct_without_a_key():
    # default_deps() builds every chain at startup, before any key is needed.
    built = Chains(
        answer=chains.build_answer_chain(),
        greeting=chains.build_greeting_chain(),
        about=chains.build_about_chain(),
        clean=chains.build_clean_chain(),
        followup=chains.build_followup_chain(),
        classify=make_fake_chains().classify,
        decompose=make_fake_chains().decompose,
    )
    assert built.answer is not None


# ── answer ───────────────────────────────────────────────────────────────────

def test_answer_wraps_context_like_babyjaychat():
    model = RecordingChatModel(responses=["Dr. Smith teaches it."])
    chain = chains.build_answer_chain(model, enhance_prompt=no_enhance)
    out = chain.invoke({"question": "who teaches EECS 168?", "context": "[Source: x]\nEECS 168 by Smith", "history": []})

    assert out == "Dr. Smith teaches it."
    system, user = model.calls[0]
    assert isinstance(system, SystemMessage) and system.content == SYSTEM_PROMPT
    assert user.content == (
        "[KU database info for this question]\n[Source: x]\nEECS 168 by Smith\n"
        "[end of database info]\n\nwho teaches EECS 168?"
    )


def test_answer_uses_no_results_wording_when_context_is_empty():
    model = RecordingChatModel()
    chains.build_answer_chain(model, enhance_prompt=no_enhance).invoke({"question": "q?", "context": ""})
    user = model.calls[0][-1].content
    assert user.startswith("[No KU database results were found for this question.")
    assert user.endswith("\n\nq?")


def test_answer_system_prompt_goes_through_the_enhancer():
    seen = []

    def enhance(base, question):
        seen.append((base, question))
        return base + "\nLEARNED FROM USER FEEDBACK:\n- be brief"

    model = RecordingChatModel()
    chains.build_answer_chain(model, enhance_prompt=enhance).invoke({"question": "hi?", "context": "c"})
    assert seen == [(SYSTEM_PROMPT, "hi?")]
    assert model.calls[0][0].content.endswith("- be brief")


def test_answer_falls_back_to_the_base_prompt_when_rlhf_breaks(monkeypatch):
    class Broken:
        def enhance_prompt(self, *_):
            raise ConnectionError("supabase down")

    monkeypatch.setattr(chains, "_rlhf_optimizer", lambda: Broken())
    model = RecordingChatModel()
    chains.build_answer_chain(model).invoke({"question": "q", "context": "c"})
    assert model.calls[0][0].content == SYSTEM_PROMPT


def test_answer_does_not_template_braces_in_context_or_prompt():
    model = RecordingChatModel()
    chain = chains.build_answer_chain(model, enhance_prompt=lambda b, q: b + " {not_a_var}")
    chain.invoke({"question": "what is {x}?", "context": "json: {\"a\": 1}", "history": [
        {"role": "user", "content": "earlier {y}"}, {"role": "assistant", "content": "ok {z}"},
    ]})
    sent = model.calls[0]
    assert sent[0].content.endswith("{not_a_var}")
    assert '{"a": 1}' in sent[-1].content and sent[-1].content.endswith("what is {x}?")


def test_answer_history_is_capped_merged_and_starts_with_user():
    model = RecordingChatModel()
    history = [{"role": "user" if i % 2 else "assistant", "content": f"turn {i}"} for i in range(15)]
    history.append({"role": "user", "content": "dangling user turn"})  # same role as the new turn
    history.insert(3, {"role": "system", "content": "never sent"})
    chains.build_answer_chain(model, enhance_prompt=no_enhance).invoke(
        {"question": "now?", "context": "", "history": history}
    )
    sent = model.calls[0][1:]  # drop the system message

    roles = [type(m) for m in sent]
    assert all(a is not b for a, b in zip(roles, roles[1:])), "roles must alternate"
    assert isinstance(sent[0], HumanMessage)
    assert all("never sent" not in m.content for m in sent)
    # Last MAX_HISTORY_MESSAGES history turns only (turns 6..14 plus the dangling
    # one). Turn 6 is an assistant turn, so a "Hello" user turn goes in front, and
    # the dangling user turn is merged into the new user turn.
    assert MAX_HISTORY_MESSAGES == 10
    kept = [m.content for m in sent]
    assert kept[0] == "Hello"
    assert kept[1:-1] == [f"turn {i}" for i in range(6, 15)]
    assert kept[-1].startswith("dangling user turn\n\n[No KU database results")
    assert kept[-1].endswith("now?")


def test_answer_inserts_hello_when_history_starts_with_assistant():
    msgs = chains.build_answer_messages("q", "c", [{"role": "assistant", "content": "welcome"}])
    assert [type(m) for m in msgs] == [HumanMessage, AIMessage, HumanMessage]
    assert msgs[0].content == "Hello"


@pytest.mark.parametrize("context, expected_start", [
    ("some context", chains.ANSWER_FALLBACK_PREFIX + "some context"),
    ("", chains.ANSWER_FALLBACK_NO_CONTEXT),
])
def test_answer_fallback_matches_legacy(context, expected_start):
    model = RecordingChatModel(fail=True)
    out = chains.build_answer_chain(model, enhance_prompt=no_enhance).invoke({"question": "q", "context": context})
    assert out == expected_start


def test_answer_fallback_shows_at_most_1500_context_chars():
    model = RecordingChatModel(fail=True)
    out = chains.build_answer_chain(model, enhance_prompt=no_enhance).invoke({"question": "q", "context": "x" * 5000})
    assert out == chains.ANSWER_FALLBACK_PREFIX + "x" * 1500


def test_cap_context_cuts_at_a_newline_like_babyjaychat():
    ctx = ("line of text\n" * 400).strip()
    capped = chains.cap_context(ctx, max_chars=100)
    assert capped.endswith("\n\n[...additional results truncated for brevity]")
    assert len(capped.split("\n\n[...")[0]) <= 100
    assert chains.cap_context("short") == "short"
    assert chains.cap_context("") == ""


# ── greeting / about ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("builder, system_prompt, fallback", [
    (chains.build_greeting_chain, chains.GREETING_SYSTEM_PROMPT, chains.GREETING_FALLBACK),
    (chains.build_about_chain, chains.ABOUT_SYSTEM_PROMPT, chains.ABOUT_FALLBACK),
])
def test_canned_reply_chains(builder, system_prompt, fallback):
    model = RecordingChatModel(responses=["Hey there, what's up?"])
    assert builder(model).invoke({"question": "hey"}) == "Hey there, what's up?"
    system, user = model.calls[0]
    assert system.content == system_prompt and user.content == "hey"

    assert builder(RecordingChatModel(fail=True)).invoke({"question": "hey"}) == fallback


def test_greeting_and_about_prompts_are_the_legacy_ones():
    assert "NO emojis" in chains.GREETING_SYSTEM_PROMPT
    assert "LIVE seat availability" in chains.ABOUT_SYSTEM_PROMPT


# ── clean ────────────────────────────────────────────────────────────────────

def test_clean_returns_the_corrected_query():
    model = RecordingChatModel(responses=["  machine learning professors\n"])
    out = chains.build_clean_chain(model).invoke({"question": "machien lerning profesors"})
    assert out == "machine learning professors"
    system, user = model.calls[0]
    assert system.content == chains.CLEAN_SYSTEM_PROMPT and user.content == "machien lerning profesors"


@pytest.mark.parametrize("reply", ["", "   ", "x" * 300])
def test_clean_keeps_the_question_when_the_fix_looks_wrong(reply):
    out = chains.build_clean_chain(RecordingChatModel(responses=[reply])).invoke({"question": "wat r u"})
    assert out == "wat r u"


def test_clean_keeps_the_question_when_the_model_fails():
    assert chains.build_clean_chain(RecordingChatModel(fail=True)).invoke({"question": "abt eecs"}) == "abt eecs"


# ── followup ─────────────────────────────────────────────────────────────────

HISTORY = [
    {"role": "user", "content": "who teaches EECS 168?"},
    {"role": "assistant", "content": "Dr. Smith teaches EECS 168 this fall."},
]


def test_followup_rewrites_with_the_legacy_prompt():
    model = RecordingChatModel(responses=["What is Dr. Smith's email address?"])
    out = chains.build_followup_chain(model).invoke({"question": "his email?", "history": HISTORY})
    assert out == "What is Dr. Smith's email address?"
    system, user = model.calls[0]
    assert system.content == chains.FOLLOWUP_SYSTEM_PROMPT
    assert user.content == (
        "Conversation:\nUser: who teaches EECS 168?\n"
        "Assistant: Dr. Smith teaches EECS 168 this fall.\n\n"
        "Follow-up: his email?\n\nRewritten:"
    )


@pytest.mark.parametrize("question, history", [
    ("his email?", []),
    ("his email?", None),
    ("ok", HISTORY),
    ("???", HISTORY),
])
def test_followup_skips_the_model_when_legacy_would(question, history):
    model = RecordingChatModel()
    assert chains.build_followup_chain(model).invoke({"question": question, "history": history}) == question
    assert model.calls == []


def test_followup_keeps_the_question_when_the_rewrite_is_not_longer():
    model = RecordingChatModel(responses=["email"])
    assert chains.build_followup_chain(model).invoke({"question": "his email?", "history": HISTORY}) == "his email?"


def test_followup_keeps_the_question_when_the_model_fails():
    model = RecordingChatModel(fail=True)
    assert chains.build_followup_chain(model).invoke({"question": "his email?", "history": HISTORY}) == "his email?"


def test_followup_transcript_truncates_turns_and_caps_history():
    long_history = [{"role": "user", "content": "q" * 500}] + [
        {"role": "assistant" if i % 2 else "user", "content": f"t{i}"} for i in range(1, 20)
    ]
    text = chains.history_to_text(long_history)
    assert "q" * 201 not in text
    assert len(text.splitlines()) == MAX_HISTORY_MESSAGES


# ── shared contract with the scaffold fakes ─────────────────────────────────

@pytest.mark.parametrize("name, inputs", [
    ("answer", {"question": "q", "context": "c", "history": HISTORY}),
    ("greeting", {"question": "hey"}),
    ("about", {"question": "who are you"}),
    ("clean", {"question": "wat r u"}),
    ("followup", {"question": "his email?", "history": HISTORY}),
])
def test_real_chains_take_the_same_inputs_as_the_fakes(name, inputs):
    fake = getattr(make_fake_chains(), name)
    builder = getattr(chains, f"build_{name}_chain")
    kwargs = {"enhance_prompt": no_enhance} if name == "answer" else {}
    real = builder(RecordingChatModel(responses=["a longer model reply than the question"]), **kwargs)
    assert isinstance(fake.invoke(inputs), str)
    assert isinstance(real.invoke(inputs), str)
