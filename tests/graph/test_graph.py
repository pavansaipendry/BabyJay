"""Behaviour of the LangGraph StateGraph (app/graph/graph.py). Runs offline on the shared fakes."""

from dataclasses import replace

import pytest
from langchain_core.runnables import RunnableLambda

from app.graph import graph as graph_mod
from app.graph.graph import (
    ABOUT_FALLBACK,
    ANSWER_ERROR_REPLY,
    EMPTY_REPLY,
    INVALID_REPLY,
    OFF_TOPIC_REPLY,
    TRUNCATION_NOTE,
    build_graph,
    cap_context,
    run_turn,
    split_query,
)
from app.graph.state import GraphOutput
from tests.graph.fakes import fake_classify, make_fake_deps


def _boom(*_args, **_kwargs):
    raise RuntimeError("should not be called")


def run(question, history=None, **fake_kwargs):
    deps, calls = make_fake_deps(**fake_kwargs)
    return run_turn(build_graph(deps), question, history), calls


def run_with(deps, question, history=None):
    return run_turn(build_graph(deps), question, history)


# ── routing ──────────────────────────────────────────────────────────────────

def test_single_question_goes_to_the_intents_tool():
    out, calls = run("who is the robotics professor")
    assert calls == [("search_faculty", "who is the robotics professor")]
    assert out["response_kind"] == "rag"
    assert out["sub_queries"] == ["who is the robotics professor"]
    assert out["source"] == "search_faculty"
    assert out["answer"].startswith("ANSWER(who is the robotics professor)")
    assert "search_faculty hit" in out["context"]
    assert len(out["results"]) == 1


@pytest.mark.parametrize("question, tool", [
    ("what course covers data structures", "search_courses"),
    ("where can I eat late at night", "search_campus"),
    ("how much is tuition for grad students", "search_campus"),
    ("when is the spring semester break", "vector_search"),
])
def test_each_intent_maps_to_its_tool(question, tool):
    _, calls = run(question)
    assert calls == [(tool, question)]


def test_graph_output_has_every_key():
    out, _ = run("who is the robotics professor")
    assert set(out) == set(GraphOutput.__annotations__)


# ── guard ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("question, kind, answer", [
    ("hi", "greeting", "Hey! What can I help you with?"),
    ("who are you", "about", "I'm BabyJay, KU's campus assistant."),
    ("tell me a joke", "off_topic", OFF_TOPIC_REPLY),
    ("   ", "invalid", EMPTY_REPLY),
    ("???", "invalid", INVALID_REPLY),
])
def test_guard_short_circuits_without_retrieval(question, kind, answer):
    out, calls = run(question)
    assert calls == []
    assert out["response_kind"] == kind
    assert out["answer"] == answer
    assert out["context"] == "" and out["results"] == [] and out["sub_queries"] == []


def test_about_reply_falls_back_when_the_chain_fails():
    deps, _ = make_fake_deps()
    deps = replace(deps, chains=replace(deps.chains, about=RunnableLambda(_boom)))
    assert run_with(deps, "who made you")["answer"] == ABOUT_FALLBACK


def test_follow_up_skips_the_greeting_check_and_is_rewritten():
    history = [
        {"role": "user", "content": "who is the robotics professor"},
        {"role": "assistant", "content": "Dr. Smith teaches robotics."},
    ]
    seen = {}

    def followup(x):
        seen.update(x)
        return "what is the email of the robotics professor Dr. Smith"

    deps, calls = make_fake_deps()
    deps = replace(deps, chains=replace(deps.chains, followup=RunnableLambda(followup)))
    out = run_with(deps, "his email?", history)  # starts with "hi", must not be a greeting
    assert out["response_kind"] == "rag"
    assert seen == {"question": "his email?", "history": history}
    assert calls == [("search_faculty", "what is the email of the robotics professor Dr. Smith")]
    # The answer chain still gets the user's own words.
    assert out["answer"].startswith("ANSWER(his email?)")


def test_answer_to_the_bots_question_counts_as_a_follow_up():
    history = [
        {"role": "user", "content": "eecs courses"},
        {"role": "assistant", "content": "Undergrad or grad?"},
    ]
    deps, calls = make_fake_deps()
    deps = replace(deps, chains=replace(
        deps.chains, followup=RunnableLambda(lambda x: "graduate eecs course options in AI")))
    run_with(deps, "grad, AI please", history)
    assert calls == [("search_courses", "graduate eecs course options in AI")]


def test_follow_up_rewrite_is_dropped_when_it_is_not_longer():
    history = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "Dining is open."}]
    deps, calls = make_fake_deps()
    deps = replace(deps, chains=replace(deps.chains, followup=RunnableLambda(lambda x: "eat")))
    run_with(deps, "what about that dining hall", history)
    assert calls == [("search_campus", "what about that dining hall")]


def test_no_history_means_no_follow_up_rewrite():
    deps, calls = make_fake_deps()
    deps = replace(deps, chains=replace(deps.chains, followup=RunnableLambda(_boom)))
    run_with(deps, "what about that dining hall")
    assert calls == [("search_campus", "what about that dining hall")]


def test_text_speak_goes_through_the_clean_chain_when_the_local_fixer_finds_nothing():
    deps, calls = make_fake_deps()
    deps = replace(deps, chains=replace(
        deps.chains, clean=RunnableLambda(lambda x: "where can I eat on campus")))
    run_with(deps, "wat r the dining halls")
    assert calls[0][0] == "search_campus"
    # Either the local preprocessor or the clean chain fixed it; the raw text never reaches a tool.
    assert calls[0][1] != "wat r the dining halls"


# ── compound questions ───────────────────────────────────────────────────────

def test_comparison_is_split_per_course_and_merged_in_order():
    out, calls = run("Compare EECS 168 and EECS 268 prerequisites")
    assert out["sub_queries"] == ["EECS 168 prerequisites", "EECS 268 prerequisites"]
    assert sorted(calls) == [
        ("search_courses", "EECS 168 prerequisites"),
        ("search_courses", "EECS 268 prerequisites"),
    ]
    assert [r["content"] for r in out["results"]] == [
        "search_courses hit for EECS 168 prerequisites",
        "search_courses hit for EECS 268 prerequisites",
    ]
    assert out["answer"].startswith("ANSWER(Compare EECS 168 and EECS 268 prerequisites)")


def test_multi_domain_question_is_split_across_tools():
    q = "Where can I eat on campus, and which bus goes downtown?"
    assert split_query(q) == ["Where can I eat on campus", "Which bus goes downtown?"]
    out, calls = run(q)
    assert sorted(calls) == [
        ("search_campus", "Where can I eat on campus"),
        ("search_campus", "Which bus goes downtown?"),
    ]
    assert [r["content"] for r in out["results"]] == [
        "search_campus hit for Where can I eat on campus",
        "search_campus hit for Which bus goes downtown?",
    ]


def test_results_keep_sub_query_order_even_with_many_branches():
    q = "Compare EECS 168, EECS 268, EECS 368 and EECS 448 credits"
    out, _ = run(q)
    codes = [r["content"].split(" hit for ")[1].split()[1] for r in out["results"]]
    assert codes == ["168", "268", "368", "448"]


def test_plain_question_is_not_split():
    assert split_query("who teaches EECS 168") == ["who teaches EECS 168"]


# ── variants ─────────────────────────────────────────────────────────────────

def test_baseline_never_calls_the_prompt_experiment_chains():
    deps, calls = make_fake_deps()
    deps = replace(deps, chains=replace(
        deps.chains, classify=RunnableLambda(_boom), decompose=RunnableLambda(_boom)))
    out = run_with(deps, "what should I know about dining and the bus")
    assert out["response_kind"] == "rag"
    assert len(calls) == 1


def _unsure_regex(query):
    return {**fake_classify(query), "intent": "general", "confidence": 0.4}


def test_few_shot_asks_the_classify_chain_when_the_regex_is_unsure():
    deps, calls = make_fake_deps(variant="few_shot")
    deps = replace(
        deps,
        classify=_boom,  # the few_shot path must not use the classifier's own LLM fallback
        classify_regex=_unsure_regex,
        chains=replace(deps.chains, classify=RunnableLambda(
            lambda x: {"intent": "faculty_search", "entities": {}, "confidence": 0.85,
                       "method": "llm_few_shot", "original_query": x["question"]})),
    )
    run_with(deps, "physics robotics people")
    assert calls == [("search_faculty", "physics robotics people")]


def test_few_shot_keeps_a_confident_regex_result():
    deps, calls = make_fake_deps(variant="few_shot")
    deps = replace(deps, classify=_boom, chains=replace(deps.chains, classify=RunnableLambda(_boom)))
    run_with(deps, "who is the robotics professor")
    assert calls == [("search_faculty", "who is the robotics professor")]


def test_few_shot_ignores_a_weaker_llm_answer():
    deps, calls = make_fake_deps(variant="few_shot")
    deps = replace(
        deps,
        classify_regex=_unsure_regex,
        chains=replace(deps.chains, classify=RunnableLambda(
            lambda x: {"intent": "faculty_search", "confidence": 0.3})),
    )
    run_with(deps, "physics robotics people")
    assert calls == [("vector_search", "physics robotics people")]


def test_cot_decomposes_what_the_regexes_miss():
    q = "what should I know about dining and the bus"
    deps, calls = make_fake_deps(variant="cot")
    deps = replace(deps, chains=replace(deps.chains, decompose=RunnableLambda(
        lambda x: ["Where can I eat on campus?", "Which bus routes serve campus?"])))
    out = run_with(deps, q)
    assert out["sub_queries"] == ["Where can I eat on campus?", "Which bus routes serve campus?"]
    assert sorted(calls) == [
        ("search_campus", "Where can I eat on campus?"),
        ("search_campus", "Which bus routes serve campus?"),
    ]


def test_cot_does_not_call_the_chain_when_the_regexes_already_split():
    deps, calls = make_fake_deps(variant="cot")
    deps = replace(deps, chains=replace(deps.chains, decompose=RunnableLambda(_boom)))
    out = run_with(deps, "Compare EECS 168 and EECS 268 prerequisites")
    assert len(out["sub_queries"]) == 2


def test_cot_survives_a_failing_decompose_chain():
    deps, calls = make_fake_deps(variant="cot")
    deps = replace(deps, chains=replace(deps.chains, decompose=RunnableLambda(_boom)))
    out = run_with(deps, "what should I know about dining and the bus")
    assert out["sub_queries"] == ["what should I know about dining and the bus"]
    assert len(calls) == 1


def test_react_is_not_a_graph_variant():
    deps, _ = make_fake_deps(variant="react")
    with pytest.raises(ValueError):
        build_graph(deps)


# ── live lookup ──────────────────────────────────────────────────────────────

def test_live_lookup_runs_beside_the_intents_tool_and_comes_second():
    q = "how many seats are left in EECS 168 course"
    out, calls = run(q, live_for=lambda query: "seats" in query)
    assert sorted(calls) == [("live_course_lookup", q), ("search_courses", q)]
    assert [r["metadata"]["source"] for r in out["results"]] == ["search_courses", "live_course_lookup"]


def test_live_detector_failure_is_not_fatal():
    deps, calls = make_fake_deps()
    deps = replace(deps, detect_live_intent=_boom)
    run_with(deps, "EECS 168 course seats")
    assert calls == [("search_courses", "EECS 168 course seats")]


# ── retry, context and failures ──────────────────────────────────────────────

def test_empty_results_retry_once_with_a_ku_prefix():
    out, calls = run("dining hours on sunday", empty_for=lambda name, q: not q.startswith("KU "))
    assert calls == [
        ("search_campus", "dining hours on sunday"),
        ("search_campus", "KU dining hours on sunday"),
    ]
    assert out["sub_queries"] == ["KU dining hours on sunday"]
    assert out["context"] == "[Source: search_campus]\nsearch_campus hit for KU dining hours on sunday"
    # Only the retry's results are reported, not the empty first round.
    assert [r["content"] for r in out["results"]] == ["search_campus hit for KU dining hours on sunday"]


def test_retry_happens_at_most_once():
    out, calls = run("dining hours on sunday", empty_for=lambda name, q: True)
    assert len(calls) == 2
    assert out["context"] == "" and out["results"] == []
    assert out["answer"].startswith("ANSWER(dining hours on sunday) using 0 chars")


def test_no_retry_when_the_query_already_names_ku():
    _, calls = run("KU dining hours", empty_for=lambda name, q: True)
    assert calls == [("search_campus", "KU dining hours")]


def test_a_crashing_tool_returns_an_empty_result_instead_of_failing():
    deps, calls = make_fake_deps()
    tools = dict(deps.tools)
    from langchain_core.tools import tool

    @tool("search_faculty")
    def broken(query: str, classification: dict | None = None) -> dict:
        """always fails"""
        raise ConnectionError("chroma is down")

    tools["search_faculty"] = broken
    deps = replace(deps, tools=tools)
    out = run_with(deps, "KU robotics professor")
    assert out["context"] == "" and out["results"] == []
    assert out["response_kind"] == "rag"


def test_context_is_capped_like_the_legacy_chat():
    long_ctx = "\n".join(f"line {i} " + "x" * 80 for i in range(200))
    assert len(cap_context(long_ctx)) <= 4000 + len(TRUNCATION_NOTE)
    assert cap_context(long_ctx).endswith(TRUNCATION_NOTE)
    assert cap_context("short") == "short"

    deps, _ = make_fake_deps()
    tools = dict(deps.tools)
    from langchain_core.tools import tool

    @tool("vector_search")
    def big(query: str, classification: dict | None = None) -> dict:
        """returns a huge context"""
        return {"results": [], "context": long_ctx, "source": "vector_search",
                "query_info": classification or {}, "result_count": 0}

    tools["vector_search"] = big
    out = run_with(replace(deps, tools=tools), "when is the spring semester break")
    assert out["context"].endswith(TRUNCATION_NOTE)
    assert len(out["context"]) <= 4000 + len(TRUNCATION_NOTE)


def test_answer_chain_failure_falls_back_to_the_context_or_an_apology():
    deps, _ = make_fake_deps()
    deps = replace(deps, chains=replace(deps.chains, answer=RunnableLambda(_boom)))
    out = run_with(deps, "who is the robotics professor")
    assert out["answer"].startswith("I found some information")
    assert "search_faculty hit" in out["answer"]

    deps, _ = make_fake_deps(empty_for=lambda name, q: True)
    deps = replace(deps, chains=replace(deps.chains, answer=RunnableLambda(_boom)))
    assert run_with(deps, "KU dining hours")["answer"] == ANSWER_ERROR_REPLY


def test_answer_chain_gets_question_context_and_history():
    seen = {}
    deps, _ = make_fake_deps()
    deps = replace(deps, chains=replace(deps.chains, answer=RunnableLambda(lambda x: seen.update(x) or "ok")))
    history = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "Hi there."}]
    out = run_with(deps, "  where can I eat on campus  ", history)
    assert out["answer"] == "ok"
    assert seen["question"] == "where can I eat on campus"
    assert seen["history"] == history
    assert seen["context"] == out["context"] != ""


# ── public API ───────────────────────────────────────────────────────────────

def test_ask_rejects_unknown_variants():
    with pytest.raises(ValueError):
        graph_mod.ask("hi", variant="nope")


def test_ask_react_delegates_to_the_agent(monkeypatch):
    import app.graph.agent as agent
    sentinel = {"answer": "from react"}
    monkeypatch.setattr(agent, "ask_react", lambda q, h=None: sentinel)
    assert graph_mod.ask("who teaches EECS 168", variant="react") is sentinel


def test_ask_builds_each_variant_once_and_traces_it(monkeypatch):
    built, seen_configs = [], []
    deps, _ = make_fake_deps()

    def fake_default_deps(variant):
        built.append(variant)
        return replace(deps, variant=variant)

    monkeypatch.setattr("app.graph.deps.default_deps", fake_default_deps)
    graph_mod._graph_for.cache_clear()
    real_run_turn = graph_mod.run_turn
    monkeypatch.setattr(graph_mod, "run_turn",
                        lambda g, q, h, c: seen_configs.append(c) or real_run_turn(g, q, h, c))
    try:
        graph_mod.ask("who is the robotics professor", variant="cot")
        graph_mod.ask("where can I eat", variant="cot")
    finally:
        graph_mod._graph_for.cache_clear()
    assert built == ["cot"]
    assert seen_configs[0]["metadata"] == {"variant": "cot"}
    assert "cot" in seen_configs[0]["tags"]


def test_graph_renders_as_mermaid():
    from app.graph.__main__ import mermaid
    text = mermaid()
    for node in ["guard", "canned_reply", "rewrite", "split", "retrieve", "merge", "ku_retry", "answer",
                 "classify", "search_faculty", "live_course_lookup"]:
        assert node in text
