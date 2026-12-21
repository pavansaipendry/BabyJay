"""
Prompt-engineering piece: few-shot router, chain-of-thought splitter, ReAct agent.

Runs offline: chat models are scripted fakes, tools are tests/graph/fakes.py.
"""

import ast
import json
from pathlib import Path
from typing import Any, List, Optional

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

from app.graph import agent as agent_mod
from app.graph import prompts, reasoning
from app.graph.config import PROMPT_VARIANTS
from app.graph.state import GraphOutput
from app.graph.tools import ALL_TOOLS, INTENT_TO_TOOL
from tests.graph.fakes import make_fake_tools

REPO = Path(__file__).resolve().parents[2]


# ─────────────────────────────────────────────────────────────────────────────
# A scripted chat model: returns its responses in order (the last one repeats),
# records every prompt it was sent, and accepts bind_tools like ChatAnthropic.
# ─────────────────────────────────────────────────────────────────────────────

class ScriptedChatModel(BaseChatModel):
    responses: List[BaseMessage]
    seen: List[List[BaseMessage]] = Field(default_factory=list)
    bound_tools: List[dict] = Field(default_factory=list)
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.seen.append(list(messages))
        template = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        update: dict = {"id": f"scripted-{self.calls}"}
        if isinstance(template, AIMessage) and template.tool_calls:
            update["tool_calls"] = [
                {**tc, "id": f"{tc['id']}-{self.calls}"} for tc in template.tool_calls
            ]
        return ChatResult(generations=[ChatGeneration(message=template.model_copy(update=update))])

    def bind_tools(self, tools, **kwargs):
        self.bound_tools = [convert_to_openai_tool(t) for t in tools]
        return self


def scripted(*texts_or_messages: Any) -> ScriptedChatModel:
    msgs = [m if isinstance(m, BaseMessage) else AIMessage(m) for m in texts_or_messages]
    return ScriptedChatModel(responses=msgs)


def tool_call(name: str, query: str, call_id: str) -> dict:
    return {"name": name, "args": {"query": query}, "id": call_id, "type": "tool_call"}


# ─────────────────────────────────────────────────────────────────────────────
# Few-shot examples: coverage, real queries, no eval contamination
# ─────────────────────────────────────────────────────────────────────────────

def _eval_questions() -> List[str]:
    """Questions of the 46-case eval set, read from eval_rag.py without importing it."""
    tree = ast.parse((REPO / "app/scripts/eval_rag.py").read_text())
    for node in tree.body:
        target = getattr(node, "target", None) or (node.targets[0] if isinstance(node, ast.Assign) else None)
        if getattr(target, "id", None) == "QA_PAIRS":
            return [qa["question"] for qa in ast.literal_eval(node.value)]
    raise AssertionError("QA_PAIRS not found in app/scripts/eval_rag.py")


def _norm(s: str) -> str:
    return " ".join(s.lower().replace("?", "").replace(".", "").split())


def _all_example_strings() -> List[str]:
    strings = [e["question"] for e in prompts.ROUTER_FEW_SHOT_EXAMPLES]
    for e in prompts.DECOMPOSE_FEW_SHOT_EXAMPLES:
        strings.append(e["question"])
        strings.extend(reasoning.parse_sub_questions(e["question"], e["answer"]))
    return strings


def test_eval_set_is_the_46_case_one():
    assert len(_eval_questions()) == 46


def test_no_few_shot_string_comes_from_the_eval_set():
    eval_qs = {_norm(q) for q in _eval_questions()}
    leaked = [s for s in _all_example_strings() if _norm(s) in eval_qs]
    assert leaked == []


def test_router_examples_are_real_babyjay_queries():
    corpus = "\n".join(
        (REPO / p).read_text()
        for p in ["eval_prompts.py", "tests/test_retrieval_quality.py", "evaluate_babyjay.py",
                  "MISTAKES_AND_FIXES.md", "QUERY_LIFECYCLE.md"]
    )
    missing = [e["question"] for e in prompts.ROUTER_FEW_SHOT_EXAMPLES if e["question"] not in corpus]
    assert missing == []


def test_router_examples_cover_every_routable_intent():
    labels = [json.loads(e["label"]) for e in prompts.ROUTER_FEW_SHOT_EXAMPLES]
    covered = {lab["intent"] for lab in labels}
    assert set(INTENT_TO_TOOL) <= covered
    assert set(INTENT_TO_TOOL) <= set(prompts.ROUTER_INTENTS)
    assert covered <= set(prompts.ROUTER_INTENTS)
    assert "general" in covered
    for intent in prompts.ROUTER_INTENTS:
        assert intent in prompts.ROUTER_SYSTEM_PROMPT, intent


def test_router_labels_survive_their_own_parser():
    # Each label must come back unchanged through the guard, or the examples
    # would teach the model something the chain then overrides.
    for e in prompts.ROUTER_FEW_SHOT_EXAMPLES:
        label = json.loads(e["label"])
        parsed = reasoning.parse_classification(e["question"], e["label"])
        assert parsed["intent"] == label["intent"], e["question"]
        assert parsed["entities"] == label["entities"], e["question"]
        assert parsed["scope"] == label["scope"] in ("top_results", "complete_list")


def test_decompose_examples_include_split_and_no_split_cases():
    sizes = [len(reasoning.parse_sub_questions(e["question"], e["answer"]))
             for e in prompts.DECOMPOSE_FEW_SHOT_EXAMPLES]
    assert any(n == 1 for n in sizes) and any(n >= 2 for n in sizes)
    for e in prompts.DECOMPOSE_FEW_SHOT_EXAMPLES:
        assert "<reasoning>" in e["answer"] and "<sub_questions>" in e["answer"]


# ─────────────────────────────────────────────────────────────────────────────
# Few-shot classify chain
# ─────────────────────────────────────────────────────────────────────────────

def test_classify_prompt_sends_system_then_every_example_then_the_question():
    model = scripted('{"intent": "course_info", "entities": {}, "scope": "top_results", "confidence": 0.9}')
    reasoning.build_classify_chain(model).invoke({"question": "What does EECS 140 cover?"})
    sent = model.seen[0]
    n = len(prompts.ROUTER_FEW_SHOT_EXAMPLES)
    assert len(sent) == 1 + 2 * n + 1
    assert isinstance(sent[0], SystemMessage) and sent[0].content == prompts.ROUTER_SYSTEM_PROMPT
    assert sent[1].content == prompts.ROUTER_FEW_SHOT_EXAMPLES[0]["question"]
    assert sent[2].content == prompts.ROUTER_FEW_SHOT_EXAMPLES[0]["label"]
    assert isinstance(sent[-1], HumanMessage) and sent[-1].content == "What does EECS 140 cover?"


def test_classify_handles_braces_in_the_question():
    model = scripted('{"intent": "general", "entities": {}, "scope": "top_results", "confidence": 0.5}')
    out = reasoning.build_classify_chain(model).invoke({"question": "what is {this} {{x}}"})
    assert model.seen[0][-1].content == "what is {this} {{x}}"
    assert out["original_query"] == "what is {this} {{x}}"


def test_classify_parses_fenced_json_and_marks_the_method():
    model = scripted(
        '```json\n{"intent": "faculty_search", "entities": {"department": "eecs", '
        '"research_area": "robotics"}, "scope": "complete_list", "confidence": 0.82}\n```'
    )
    out = reasoning.build_classify_chain(model).invoke({"question": "all EECS professors in robotics"})
    assert out == {
        "intent": "faculty_search",
        "entities": {"department": "eecs", "research_area": "robotics"},
        "scope": "complete_list",
        "confidence": 0.82,
        "method": "llm_few_shot",
        "original_query": "all EECS professors in robotics",
    }


@pytest.mark.parametrize("question", ["physics", "history of KU", "Business school machine learning"])
def test_faculty_guard_blocks_roster_dumps_without_a_faculty_cue(question):
    raw = '{"intent": "faculty_search", "entities": {"department": "physics"}, "confidence": 0.9}'
    out = reasoning.parse_classification(question, raw)
    assert out["intent"] == "general" and out["entities"] == {}


def test_faculty_guard_keeps_named_person_contact_questions():
    raw = '{"intent": "faculty_search", "entities": {"name": "Bo Luo"}, "confidence": 0.8}'
    out = reasoning.parse_classification("Email for Bo Luo", raw)
    assert out["intent"] == "faculty_search" and out["entities"] == {"name": "Bo Luo"}


@pytest.mark.parametrize("raw", ["", "I think it's about dining.", "{not json", "[1, 2]"])
def test_unparseable_classification_is_general_with_zero_confidence(raw):
    out = reasoning.parse_classification("q", raw)
    assert out["intent"] == "general" and out["confidence"] == 0.0 and out["method"] == "llm_few_shot"


def test_classification_is_normalised():
    raw = '{"intent": "weather_info", "entities": "eecs", "scope": "everything", "confidence": 7}'
    out = reasoning.parse_classification("q", raw)
    assert out["intent"] == "general"
    assert out["entities"] == {}
    assert out["scope"] == "top_results"
    assert out["confidence"] == 1.0


def test_classification_drops_entities_for_intents_that_take_none():
    raw = '{"intent": "dining_info", "entities": {"name": "Mrs E"}, "confidence": 0.9}'
    assert reasoning.parse_classification("late night food", raw)["entities"] == {}


# ─────────────────────────────────────────────────────────────────────────────
# Chain-of-thought decompose chain
# ─────────────────────────────────────────────────────────────────────────────

def test_decompose_prompt_has_the_worked_examples():
    model = scripted('<reasoning>one fact</reasoning><sub_questions>["x"]</sub_questions>')
    reasoning.build_decompose_chain(model).invoke({"question": "What is EECS 140?"})
    sent = model.seen[0]
    assert sent[0].content == prompts.DECOMPOSE_COT_PROMPT
    assert len(sent) == 1 + 2 * len(prompts.DECOMPOSE_FEW_SHOT_EXAMPLES) + 1
    assert "<reasoning>" in sent[2].content


def test_decompose_keeps_only_the_final_list():
    raw = (
        "<reasoning>\nAt first I considered [\"wrong one\", \"wrong two\"] but no.\n"
        "1. a course fact\n2. a faculty fact\n</reasoning>\n"
        '<sub_questions>["What does EECS 140 cover?", "Who teaches compilers at KU?"]</sub_questions>'
    )
    out = reasoning.build_decompose_chain(scripted(raw)).invoke(
        {"question": "What does EECS 140 cover and who teaches compilers?"}
    )
    assert out == ["What does EECS 140 cover?", "Who teaches compilers at KU?"]


def test_decompose_without_tags_uses_the_last_list_after_the_reasoning():
    raw = '<reasoning>maybe ["a", "b"]</reasoning>\nFinal: ["c one", "d two"]'
    assert reasoning.parse_sub_questions("q", raw) == ["c one", "d two"]


@pytest.mark.parametrize("raw", [
    '<sub_questions>["just one"]</sub_questions>',
    "<sub_questions>not json</sub_questions>",
    "no list at all",
    "",
    '<sub_questions>{"a": 1}</sub_questions>',
    '<sub_questions>["same", "Same "]</sub_questions>',
])
def test_decompose_returns_the_question_when_it_should_not_split(raw):
    assert reasoning.parse_sub_questions("original question", raw) == ["original question"]


def test_decompose_caps_and_cleans_sub_questions():
    subs = ["  one  ", "", 3, "two", "three", "four", "five"]
    raw = f"<sub_questions>{json.dumps(subs)}</sub_questions>"
    out = reasoning.parse_sub_questions("q", raw)
    assert out == ["one", "two", "three", "four"]
    assert len(out) == prompts.DECOMPOSE_MAX_SUB_QUESTIONS


# ─────────────────────────────────────────────────────────────────────────────
# ReAct agent
# ─────────────────────────────────────────────────────────────────────────────

def _fake_tools(calls, empty_for=None):
    fakes = make_fake_tools(calls, empty_for)
    return [fakes[t.name] for t in ALL_TOOLS]


def test_agent_tools_expose_only_a_query_argument():
    model = scripted("hi")
    agent = agent_mod.build_react_agent(tools=_fake_tools([]), model=model)
    agent_mod.ask_react("hello", agent=agent)  # create_agent binds tools at the first model call
    names = [t["function"]["name"] for t in model.bound_tools]
    assert names == [t.name for t in ALL_TOOLS]
    for t in model.bound_tools:
        assert set(t["function"]["parameters"]["properties"]) == {"query"}
        assert t["function"]["description"]


def test_react_loop_calls_tools_then_answers_from_their_results():
    calls = []
    model = scripted(
        AIMessage(
            "Thought: I need the robotics faculty and the EECS 140 course.",
            tool_calls=[
                tool_call("search_faculty", "EECS professors robotics", "a"),
                tool_call("search_courses", "EECS 140", "b"),
            ],
        ),
        "Thought: that covers both.\n**Dr. Example** works on robotics, and EECS 140 is a course.",
    )
    agent = agent_mod.build_react_agent(tools=_fake_tools(calls), model=model)
    history = [{"role": "user", "content": "I'm a CS major"}, {"role": "assistant", "content": "Nice!"}]
    out: GraphOutput = agent_mod.ask_react("robotics profs and EECS 140?", history, agent=agent)

    # The two tool calls run in parallel, so they may execute in either order;
    # what the agent returns below is still in tool-call order.
    assert sorted(calls) == sorted([("search_faculty", "EECS professors robotics"), ("search_courses", "EECS 140")])
    assert out["answer"] == "**Dr. Example** works on robotics, and EECS 140 is a course."
    assert out["sub_queries"] == ["EECS professors robotics", "EECS 140"]
    assert [r["metadata"]["source"] for r in out["results"]] == ["search_faculty", "search_courses"]
    assert out["context"] == (
        "[Source: search_faculty]\nsearch_faculty hit for EECS professors robotics"
        "\n\n---\n\n[Source: search_courses]\nsearch_courses hit for EECS 140"
    )
    assert out["source"] == "search_faculty, search_courses"
    assert out["response_kind"] == "rag"
    assert set(out) >= {"answer", "context", "source", "results", "response_kind", "sub_queries"}

    first_prompt = model.seen[0]
    assert isinstance(first_prompt[0], SystemMessage)
    assert first_prompt[0].content == prompts.REACT_SYSTEM_PROMPT
    assert [m.content for m in first_prompt[1:]] == ["I'm a CS major", "Nice!", "robotics profs and EECS 140?"]
    # The second model call sees the observations.
    observations = [m.content for m in model.seen[1] if m.type == "tool"]
    assert observations == [
        "[Source: search_faculty]\nsearch_faculty hit for EECS professors robotics",
        "[Source: search_courses]\nsearch_courses hit for EECS 140",
    ]


def test_empty_tool_results_become_a_clear_observation():
    calls = []
    model = scripted(
        AIMessage("", tool_calls=[tool_call("vector_search", "KU wifi", "a")]),
        "I don't have that specific info right now; ku.edu is the best place to check.",
    )
    agent = agent_mod.build_react_agent(tools=_fake_tools(calls, empty_for=lambda n, q: True), model=model)
    out = agent_mod.ask_react("how do I connect to KU wifi", agent=agent)
    assert [m.content for m in model.seen[1] if m.type == "tool"] == [agent_mod.NO_RESULTS_OBSERVATION]
    assert out["results"] == [] and out["context"] == "" and out["source"] == "none"


def test_a_failing_tool_does_not_end_the_turn():
    from langchain_core.tools import tool

    @tool
    def search_faculty(query: str, classification: Optional[dict] = None) -> dict:
        """Find KU faculty."""
        raise ConnectionError("chroma down")

    model = scripted(
        AIMessage("", tool_calls=[tool_call("search_faculty", "robotics", "a")]),
        "I couldn't look that up right now.",
    )
    agent = agent_mod.build_react_agent(tools=[search_faculty], model=model)
    out = agent_mod.ask_react("robotics professors", agent=agent)
    assert out["answer"] == "I couldn't look that up right now."
    assert "failed" in [m for m in model.seen[1] if m.type == "tool"][0].content


def test_runaway_agent_stops_at_the_recursion_limit():
    calls = []
    model = scripted(AIMessage("Thought: search again", tool_calls=[tool_call("vector_search", "loop", "a")]))
    agent = agent_mod.build_react_agent(tools=_fake_tools(calls), model=model)
    out = agent_mod.ask_react("anything", agent=agent)
    assert out["answer"] == prompts.REACT_GIVE_UP_ANSWER
    assert len(calls) == prompts.REACT_MAX_TOOL_CALLS
    assert out["results"]  # what it found before stopping is kept


def test_no_tool_answer_for_off_topic_question():
    calls = []
    model = scripted("That's outside what I cover; I'm here for KU questions.")
    agent = agent_mod.build_react_agent(tools=_fake_tools(calls), model=model)
    out = agent_mod.ask_react("capital of France", agent=agent)
    assert calls == [] and out["sub_queries"] == [] and out["results"] == []
    assert out["answer"].startswith("That's outside")


def test_strip_thoughts():
    text = "Thought: check courses\n**Thought**: more\nEECS 140 is a course.\nthought: x"
    assert agent_mod.strip_thoughts(text) == "EECS 140 is a course."


def test_react_prompt_keeps_the_production_answer_rules():
    assert prompts.REACT_SYSTEM_PROMPT.endswith(prompts.SYSTEM_PROMPT)
    for t in ALL_TOOLS:
        assert t.name in prompts.REACT_INSTRUCTIONS, t.name


# ─────────────────────────────────────────────────────────────────────────────
# Variants
# ─────────────────────────────────────────────────────────────────────────────

def test_every_variant_has_a_spec_and_metadata():
    for v in PROMPT_VARIANTS:
        meta = prompts.variant_metadata(v)
        assert meta["variant"] == v and {"router", "splitter", "runtime"} <= set(meta)
    assert prompts.variant_metadata("baseline")["prompt_versions"] == {}
    assert set(prompts.variant_metadata("few_shot_cot")["prompt_versions"]) == {"router_few_shot", "decompose_cot"}
    assert set(prompts.variant_metadata("react")["prompt_versions"]) == {"react"}
    with pytest.raises(ValueError):
        prompts.variant_metadata("zero_shot")


def test_variant_flags():
    assert [v for v in PROMPT_VARIANTS if prompts.uses_few_shot_router(v)] == ["few_shot", "few_shot_cot"]
    assert [v for v in PROMPT_VARIANTS if prompts.uses_cot_splitter(v)] == ["cot", "few_shot_cot"]
    assert [v for v in PROMPT_VARIANTS if prompts.uses_react_agent(v)] == ["react"]


def test_prompt_versions_change_when_a_prompt_changes(monkeypatch):
    before = prompts.prompt_versions()
    monkeypatch.setattr(prompts, "DECOMPOSE_COT_PROMPT", prompts.DECOMPOSE_COT_PROMPT + " ")
    after = prompts.prompt_versions()
    assert after["decompose_cot"] != before["decompose_cot"]
    assert after["router_few_shot"] == before["router_few_shot"]
