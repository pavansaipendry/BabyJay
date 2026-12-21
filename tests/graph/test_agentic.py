"""
The agentic variant (app/graph/agentic.py), offline: a scripted selector model,
a recording answer model and fake tools. No API keys, no data/ folder.
"""

from typing import Any, Dict, List, Optional

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app.graph import agentic
from app.graph.agentic import AgenticDeps, ask_agentic, build_agentic_graph
from app.graph.state import empty_route_result


class ScriptedModel(BaseChatModel):
    """Returns its responses in order (the last repeats) and records every prompt."""
    responses: List[BaseMessage]
    seen: List[List[BaseMessage]] = Field(default_factory=list)
    bound: List[Any] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.seen.append(list(messages))
        msg = self.responses[min(len(self.seen) - 1, len(self.responses) - 1)]
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def bind_tools(self, tools, **kwargs):
        self.bound = list(tools)
        return self


def call(_tool: str, _id: str, **args) -> Dict[str, Any]:
    return {"name": _tool, "args": args, "id": _id, "type": "tool_call"}


class AnyArgs(BaseModel):
    query: Optional[str] = None
    name: Optional[str] = None
    codes: Optional[str] = None
    semester: Optional[str] = None
    event: Optional[str] = None
    category: Optional[str] = None


def make_tools(log: List[tuple], empty: frozenset = frozenset(), boom: frozenset = frozenset()):
    tools = {}
    for name in ("lookup_course", "find_faculty", "get_tuition", "get_housing", "get_academic_dates",
                 "search_knowledge_base"):
        def run(_name=name, **kwargs):
            args = {k: v for k, v in kwargs.items() if v is not None}
            log.append((_name, args))
            if _name in boom:
                raise RuntimeError("database locked")
            if _name in empty:
                return empty_route_result({})
            rows = [{"content": f"{_name} row {i}", "n": i} for i in range(3)]
            return {"results": rows, "context": f"[Source: {_name}]\n" + "\n".join(r["content"] for r in rows),
                    "source": f"structured_{_name}", "query_info": {}, "result_count": 3}
        tools[name] = StructuredTool.from_function(func=run, name=name, description=f"fake {name}", args_schema=AnyArgs)
    return tools


def make_deps(selector_responses, *, empty=frozenset(), boom=frozenset(), answer="final answer", enhance=None):
    log: List[tuple] = []
    selector = ScriptedModel(responses=selector_responses)
    answer_model = ScriptedModel(responses=[AIMessage(answer)])
    deps = AgenticDeps(
        selector=selector,
        answer_model=answer_model,
        tools=make_tools(log, empty, boom),
        greeting=RunnableLambda(lambda x: "Hey there!"),
        about=RunnableLambda(lambda x: "I'm BabyJay."),
        **({"enhance_prompt": enhance} if enhance else {}),
    )
    return deps, log, selector, answer_model


def run(question, deps, history=None):
    return ask_agentic(question, history, graph=build_agentic_graph(deps))


TWO_PART = "What is Fengjun Li's email and what on-campus housing is available for graduate students?"


def test_two_part_question_calls_two_tools_in_one_turn_and_answers_from_both():
    deps, log, selector, answer_model = make_deps([
        AIMessage("", tool_calls=[call("find_faculty", "a", name="Fengjun Li"), call("get_housing", "b")]),
    ])
    out = run(TWO_PART, deps)

    assert sorted(n for n, _ in log) == ["find_faculty", "get_housing"]
    assert ("find_faculty", {"name": "Fengjun Li"}) in log
    # Both calls returned rows, so there is no second selector turn.
    assert len(selector.seen) == 1
    assert out["answer"] == "final answer"
    assert out["sub_queries"] == ["find_faculty(name='Fengjun Li')", "get_housing()"]
    assert out["source"] == "structured_find_faculty, structured_get_housing"
    # One block per lookup, both in the answer model's user turn.
    user_turn = answer_model.seen[0][-1].content
    assert "[Lookup: find_faculty(name='Fengjun Li')]" in user_turn and "[Lookup: get_housing()]" in user_turn
    assert "[KU database info for this question]" in user_turn
    # Results interleave the two calls so both parts are in the top 5.
    assert [r["content"] for r in out["results"][:4]] == [
        "find_faculty row 0", "get_housing row 0", "find_faculty row 1", "get_housing row 1"]


def test_selector_sees_cached_system_prompt_and_the_question():
    deps, _, selector, _ = make_deps([AIMessage("", tool_calls=[call("lookup_course", "a", codes="EECS 168")])])
    run("How many credit hours is EECS 168?", deps)
    system = selector.seen[0][0]
    assert isinstance(system, SystemMessage)
    assert system.content == [{"type": "text", "text": agentic.SELECTOR_SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}]
    assert selector.seen[0][-1].content == "How many credit hours is EECS 168?"


def test_answer_system_prompt_caches_the_stable_part_and_keeps_rlhf_additions_separate():
    deps, _, _, answer_model = make_deps(
        [AIMessage("", tool_calls=[call("lookup_course", "a", codes="EECS 168")])],
        enhance=lambda base, q: base + "\nLEARNED FROM USER FEEDBACK:\n- be brief",
    )
    run("How many credit hours is EECS 168?", deps)
    blocks = answer_model.seen[0][0].content
    assert blocks[0]["cache_control"] == {"type": "ephemeral"}
    assert blocks[0]["text"].endswith(agentic.ANSWER_RULES) and "BabyJay" in blocks[0]["text"]
    assert blocks[1] == {"type": "text", "text": "LEARNED FROM USER FEEDBACK:\n- be brief"}
    assert "cache_control" not in blocks[1]


def test_no_tool_call_on_the_first_turn_falls_back_to_the_knowledge_base():
    deps, log, _, _ = make_deps([AIMessage("DONE")])
    out = run("Which dining halls are open on weekends?", deps)
    assert log == [("search_knowledge_base", {"query": "Which dining halls are open on weekends?"})]
    assert out["sub_queries"] == ["search_knowledge_base(query='Which dining halls are open on weekends?')"]


def test_selector_failure_falls_back_to_the_knowledge_base():
    deps, log, _, _ = make_deps([AIMessage("")])

    def broken(*a, **k):
        raise RuntimeError("overloaded")

    deps = AgenticDeps(**{**deps.__dict__, "selector": RunnableLambda(broken)})
    out = run("Where is Mrs. E's?", deps)
    assert [n for n, _ in log] == ["search_knowledge_base"]
    assert out["answer"] == "final answer"


def test_empty_lookup_gets_a_second_turn_with_the_observation():
    deps, log, selector, _ = make_deps([
        AIMessage("", tool_calls=[call("find_faculty", "a", name="Dr. Nobody")]),
        AIMessage("", tool_calls=[call("search_knowledge_base", "b", query="Dr. Nobody KU")]),
        AIMessage("DONE"),
    ], empty=frozenset({"find_faculty"}))
    out = run("What is Dr. Nobody's email?", deps)
    assert [n for n, _ in log] == ["find_faculty", "search_knowledge_base"]
    # Second turn saw the "No matching rows." observation for the first call.
    tool_msgs = [m for m in selector.seen[1] if isinstance(m, ToolMessage)]
    assert [m.content for m in tool_msgs] == ["No matching rows."]
    # The knowledge base answered, so no third selector turn.
    assert len(selector.seen) == 2
    assert out["source"] == "structured_search_knowledge_base"


def test_tool_errors_are_observations_not_crashes():
    deps, log, selector, _ = make_deps([
        AIMessage("", tool_calls=[call("get_tuition", "a"), call("get_housing", "b")]),
        AIMessage("DONE"),
    ], boom=frozenset({"get_tuition"}))
    out = run("Tuition and housing?", deps)
    errors = [m.content for m in selector.seen[1] if isinstance(m, ToolMessage)]
    assert errors[0].startswith("Tool error: RuntimeError: database locked")
    assert out["answer"] == "final answer" and "[Lookup: get_housing()]" in out["context"]


def test_rounds_and_calls_are_capped():
    keeps_asking = AIMessage("", tool_calls=[call("find_faculty", "a", name="x"), call("find_faculty", "b", name="y")])
    deps, log, selector, _ = make_deps([keeps_asking], empty=frozenset({"find_faculty"}))
    run("Who?", deps)
    assert len(selector.seen) <= agentic.MAX_SELECT_ROUNDS
    assert len(log) <= agentic.MAX_TOOL_CALLS


def test_unknown_tool_names_are_dropped():
    deps, log, _, _ = make_deps([AIMessage("", tool_calls=[call("drop_tables", "a"), call("get_housing", "b")])])
    run("Housing?", deps)
    assert [n for n, _ in log] == ["get_housing"]


@pytest.mark.parametrize("question,expected", [("hi", "Hey there!"), ("who are you?", "I'm BabyJay.")])
def test_greetings_skip_tools(question, expected):
    deps, log, selector, _ = make_deps([AIMessage("DONE")])
    out = run(question, deps)
    assert out["answer"] == expected and out["response_kind"] != "rag"
    assert log == [] and selector.seen == [] and out["results"] == []


def test_history_reaches_the_selector():
    deps, _, selector, _ = make_deps([AIMessage("", tool_calls=[call("find_faculty", "a", name="Fengjun Li")])])
    history = [{"role": "user", "content": "Tell me about Fengjun Li"}, {"role": "assistant", "content": "She works on security."}]
    run("what's her email?", deps, history)
    contents = [m.content for m in selector.seen[0][1:]]
    assert contents == ["Tell me about Fengjun Li", "She works on security.", "what's her email?"]


def test_answer_failure_returns_the_rows():
    deps, _, _, _ = make_deps([AIMessage("", tool_calls=[call("get_housing", "a")])])

    def broken(*a, **k):
        raise RuntimeError("down")

    deps = AgenticDeps(**{**deps.__dict__, "answer_model": RunnableLambda(broken)})
    out = run("Housing?", deps)
    assert out["answer"].startswith(agentic.ANSWER_FALLBACK_PREFIX) and "get_housing row 0" in out["answer"]


def test_usage_is_summed_per_model():
    sel = AIMessage("", tool_calls=[call("get_housing", "a")],
                    usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110,
                                    "input_token_details": {"cache_read": 80, "cache_creation": 0}})
    deps, _, _, _ = make_deps([sel])
    out = run("Housing?", deps)
    assert out["usage"]["selector"] == {"calls": 1, "input_tokens": 100, "output_tokens": 10,
                                        "cache_read": 80, "cache_creation": 0}


def test_share_budget_and_interleave():
    texts = ["a" * 10, "b\n" * 100, "c" * 50]
    out = agentic.share_budget(texts, 120)
    assert out[0] == texts[0] and out[2] == texts[2]          # short ones stay whole
    assert out[1].endswith("[...more rows truncated]") and len(out[1]) < 100
    assert agentic.interleave([[1, 2, 3], ["a"], [True, False]]) == [1, "a", True, 2, False, 3]


def test_graph_ask_routes_the_agentic_variant(monkeypatch):
    from app.graph import graph
    seen = []
    monkeypatch.setattr(agentic, "ask_agentic", lambda q, h=None: seen.append(q) or {"answer": "x"})
    assert graph.ask("hello?", variant="agentic") == {"answer": "x"}
    assert seen == ["hello?"]
    with pytest.raises(ValueError):
        graph.build_graph(__import__("tests.graph.fakes", fromlist=["x"]).make_fake_deps(variant="agentic")[0])
