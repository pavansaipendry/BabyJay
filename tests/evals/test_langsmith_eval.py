"""
Offline tests for app/evals/langsmith_eval.py: no LangSmith account, API keys,
ChromaDB or data/ folder needed. LangSmith and the BabyJay pipelines are faked;
the last test runs the real langsmith evaluate() locally with upload_runs=False.
"""

import datetime as dt
import os
import re
import uuid
from types import SimpleNamespace

import pytest

from app.evals import langsmith_eval as le
from app.graph import config
from app.scripts import eval_rag


@pytest.fixture(autouse=True)
def _restore_langsmith_env():
    """enable_tracing() writes os.environ directly; keep that from leaking into other tests."""
    saved = {k: v for k, v in os.environ.items() if k.startswith("LANGSMITH_")}
    yield
    for k in [k for k in os.environ if k.startswith("LANGSMITH_")]:
        del os.environ[k]
    os.environ.update(saved)


# ── fakes ─────────────────────────────────────────────────────────────────────

class FakeDatasetClient:
    """The slice of langsmith.Client that upload_dataset uses, kept in memory."""

    def __init__(self):
        self.datasets = {}
        self.examples = {}
        self.calls = []

    def has_dataset(self, *, dataset_name):
        return dataset_name in self.datasets

    def read_dataset(self, *, dataset_name):
        return self.datasets[dataset_name]

    def create_dataset(self, name, **kwargs):
        self.calls.append(("create_dataset", name))
        self.datasets[name] = SimpleNamespace(id=uuid.uuid4(), name=name)
        return self.datasets[name]

    def list_examples(self, *, dataset_id):
        return [ex for ex in self.examples.values() if ex.dataset_id == dataset_id]

    def create_examples(self, *, dataset_id, examples):
        self.calls.append(("create_examples", len(examples)))
        for e in examples:
            ex_id = uuid.uuid4()
            self.examples[ex_id] = SimpleNamespace(
                id=ex_id, dataset_id=dataset_id, inputs=dict(e["inputs"]), outputs=dict(e["outputs"]),
                # LangSmith adds keys of its own to metadata; the diff must ignore them
                metadata={**e["metadata"], "dataset_split": ["base"]},
            )

    def update_example(self, example_id, *, inputs, outputs, metadata):
        self.calls.append(("update_example", metadata["id"]))
        ex = self.examples[example_id]
        ex.inputs, ex.outputs, ex.metadata = inputs, outputs, metadata

    def delete_example(self, example_id):
        self.calls.append(("delete_example", self.examples[example_id].metadata.get("id")))
        del self.examples[example_id]


def _qa(qid, question="q?", pattern=r"\bx\b"):
    return {"id": qid, "difficulty": "easy", "domain": "course", "question": question,
            "ground_truth": "x", "entity_check": pattern, "notes": ""}


def _row(scores, error=None):
    return {
        "run": SimpleNamespace(error=error),
        "evaluation_results": {"results": [SimpleNamespace(key=k, score=v) for k, v in scores.items()]},
    }


# ── dataset ───────────────────────────────────────────────────────────────────

def test_examples_mirror_every_qa_pair():
    examples = le.build_examples()
    assert len(examples) == len(eval_rag.QA_PAIRS) == 46
    ids = [e["metadata"]["id"] for e in examples]
    assert len(set(ids)) == len(ids)
    for e, qa in zip(examples, eval_rag.QA_PAIRS):
        assert e["inputs"] == {"question": qa["question"]}
        assert e["outputs"] == {"ground_truth": qa["ground_truth"], "entity_check": qa["entity_check"]}
        assert set(e["metadata"]) == {"id", "difficulty", "domain", "notes"}
        re.compile(e["outputs"]["entity_check"])


def test_build_examples_rejects_duplicate_ids_and_bad_regex():
    with pytest.raises(ValueError, match="duplicate"):
        le.build_examples([_qa("A"), _qa("A")])
    with pytest.raises(re.error):
        le.build_examples([_qa("A", pattern="(unclosed")])


def test_upload_creates_then_is_a_no_op():
    client = FakeDatasetClient()
    le.upload_dataset(client=client)
    assert ("create_dataset", config.DATASET_NAME) in client.calls
    assert ("create_examples", 46) in client.calls
    assert len(client.examples) == 46

    client.calls.clear()
    le.upload_dataset(client=client)
    assert client.calls == []          # nothing changed, nothing sent


def test_upload_syncs_edits_and_removals_by_qa_id():
    client = FakeDatasetClient()
    le.upload_dataset("tiny", client=client, qa_pairs=[_qa("A"), _qa("B"), _qa("C")])
    ids_before = {ex.metadata["id"]: ex.id for ex in client.examples.values()}

    client.calls.clear()
    le.upload_dataset("tiny", client=client, qa_pairs=[_qa("A"), _qa("B", question="edited?"), _qa("D")])

    assert ("update_example", "B") in client.calls
    assert ("delete_example", "C") in client.calls
    assert ("create_examples", 1) in client.calls
    by_id = {ex.metadata["id"]: ex for ex in client.examples.values()}
    assert set(by_id) == {"A", "B", "D"}
    assert by_id["B"].inputs == {"question": "edited?"}
    assert by_id["B"].id == ids_before["B"]   # updated in place, so experiments stay comparable


# ── metrics ───────────────────────────────────────────────────────────────────

def test_retrieval_scores_precision_recall_mrr():
    results = [
        {"content": "EECS 168 Programming I"},
        {"content": "nothing", "metadata": {"email": "agah@ku.edu"}},   # nested fields count
        {"content": "nothing"},
        {"name": "Arvin Agah", "email": "agah@ku.edu"},
    ]
    s = le.retrieval_scores(results, r"agah@ku\.edu")
    assert s == {"precision": 0.5, "recall": 1.0, "mrr": 0.5}


def test_retrieval_scores_use_top_k_for_precision_but_full_list_for_mrr():
    results = [{"content": "miss"}] * 5 + [{"content": "Lewis Hall"}]
    s = le.retrieval_scores(results, r"Lewis Hall")
    assert s["precision"] == 0.0 and s["recall"] == 0.0
    assert s["mrr"] == pytest.approx(1 / 6)


def test_retrieval_match_ignores_no_break_spaces_in_scraped_data():
    # R10: the catalog stores "EECS\u00a0348"; the regex and the answer use a plain space.
    course = {"course_code": "EECS 581", "credits": 3, "prerequisites": "EECS\u00a0348, EECS\u00a0330"}
    assert le.result_matches(course, r"\b3\b.*credit|EECS 348|EECS 330")
    assert le.result_matches({"content": "EECS\u202f330"}, r"EECS 330")
    s = le.retrieval_scores([course], r"EECS 348")
    assert s == {"precision": 1.0, "recall": 1.0, "mrr": 1.0}


def test_retrieval_scores_edge_cases():
    assert le.retrieval_scores([], r"x") == {"precision": 0.0, "recall": 0.0, "mrr": 0.0}
    assert le.retrieval_scores([{"content": "x"}], "") == {"precision": None, "recall": None, "mrr": None}
    # an embedding vector is not text: a stray "4" in it must not count as a match
    assert not le.result_matches({"content": "no", "embedding": [0.4] * 32 + [4]}, r"\b4\b")


def test_entity_precision_evaluator_wraps_eval_rag():
    ref = {"entity_check": r"\$376\.60|\$376"}
    hit = le.entity_precision({}, {"answer": "It's $376.60 per credit hour."}, ref)
    miss = le.entity_precision({}, {"answer": "I don't know."}, ref)
    assert (hit["key"], hit["score"]) == ("entity_precision", 1.0)
    assert miss["score"] == 0.0


def test_retrieval_evaluator_reports_three_keys():
    out = le.retrieval_metrics({}, {"results": [{"content": "Lewis Hall"}]}, {"entity_check": "Lewis Hall"})
    assert {r["key"]: r["score"] for r in out["results"]} == {
        "retrieval_precision@5": 1.0, "retrieval_recall@5": 1.0, "retrieval_mrr": 1.0,
    }


def test_judges_call_the_existing_eval_rag_functions(monkeypatch):
    seen = {}

    def fake(name):
        def f(*args):
            seen[name] = args
            return {"score": 0.75, "explanation": name}
        return f

    for fn in ["eval_retrieval_relevance", "eval_groundedness", "eval_correctness", "eval_response_relevance"]:
        monkeypatch.setattr(eval_rag, fn, fake(fn))
    inputs, outputs = {"question": "Q"}, {"answer": "A", "context": "C"}
    ref = {"ground_truth": "GT", "entity_check": "x"}
    keys = [le._make_judge(k)(inputs, outputs, ref) for k in le.JUDGE_KEYS]

    assert [k["key"] for k in keys] == list(le.JUDGE_KEYS)
    assert all(k["score"] == 0.75 for k in keys)
    assert seen == {
        "eval_retrieval_relevance": ("Q", "C"),
        "eval_groundedness": ("Q", "C", "A"),
        "eval_correctness": ("Q", "A", "GT"),
        "eval_response_relevance": ("Q", "A"),
    }


def test_a_failing_judge_scores_none_instead_of_raising(monkeypatch):
    def boom(*a):
        raise RuntimeError("rate limited")
    monkeypatch.setattr(eval_rag, "eval_groundedness", boom)
    out = le._make_judge("groundedness")({"question": "Q"}, {"answer": "A", "context": "C"}, {})
    assert out["score"] is None and "rate limited" in out["comment"]


def test_skip_judges_keeps_only_the_offline_evaluators():
    assert [e.__name__ for e in le.build_evaluators(judges=False)] == ["entity_precision", "retrieval_metrics"]
    assert len(le.build_evaluators()) == 6


# ── targets ───────────────────────────────────────────────────────────────────

def test_one_target_per_prompt_variant_plus_legacy():
    assert le.all_targets() == ["legacy"] + [f"graph:{v}" for v in config.PROMPT_VARIANTS]
    with pytest.raises(ValueError):
        le.resolve_target("graph:nope")
    with pytest.raises(ValueError):
        le.resolve_target("baseline")


@pytest.mark.parametrize("variant", config.PROMPT_VARIANTS)
def test_graph_targets_resolve_variants_through_graph_ask(monkeypatch, variant):
    from app.graph import graph
    calls = []

    def fake_ask(question, history=None, variant="baseline"):
        calls.append((question, variant))
        return {"answer": "a", "context": "c", "source": "s", "response_kind": "rag", "sub_queries": [question],
                "results": [{"content": str(i), "embedding": [0.1] * 64} for i in range(30)]}

    monkeypatch.setattr(graph, "ask", fake_ask)
    out = le.resolve_target(f"graph:{variant}")({"question": "who teaches EECS 168?"})
    assert calls == [("who teaches EECS 168?", variant)]
    assert {"answer", "context", "source", "results"} <= set(out)
    assert len(out["results"]) == le.MAX_TRACED_RESULTS
    assert all("embedding" not in r for r in out["results"])


def test_legacy_target_uses_the_router_and_eval_rag_answer(monkeypatch):
    from app.graph import deps

    class FakeRouter:
        def route(self, query):
            return {"results": [{"content": "agah@ku.edu"}], "context": "[Source: faculty]\nagah@ku.edu",
                    "source": "faculty_searcher"}

    monkeypatch.setattr(deps, "get_router", lambda: FakeRouter())
    monkeypatch.setattr(eval_rag, "_generate_answer", lambda q, c: f"answer from {len(c)} chars")
    out = le.resolve_target("legacy")({"question": "Agah's email?"})
    assert out["source"] == "faculty_searcher"
    assert out["results"] == [{"content": "agah@ku.edu"}]
    assert out["answer"].startswith("answer from")


def test_unmerged_pieces_are_reported_not_run(monkeypatch):
    from app.graph import agent, deps, graph
    monkeypatch.setattr(deps, "default_deps", lambda variant="baseline": None)

    def stub(*a, **k):
        raise NotImplementedError("implemented on the graph branch")

    monkeypatch.setattr(graph, "build_graph", stub)
    monkeypatch.setattr(agent, "build_react_agent", stub)
    le.check_target_ready("legacy")
    for t in ["graph:baseline", "graph:react"]:
        with pytest.raises(RuntimeError, match="not ready"):
            le.check_target_ready(t)


# ── experiments and CLI ───────────────────────────────────────────────────────

class FakeEvalClient(FakeDatasetClient):
    def __init__(self, entity_score=1.0, projects=()):
        super().__init__()
        self.evaluated = []
        self.entity_score = entity_score
        self.projects = list(projects)

    def evaluate(self, target, **kwargs):
        self.evaluated.append((target, kwargs))
        return [_row({"entity_precision": self.entity_score, "retrieval_mrr": 0.5}) for _ in range(3)]

    def list_projects(self, **kwargs):
        return self.projects


def test_run_experiment_wires_dataset_evaluators_and_metadata():
    client = FakeEvalClient()
    le.run_experiment("graph:few_shot", prefix="ci", judges=False, client=client)
    target, kw = client.evaluated[0]
    assert target.__name__ == "babyjay_graph_few_shot"
    assert kw["data"] == config.DATASET_NAME
    assert kw["experiment_prefix"] == "ci-babyjay-graph-few_shot"
    assert [e.__name__ for e in kw["evaluators"]] == ["entity_precision", "retrieval_metrics"]
    md = kw["metadata"]
    assert md["target"] == "graph:few_shot" and md["variant"] == "few_shot"
    assert md["answer_model"] == config.ANSWER_MODEL and md["fast_model"] == config.FAST_MODEL
    assert md["judge_model"] == eval_rag.JUDGE_MODEL and md["git_sha"]
    assert md["groundedness_context"] == "full"


def test_aggregate_means_and_errors():
    agg = le.aggregate([_row({"entity_precision": 1.0}), _row({"entity_precision": 0.0}, error="boom"),
                        _row({"entity_precision": None})])
    assert agg["means"] == {"entity_precision": 0.5}
    assert (agg["runs"], agg["errors"]) == (3, 1)


def test_main_needs_a_langsmith_key(monkeypatch):
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    assert le.main(["--upload"]) == 2


def test_main_runs_every_target_and_applies_the_entity_gate(monkeypatch, capsys):
    monkeypatch.setattr(le, "check_target_ready", lambda t: None)
    warmed = []
    monkeypatch.setattr(le, "warm_up", warmed.append)
    client = FakeEvalClient(entity_score=0.9)
    code = le.main(["--upload", "--all-variants", "--skip-judges"], client=client)
    assert [kw["experiment_prefix"] for _, kw in client.evaluated] == [
        "babyjay-" + t.replace(":", "-") for t in le.all_targets()
    ]
    assert len(client.examples) == 46
    assert warmed == le.all_targets()                  # every target warmed before its run
    assert code == 1                                   # 0.90 < 0.93
    assert "| graph:react |" in capsys.readouterr().out

    client = FakeEvalClient(entity_score=0.95)
    assert le.main(["--target", "legacy"], client=client) == 0


def test_main_skips_targets_that_are_not_merged(monkeypatch):
    def ready(t):
        if t == "graph:react":
            raise RuntimeError("graph:react is not ready")
    monkeypatch.setattr(le, "check_target_ready", ready)
    monkeypatch.setattr(le, "warm_up", lambda t: None)
    client = FakeEvalClient()
    assert le.main(["--target", "legacy", "--target", "graph:react"], client=client) == 1
    assert len(client.evaluated) == 1


def test_tracing_is_switched_on_only_with_a_key(monkeypatch):
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    assert le.enable_tracing() is False
    assert "LANGSMITH_TRACING" not in os.environ
    monkeypatch.setenv("LANGSMITH_API_KEY", "test")
    monkeypatch.setenv("LANGSMITH_PROJECT", "p")
    assert le.enable_tracing() is True
    assert os.environ["LANGSMITH_TRACING"] == "true"


def test_summary_takes_the_newest_experiment_per_target():
    t0 = dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc)

    def project(target, days, ep):
        return SimpleNamespace(extra={"metadata": {"target": target}}, start_time=t0 + dt.timedelta(days=days),
                               feedback_stats={"entity_precision": {"avg": ep, "n": 46}})

    client = FakeEvalClient(projects=[project("graph:react", 0, 0.5), project("graph:react", 2, 0.8),
                                      project("legacy", 1, 0.93),
                                      SimpleNamespace(extra={}, start_time=t0, feedback_stats={})])
    rows = le.latest_experiments(client)
    assert list(rows) == ["legacy", "graph:react"]
    assert rows["graph:react"]["entity_precision"] == 0.8
    table = le.summary_table(rows)
    assert "| legacy | 0.93 |" in table and "| graph:react | 0.80 |" in table


def test_end_to_end_with_real_langsmith_evaluate_offline(monkeypatch):
    """The real langsmith evaluate() runs our target and evaluators; nothing is uploaded."""
    langsmith = pytest.importorskip("langsmith")
    from langsmith import schemas
    from langsmith.evaluation import evaluate
    from app.graph import graph

    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setattr(graph, "ask", lambda q, history=None, variant="baseline": {
        "answer": "agah@ku.edu", "context": "ctx", "source": "s",
        "results": [{"content": "miss"}, {"content": "agah@ku.edu"}],
    })
    now = dt.datetime.now(dt.timezone.utc)
    ds = uuid.uuid4()
    data = [schemas.Example(id=uuid.uuid4(), dataset_id=ds, created_at=now, **e) for e in le.build_examples()[:2]]
    client = langsmith.Client(api_key="offline", api_url="http://127.0.0.1:9")
    results = evaluate(le.resolve_target("graph:baseline"), data=data, evaluators=le.build_evaluators(judges=False),
                       upload_runs=False, client=client, max_concurrency=0)
    agg = le.aggregate(results)
    assert agg["runs"] == 2 and agg["errors"] == 0
    assert agg["means"]["entity_precision"] == 0.5     # E01 matches, E02 (\b4\b) doesn't
    assert agg["means"]["retrieval_mrr"] == 0.25        # rank 2 on E01, none on E02


# ── concurrency: the run used to stop after its first example ─────────────────

import threading
import time


class _SlowRouter:
    """Stands in for QueryRouter: slow to build, counts how often it is built."""
    built = 0

    def __init__(self):
        type(self).built += 1
        time.sleep(0.05)
        self.vector_retriever = object()

    def route(self, question):
        return {"context": "ctx", "source": "s",
                "results": [{"content": "miss"}, {"content": "agah@ku.edu"}]}


@pytest.fixture
def fresh_router(monkeypatch):
    from app.graph import deps
    import app.rag.router as router_mod
    _SlowRouter.built = 0
    monkeypatch.setattr(deps, "_router", None)
    monkeypatch.setattr(router_mod, "QueryRouter", _SlowRouter)
    return deps


def test_get_router_builds_one_router_under_concurrent_first_calls(fresh_router):
    barrier = threading.Barrier(8)
    seen = []

    def worker():
        barrier.wait()
        seen.append(fresh_router.get_router())

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert _SlowRouter.built == 1
    assert len(seen) == 8 and all(r is seen[0] for r in seen)


def test_reranker_is_loaded_once_under_concurrent_first_calls(monkeypatch):
    import app.rag.router as router_mod
    import app.rag.reranker as reranker_mod
    loads = []

    class SlowReranker:
        def __init__(self):
            loads.append(1)
            time.sleep(0.05)

    monkeypatch.setattr(reranker_mod, "Reranker", SlowReranker)
    monkeypatch.setattr(router_mod, "_reranker", None)
    monkeypatch.setattr(router_mod, "_reranker_tried", False)
    barrier = threading.Barrier(8)
    got = []

    def worker():
        barrier.wait()
        got.append(router_mod._get_reranker())

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert len(loads) == 1
    assert len(got) == 8 and all(r is got[0] for r in got)


def test_warm_up_builds_the_lazy_pieces_on_the_calling_thread(monkeypatch, fresh_router):
    import app.rag.router as router_mod
    from app.graph import graph
    from app.graph import chains
    from app.tools import intent_detector
    me = threading.get_ident()
    calls = []

    def record(name):
        def f(*a, **k):
            calls.append((name, threading.get_ident()))
        return f

    monkeypatch.setattr(router_mod, "_get_reranker", record("reranker"))
    monkeypatch.setattr(graph, "_graph_for", record("graph"))
    monkeypatch.setattr(chains, "_rlhf_optimizer", record("rlhf"))
    monkeypatch.setattr(intent_detector, "get_live_course_detector", record("live"))
    monkeypatch.setenv("BABYJAY_LIVE_LOOKUP", "1")

    le.warm_up("legacy")
    assert _SlowRouter.built == 1
    assert [c for c, _ in calls] == ["reranker"]

    calls.clear()
    le.warm_up("graph:cot")
    assert [c for c, _ in calls] == ["reranker", "rlhf", "live", "graph"]
    assert all(tid == me for _, tid in calls)
    assert _SlowRouter.built == 1                       # still the same router


def test_warm_up_reports_failures_instead_of_raising(monkeypatch, capsys):
    from app.graph import deps

    def boom():
        raise FileNotFoundError("data/vectordb")

    monkeypatch.setattr(deps, "get_router", boom)
    monkeypatch.setattr("app.rag.router._get_reranker", lambda: None)
    le.warm_up("legacy")
    assert "warm-up: router failed (FileNotFoundError" in capsys.readouterr().err


def test_full_dataset_completes_with_four_workers(monkeypatch, fresh_router):
    """All 46 examples through the real langsmith evaluate() on 4 threads, cold start."""
    langsmith = pytest.importorskip("langsmith")
    from langsmith import schemas
    from langsmith.evaluation import evaluate

    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setattr(eval_rag, "_generate_answer", lambda q, ctx: "agah@ku.edu")
    now = dt.datetime.now(dt.timezone.utc)
    ds = uuid.uuid4()
    data = [schemas.Example(id=uuid.uuid4(), dataset_id=ds, created_at=now, **e) for e in le.build_examples()]
    client = langsmith.Client(api_key="offline", api_url="http://127.0.0.1:9")

    done = {}

    def run():
        done["results"] = list(evaluate(
            le.resolve_target("legacy"), data=data, evaluators=le.build_evaluators(judges=False),
            upload_runs=False, client=client, max_concurrency=4,
        ))

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(60)
    assert not t.is_alive(), "evaluate() stopped making progress"
    agg = le.aggregate(done["results"])
    assert agg["runs"] == 46 and agg["errors"] == 0
    assert _SlowRouter.built == 1
