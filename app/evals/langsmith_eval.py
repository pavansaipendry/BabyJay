"""
LangSmith dataset, evaluators and experiments for BabyJay.     (langsmith piece)

Dataset
-------
DATASET_NAME (app.graph.config), one example per QA pair in
app/scripts/eval_rag.py QA_PAIRS (46 today; read from there, never copied):
    inputs   {"question"}
    outputs  {"ground_truth", "entity_check"}
    metadata {"id", "difficulty", "domain", "notes"}
Upload is idempotent: examples are keyed by QA id. New pairs are created, edited
pairs are updated in place, and pairs removed from QA_PAIRS are deleted, so the
dataset always mirrors the file.

Targets (each one is its own experiment on the same dataset, compared side by side)
-------
"legacy"            the current router pipeline, as app.scripts.eval_rag.ask_babyjay()
                    runs it: QueryRouter.route() + eval_rag._generate_answer(). Reuses
                    one router per process and also returns the ranked results, which
                    ask_babyjay() drops and the retrieval metrics need.
"graph:<variant>"   app.graph.graph.ask(variant=...) for each of config.PROMPT_VARIANTS
                    (baseline, few_shot, cot, few_shot_cot, react, agentic; graph.ask
                    hands "react" to the ReAct agent and "agentic" to app.graph.agentic)
All return answer, context, source, results. Experiment metadata records the
target, variant, model ids and git sha.

Evaluators (one feedback key each)
----------
entity_precision        the entity_check regex found in the answer (0/1),
                        eval_rag.eval_entity_precision unchanged
retrieval_precision@5   share of the top 5 retrieved results that match entity_check
retrieval_recall@5      1 if any of the top 5 matches entity_check. Each question has
                        one gold entity, so recall@5 is the same as hit@5
retrieval_mrr           1 / rank of the first matching result (0 when none matches)
retrieval_relevance, groundedness, correctness, response_relevance
                        the existing LLM-as-judge functions in eval_rag.py, unchanged
                        (skip them with --skip-judges to save judge calls)

Tracing
-------
With LANGSMITH_API_KEY set, LANGSMITH_TRACING defaults to "true", so every graph
node, chain and tool call shows up under its experiment run in LangSmith.

CLI
---
python -m app.evals.langsmith_eval --upload
python -m app.evals.langsmith_eval --target graph:baseline [--prefix NAME] [--min-entity-precision 0.93]
python -m app.evals.langsmith_eval --target legacy
python -m app.evals.langsmith_eval --upload --all-variants   # legacy + every graph variant
python -m app.evals.langsmith_eval --summary                 # markdown table of the latest experiments
python -m app.evals.langsmith_eval --qa-set heldout --upload --target legacy
                                  # the held-out set (app/evals/heldout.py) in its own dataset
python -m app.evals.langsmith_eval --qa-set ci --upload --target graph:agentic --skip-judges \
    --min-entity-precision 0.9    # the per-PR smoke eval (.github/workflows/eval-smoke.yml)
Exits 1 when entity precision is below the threshold (CI gate) or a target is not
ready, 2 when LANGSMITH_API_KEY is missing.
Needs LANGSMITH_API_KEY, ANTHROPIC_API_KEY, OPENAI_API_KEY and the data/ folder.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import faulthandler
import os
import re
import signal
import subprocess
import sys
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from app.graph import config

TOP_K = 5                    # cut-off for precision@k / recall@k
MAX_TRACED_RESULTS = 20      # results kept in the run outputs (MRR is computed over these)

LEGACY_TARGET = "legacy"
GRAPH_PREFIX = "graph:"

# Column order for summaries: deterministic metrics first, then the LLM judges.
RETRIEVAL_KEYS: Tuple[str, ...] = (
    f"retrieval_precision@{TOP_K}",
    f"retrieval_recall@{TOP_K}",
    "retrieval_mrr",
)
JUDGE_KEYS: Tuple[str, ...] = ("retrieval_relevance", "groundedness", "correctness", "response_relevance")
METRIC_KEYS: Tuple[str, ...] = ("entity_precision",) + RETRIEVAL_KEYS + JUDGE_KEYS

_REPO_ROOT = Path(__file__).resolve().parents[2]


def all_targets() -> List[str]:
    return [LEGACY_TARGET] + [GRAPH_PREFIX + v for v in config.PROMPT_VARIANTS]


def _parse_target(target: str) -> Optional[str]:
    """Return the graph variant for a target name, None for legacy. Raises on anything else."""
    if target == LEGACY_TARGET:
        return None
    if target.startswith(GRAPH_PREFIX):
        variant = target[len(GRAPH_PREFIX):]
        if variant in config.PROMPT_VARIANTS:
            return variant
    raise ValueError(f"unknown target {target!r}; expected one of {', '.join(all_targets())}")


def _get_client(client: Any = None) -> Any:
    if client is not None:
        return client
    from langsmith import Client
    return Client()


# ── Dataset ───────────────────────────────────────────────────────────────────

def _qa_pairs() -> List[Dict[str, Any]]:
    from app.scripts.eval_rag import QA_PAIRS
    return QA_PAIRS


def _heldout_pairs() -> List[Dict[str, Any]]:
    from app.evals.heldout import HELDOUT_QA_PAIRS
    return HELDOUT_QA_PAIRS


def _ci_pairs() -> List[Dict[str, Any]]:
    by_id = {qa["id"]: qa for qa in _qa_pairs()}
    return [by_id[i] for i in config.CI_QA_IDS]


# --qa-set name -> (default LangSmith dataset name, QA pair loader, dataset description)
QA_SETS: Dict[str, Tuple[str, Callable[[], List[Dict[str, Any]]], str]] = {
    "rag46": (config.DATASET_NAME, _qa_pairs,
              "BabyJay RAG eval suite, one example per QA pair in "
              "app/scripts/eval_rag.py (synced by app/evals/langsmith_eval.py)."),
    "heldout": (config.HELDOUT_DATASET_NAME, _heldout_pairs,
                "BabyJay held-out QA set (app/evals/heldout.py): never tuned on. "
                "Synced by app/evals/langsmith_eval.py."),
    "ci": (config.CI_DATASET_NAME, _ci_pairs,
           "BabyJay per-PR smoke eval: config.CI_QA_IDS from app/scripts/eval_rag.py "
           "(synced by app/evals/langsmith_eval.py)."),
}


def build_examples(qa_pairs: Optional[Sequence[Mapping[str, Any]]] = None) -> List[Dict[str, Any]]:
    """QA pairs → LangSmith example dicts. Rejects duplicate ids and broken regexes."""
    qa_pairs = _qa_pairs() if qa_pairs is None else qa_pairs
    examples: List[Dict[str, Any]] = []
    seen = set()
    for qa in qa_pairs:
        qid = qa["id"]
        if qid in seen:
            raise ValueError(f"duplicate QA id {qid!r}")
        seen.add(qid)
        pattern = qa.get("entity_check", "") or ""
        if pattern:
            re.compile(pattern)  # fail at upload, not halfway through an experiment
        examples.append({
            "inputs": {"question": qa["question"]},
            "outputs": {"ground_truth": qa["ground_truth"], "entity_check": pattern},
            "metadata": {
                "id": qid,
                "difficulty": qa.get("difficulty", ""),
                "domain": qa.get("domain", ""),
                "notes": qa.get("notes", ""),
            },
        })
    return examples


def _needs_update(existing: Any, wanted: Mapping[str, Any]) -> bool:
    meta = existing.metadata or {}
    # LangSmith adds its own metadata keys (e.g. dataset_split); compare only ours.
    if any(meta.get(k) != v for k, v in wanted["metadata"].items()):
        return True
    return (existing.inputs or {}) != wanted["inputs"] or (existing.outputs or {}) != wanted["outputs"]


def upload_dataset(
    name: Optional[str] = None,
    client: Any = None,
    qa_pairs: Optional[Sequence[Mapping[str, Any]]] = None,
    description: Optional[str] = None,
) -> str:
    """Create or update the dataset; return its id."""
    name = name or config.DATASET_NAME
    client = _get_client(client)
    examples = build_examples(qa_pairs)

    if client.has_dataset(dataset_name=name):
        dataset = client.read_dataset(dataset_name=name)
    else:
        dataset = client.create_dataset(name, description=description or QA_SETS["rag46"][2])

    by_id: Dict[str, Any] = {}
    stale: List[Any] = []
    untagged = 0
    for ex in client.list_examples(dataset_id=dataset.id):
        qid = (ex.metadata or {}).get("id")
        if qid is None:
            untagged += 1          # added by hand in the UI; leave it alone
        elif qid in by_id:
            stale.append(ex.id)    # duplicate of an id we already have
        else:
            by_id[qid] = ex

    to_create: List[Dict[str, Any]] = []
    to_update: List[Tuple[Any, Dict[str, Any]]] = []
    for wanted in examples:
        current = by_id.pop(wanted["metadata"]["id"], None)
        if current is None:
            to_create.append(wanted)
        elif _needs_update(current, wanted):
            to_update.append((current.id, wanted))
    stale.extend(ex.id for ex in by_id.values())  # ids no longer in QA_PAIRS

    if to_create:
        client.create_examples(dataset_id=dataset.id, examples=to_create)
    for example_id, wanted in to_update:
        client.update_example(
            example_id,
            inputs=wanted["inputs"],
            outputs=wanted["outputs"],
            metadata=wanted["metadata"],
        )
    for example_id in stale:
        client.delete_example(example_id)

    print(
        f"Dataset {name!r}: {len(examples)} QA pairs "
        f"({len(to_create)} created, {len(to_update)} updated, {len(stale)} removed)"
    )
    if untagged:
        print(f"  note: {untagged} example(s) without a QA id were left as they are")
    return str(dataset.id)


# ── Retrieval metrics ─────────────────────────────────────────────────────────

def _flatten_text(value: Any, _depth: int = 0) -> str:
    """Every string / number inside a result dict, joined. Skips embedding vectors."""
    if _depth > 6 or value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, Mapping):
        return " ".join(
            _flatten_text(v, _depth + 1) for k, v in value.items() if "embedding" not in str(k).lower()
        )
    if isinstance(value, (list, tuple)):
        if len(value) > 16 and all(isinstance(v, (int, float)) for v in value):
            return ""  # a vector, not text
        return " ".join(_flatten_text(v, _depth + 1) for v in value)
    return ""


def _normalize(text: str) -> str:
    """NFKC, so scraped no-break / narrow spaces ("EECS\u00a0348") read as plain spaces.

    The KU catalog data is full of U+00A0 between subject and number while the
    entity_check regexes (and Claude's answers) use a normal space, so without this
    a correctly retrieved course scored 0 on precision@5, recall@5 and MRR.
    """
    return unicodedata.normalize("NFKC", text)


def result_matches(result: Any, pattern: str) -> bool:
    """Does one retrieved result contain the expected entity? Same regex flags as eval_entity_precision."""
    return bool(pattern) and re.search(pattern, _normalize(_flatten_text(result)), re.IGNORECASE) is not None


def retrieval_scores(results: Sequence[Any], pattern: str, k: int = TOP_K) -> Dict[str, Optional[float]]:
    """precision@k, recall@k (= hit@k with one gold entity) and reciprocal rank."""
    if not pattern:
        return {"precision": None, "recall": None, "mrr": None}
    matches = [result_matches(r, pattern) for r in results]
    top = matches[:k]
    first = next((i for i, m in enumerate(matches, start=1) if m), None)
    return {
        "precision": (sum(top) / len(top)) if top else 0.0,
        "recall": 1.0 if any(top) else 0.0,
        "mrr": (1.0 / first) if first else 0.0,
    }


# ── Evaluators ────────────────────────────────────────────────────────────────
# Signature (inputs, outputs, reference_outputs) is what langsmith passes by name.

def entity_precision(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    from app.scripts import eval_rag
    r = eval_rag.eval_entity_precision(outputs.get("answer", "") or "", reference_outputs.get("entity_check", ""))
    return {"key": "entity_precision", "score": r.get("score"), "comment": r.get("explanation", "")}


def retrieval_metrics(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    pattern = reference_outputs.get("entity_check", "")
    results = outputs.get("results") or []
    s = retrieval_scores(results, pattern)
    note = f"{len(results)} results, pattern {pattern!r}"
    return {"results": [
        {"key": RETRIEVAL_KEYS[0], "score": s["precision"], "comment": note},
        {"key": RETRIEVAL_KEYS[1], "score": s["recall"], "comment": note},
        {"key": RETRIEVAL_KEYS[2], "score": s["mrr"], "comment": note},
    ]}


def _judge_call(key: str, question: str, outputs: dict, reference: dict) -> Dict[str, Any]:
    # Looked up at call time so the functions in eval_rag stay the single source.
    from app.scripts import eval_rag
    context = outputs.get("context", "") or ""
    answer = outputs.get("answer", "") or ""
    if key == "retrieval_relevance":
        return eval_rag.eval_retrieval_relevance(question, context)
    if key == "groundedness":
        return eval_rag.eval_groundedness(question, context, answer)
    if key == "correctness":
        return eval_rag.eval_correctness(question, answer, reference.get("ground_truth", ""))
    if key == "response_relevance":
        return eval_rag.eval_response_relevance(question, answer)
    raise KeyError(key)


def _make_judge(key: str) -> Callable[[dict, dict, dict], dict]:
    def judge(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        try:
            r = _judge_call(key, inputs.get("question", ""), outputs, reference_outputs)
            score = r.get("score")
            score = None if score is None else float(score)
            return {"key": key, "score": score, "comment": str(r.get("explanation", ""))}
        except Exception as e:  # a judge failure shouldn't sink the whole experiment
            return {"key": key, "score": None, "comment": f"judge error: {type(e).__name__}: {e}"}

    judge.__name__ = key
    judge.__qualname__ = key
    return judge


def build_evaluators(judges: bool = True) -> List[Callable[..., dict]]:
    evaluators: List[Callable[..., dict]] = [entity_precision, retrieval_metrics]
    if judges:
        evaluators.extend(_make_judge(k) for k in JUDGE_KEYS)
    return evaluators


# ── Targets ───────────────────────────────────────────────────────────────────

def _clean_results(results: Optional[Iterable[Any]]) -> List[Any]:
    """Drop embedding vectors and cap the list so traces stay small."""
    cleaned = []
    for r in list(results or [])[:MAX_TRACED_RESULTS]:
        if isinstance(r, Mapping):
            r = {k: v for k, v in r.items() if "embedding" not in str(k).lower()}
        cleaned.append(r)
    return cleaned


def _legacy_ask(question: str) -> Dict[str, Any]:
    from app.graph.deps import get_router
    from app.scripts import eval_rag

    route = get_router().route(question)
    context = route.get("context", "") or ""
    return {
        "answer": eval_rag._generate_answer(question, context),
        "context": context,
        "source": route.get("source", "unknown"),
        "results": route.get("results", []) or [],
        "response_kind": "rag",
        "sub_queries": [question],
    }


def _graph_ask(variant: str) -> Callable[[str], Mapping[str, Any]]:
    def ask(question: str) -> Mapping[str, Any]:
        from app.graph import graph
        return graph.ask(question, variant=variant)
    return ask


def resolve_target(target: str) -> Callable[[dict], dict]:
    """Target name → the function langsmith's evaluate() calls with each example's inputs."""
    variant = _parse_target(target)
    ask = _legacy_ask if variant is None else _graph_ask(variant)

    def run(inputs: dict) -> dict:
        out = dict(ask(inputs["question"]))
        out["results"] = _clean_results(out.get("results"))
        return out

    run.__name__ = "babyjay_" + target.replace(":", "_")
    return run


def check_target_ready(target: str) -> None:
    """Raise RuntimeError when the code a target runs hasn't been merged yet (still a stub)."""
    variant = _parse_target(target)
    if variant is None:
        return
    try:
        if variant == "agentic":
            from app.graph.agentic import build_agentic_graph
            from app.structured import store
            store.connect().close()   # builds data/structured/babyjay.db if it is missing
            build_agentic_graph()
        elif variant == "react":
            from app.graph.agent import build_react_agent
            build_react_agent()
        else:
            from app.graph.deps import default_deps
            from app.graph.graph import build_graph
            build_graph(default_deps(variant))
    except (NotImplementedError, FileNotFoundError) as e:
        raise RuntimeError(f"{target} is not ready: {e}") from e


def warm_up(target: str) -> None:
    """Build everything the target loads lazily, once, on the calling thread.

    evaluate() runs the target on max_concurrency worker threads. Left cold, all
    of them hit the first example together and race to build the QueryRouter,
    ChromaDB, the OpenAI-backed live-intent detector and the cross-encoder
    reranker (first import of torch + transformers). That race deadlocked the
    run after its first example. Doing it here, before any worker starts, means
    the workers only ever see finished objects. Failures are reported and left
    for the per-example runs to surface, as before.
    """
    variant = _parse_target(target)
    steps: List[Tuple[str, Callable[[], Any]]] = []

    def router() -> None:
        from app.graph.deps import get_router
        get_router().vector_retriever

    def reranker() -> None:
        from app.rag.router import _get_reranker
        _get_reranker()

    steps += [("router", router), ("reranker", reranker)]
    if variant is not None:
        def rlhf() -> None:
            from app.graph.chains import _rlhf_optimizer
            _rlhf_optimizer()

        def live_intent() -> None:
            if config.live_lookup_enabled():
                from app.tools.intent_detector import get_live_course_detector
                get_live_course_detector()

        def compiled() -> None:
            if variant == "react":
                from app.graph.agent import _default_agent
                _default_agent()
            elif variant == "agentic":
                from app.graph.agentic import _default_graph
                from app.structured import store
                store.connect().close()
                _default_graph()
            else:
                from app.graph.graph import _graph_for
                _graph_for(variant)

        steps += [("rlhf optimizer", rlhf), ("live intent detector", live_intent), (target, compiled)]

    for name, step in steps:
        try:
            step()
        except Exception as e:
            print(f"  warm-up: {name} failed ({type(e).__name__}: {e})", file=sys.stderr)


def _enable_stack_dumps() -> None:
    """`kill -USR1 <pid>` prints every thread's stack, for when a run stops moving."""
    if hasattr(signal, "SIGUSR1"):
        try:
            faulthandler.register(signal.SIGUSR1, all_threads=True)
        except Exception:
            pass  # not on the main thread, or stderr has no file descriptor (pytest capture)


# ── Experiments ───────────────────────────────────────────────────────────────

def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=_REPO_ROOT, capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def experiment_metadata(target: str, judges: bool = True, dataset: Optional[str] = None) -> Dict[str, Any]:
    from app.scripts import eval_rag

    variant = _parse_target(target)
    meta: Dict[str, Any] = {
        "target": target,
        "variant": variant or "legacy",
        "dataset": dataset or config.DATASET_NAME,
        "git_sha": _git_sha(),
        "top_k": TOP_K,
        "judges": judges,
        "judge_model": eval_rag.JUDGE_MODEL,
        "groundedness_context": eval_rag.GROUNDEDNESS_CONTEXT,
    }
    if variant is None:
        meta["answer_model"] = eval_rag.CHAT_MODEL
    else:
        meta["answer_model"] = config.ANSWER_MODEL
        meta["fast_model"] = config.FAST_MODEL
        if variant == "agentic":
            meta["selector_model"] = config.SELECTOR_MODEL
    return meta


def enable_tracing() -> bool:
    """Turn on LangSmith tracing for LangChain / LangGraph runs when a key is set."""
    if not config.langsmith_enabled():
        return False
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGSMITH_PROJECT", config.langsmith_project())
    return True


def run_experiment(
    target: str,
    prefix: Optional[str] = None,
    max_concurrency: int = 4,
    judges: bool = True,
    dataset: Optional[str] = None,
    client: Any = None,
):
    """Run one target over the dataset with all evaluators; return the ExperimentResults."""
    fn = resolve_target(target)
    client = _get_client(client)
    data = dataset or config.DATASET_NAME
    experiment_prefix = "-".join(p for p in (prefix, "babyjay", target.replace(":", "-")) if p)
    return client.evaluate(
        fn,
        data=data,
        evaluators=build_evaluators(judges),
        experiment_prefix=experiment_prefix,
        description=f"BabyJay {target} on {data}",
        metadata=experiment_metadata(target, judges, data),
        max_concurrency=max_concurrency,
    )


def _field(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)


def aggregate(results: Iterable[Any]) -> Dict[str, Any]:
    """Mean score per feedback key over an experiment's rows, plus run and error counts."""
    scores: Dict[str, List[float]] = {}
    runs = errors = 0
    for row in results:
        runs += 1
        run = _field(row, "run")
        if run is not None and _field(run, "error"):
            errors += 1
        evals = _field(row, "evaluation_results") or {}
        for r in _field(evals, "results") or []:
            key, score = _field(r, "key"), _field(r, "score")
            if key is not None and score is not None:
                scores.setdefault(key, []).append(float(score))
    means = {k: sum(v) / len(v) for k, v in scores.items()}
    return {"means": means, "counts": {k: len(v) for k, v in scores.items()}, "runs": runs, "errors": errors}


def summary_table(rows: Mapping[str, Mapping[str, Optional[float]]]) -> str:
    """{target: {metric: mean}} → markdown table, one row per target."""
    keys = [k for k in METRIC_KEYS if any(k in m for m in rows.values())]
    lines = ["| Target | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for target, means in rows.items():
        cells = ["–" if means.get(k) is None else f"{means[k]:.2f}" for k in keys]
        lines.append(f"| {target} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _start(project: Any) -> _dt.datetime:
    t = _field(project, "start_time")
    if t is None:
        return _dt.datetime.min.replace(tzinfo=_dt.timezone.utc)
    return t if t.tzinfo else t.replace(tzinfo=_dt.timezone.utc)


def latest_experiments(client: Any = None, dataset: Optional[str] = None) -> Dict[str, Dict[str, Optional[float]]]:
    """Newest experiment per target on the dataset, with its average feedback scores."""
    client = _get_client(client)
    latest: Dict[str, Any] = {}
    for project in client.list_projects(reference_dataset_name=dataset or config.DATASET_NAME, include_stats=True):
        meta = (_field(project, "extra") or {}).get("metadata") or {}
        target = meta.get("target")
        if target and (target not in latest or _start(project) > _start(latest[target])):
            latest[target] = project
    order = {t: i for i, t in enumerate(all_targets())}
    rows: Dict[str, Dict[str, Optional[float]]] = {}
    for target in sorted(latest, key=lambda t: (order.get(t, len(order)), t)):
        stats = _field(latest[target], "feedback_stats") or {}
        rows[target] = {k: (stats[k] or {}).get("avg") for k in METRIC_KEYS if k in stats}
    return rows


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m app.evals.langsmith_eval",
        description="LangSmith dataset, evaluators and experiments for BabyJay.",
    )
    p.add_argument("--upload", action="store_true", help="create or sync the LangSmith dataset first")
    p.add_argument("--target", action="append", default=[], help=f"one of {', '.join(all_targets())}; repeatable")
    p.add_argument("--all-variants", action="store_true", help="legacy plus every graph prompt variant")
    p.add_argument("--summary", action="store_true", help="print the latest experiment per target")
    p.add_argument("--prefix", default=None, help="extra experiment name prefix")
    p.add_argument("--qa-set", choices=sorted(QA_SETS), default="rag46",
                   help="which QA pairs to upload and run: rag46 (eval_rag.QA_PAIRS), heldout "
                        "(app/evals/heldout.py) or ci (config.CI_QA_IDS, the per-PR smoke eval)")
    p.add_argument("--dataset", default=None, help="dataset name (default: the --qa-set's own dataset)")
    p.add_argument("--max-concurrency", type=int, default=4)
    p.add_argument("--skip-judges", action="store_true", help="only entity and retrieval metrics, no LLM judge calls")
    p.add_argument(
        "--min-entity-precision", type=float, default=config.MIN_ENTITY_PRECISION,
        help="exit 1 below this mean entity precision; 0 turns the gate off",
    )
    return p


def main(argv: Optional[List[str]] = None, client: Any = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    targets = all_targets() if args.all_variants else []
    for t in args.target:
        try:
            _parse_target(t)
        except ValueError as e:
            parser.error(str(e))
        if t not in targets:
            targets.append(t)
    if not (args.upload or targets or args.summary):
        parser.print_help()
        return 2

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    if client is None and not config.langsmith_enabled():
        print("LANGSMITH_API_KEY is not set (put it in your environment or .env).", file=sys.stderr)
        return 2
    enable_tracing()
    _enable_stack_dumps()
    client = _get_client(client)

    default_name, load_pairs, description = QA_SETS[args.qa_set]
    args.dataset = args.dataset or default_name
    if args.upload:
        upload_dataset(args.dataset, client=client, qa_pairs=load_pairs(), description=description)

    exit_code = 0
    rows: Dict[str, Dict[str, Optional[float]]] = {}
    for target in targets:
        try:
            check_target_ready(target)
        except RuntimeError as e:
            print(f"Skipping {target}: {e}", file=sys.stderr)
            exit_code = 1
            continue
        print(f"\n=== {target} ===")
        warm_up(target)
        results = run_experiment(
            target,
            prefix=args.prefix,
            max_concurrency=args.max_concurrency,
            judges=not args.skip_judges,
            dataset=args.dataset,
            client=client,
        )
        agg = aggregate(results)
        rows[target] = agg["means"]
        name = getattr(results, "experiment_name", None) or target
        print(f"{name}: {agg['runs']} runs, {agg['errors']} errors")
        ep = agg["means"].get("entity_precision")
        if args.min_entity_precision > 0 and (ep is None or ep < args.min_entity_precision):
            shown = "n/a" if ep is None else f"{ep:.2f}"
            print(f"  {target}: entity precision {shown} is below {args.min_entity_precision:.2f}", file=sys.stderr)
            exit_code = 1

    if rows:
        print("\n" + summary_table(rows))
    if args.summary:
        print(f"\nLatest experiments on {args.dataset or config.DATASET_NAME}:\n")
        print(summary_table(latest_experiments(client, args.dataset)))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
