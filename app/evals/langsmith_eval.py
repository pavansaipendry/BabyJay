"""
LangSmith dataset, evaluators and experiments for BabyJay.     (langsmith piece)

Dataset
-------
DATASET_NAME (app.graph.config), one example per QA pair in
app/scripts/eval_rag.py QA_PAIRS (46 today; read from there, never copied):
    inputs   {"question"}
    outputs  {"ground_truth", "entity_check"}
    metadata {"id", "difficulty", "domain", "notes"}
Upload is idempotent: examples are keyed by QA id.

Targets (each one is its own experiment on the same dataset, compared side by side)
-------
"legacy"            app.scripts.eval_rag.ask_babyjay()   (the current router pipeline)
"graph:<variant>"   app.graph.graph.ask(variant=...) for each of config.PROMPT_VARIANTS
                    (baseline, few_shot, cot, few_shot_cot, react)
All return answer, context, source, results. Experiment metadata records the
target, variant, model ids and git sha.

Evaluators (one feedback key each)
----------
entity_precision     regex entity_check found in the answer (0/1)
retrieval_hit@5      any of the top 5 retrieved results matches entity_check
retrieval_precision@5  share of the top 5 results that match entity_check
retrieval_mrr        1 / rank of the first matching result
retrieval_relevance, groundedness, correctness, response_relevance
                     the existing LLM-as-judge functions in eval_rag.py, unchanged

CLI
---
python -m app.evals.langsmith_eval --upload
python -m app.evals.langsmith_eval --target graph:baseline [--prefix NAME] [--min-entity-precision 0.93]
python -m app.evals.langsmith_eval --target legacy
python -m app.evals.langsmith_eval --all-variants      # legacy + every graph variant
python -m app.evals.langsmith_eval --summary           # markdown table of the latest experiments
Exits non-zero when entity precision is below the threshold (CI gate).
Needs LANGSMITH_API_KEY, ANTHROPIC_API_KEY, OPENAI_API_KEY and the data/ folder.
"""

_TODO = "implemented on the langsmith branch"


def upload_dataset(name: str | None = None) -> str:
    """Create or update the dataset; return its id."""
    raise NotImplementedError(_TODO)


def run_experiment(target: str, prefix: str | None = None, max_concurrency: int = 4):
    """Run one target over the dataset with all evaluators; return the ExperimentResults."""
    raise NotImplementedError(_TODO)


def main(argv: list[str] | None = None) -> int:
    raise NotImplementedError(_TODO)


if __name__ == "__main__":
    raise SystemExit(main())
