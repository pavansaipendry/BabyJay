"""The held-out QA set: its own dataset, valid examples, and no overlap with the 46."""

import re

from app.evals import langsmith_eval as le
from app.evals.heldout import HELDOUT_QA_PAIRS
from app.graph import config
from app.scripts.eval_rag import QA_PAIRS
from tests.evals.test_langsmith_eval import FakeEvalClient


def test_heldout_set_shape():
    ids = [q["id"] for q in HELDOUT_QA_PAIRS]
    assert len(ids) == len(set(ids)) == 30
    unanswerable = [q for q in HELDOUT_QA_PAIRS if q["difficulty"] == "unanswerable"]
    assert len(unanswerable) == 4
    # Unanswerable questions have no gold entity: only the judges score them.
    assert all(q["entity_check"] == "" for q in unanswerable)
    assert all(q["entity_check"] for q in HELDOUT_QA_PAIRS if q not in unanswerable)
    assert len(le.build_examples(HELDOUT_QA_PAIRS)) == 30   # every regex compiles


def test_heldout_ids_and_questions_do_not_overlap_the_46():
    assert not {q["id"] for q in HELDOUT_QA_PAIRS} & {q["id"] for q in QA_PAIRS}
    asked = {re.sub(r"\W+", " ", q["question"].lower()).strip() for q in QA_PAIRS}
    assert not any(re.sub(r"\W+", " ", q["question"].lower()).strip() in asked for q in HELDOUT_QA_PAIRS)


def test_qa_set_heldout_uploads_and_runs_on_its_own_dataset(monkeypatch):
    monkeypatch.setattr(le, "check_target_ready", lambda t: None)
    monkeypatch.setattr(le, "warm_up", lambda t: None)
    client = FakeEvalClient(entity_score=1.0)
    assert le.main(["--qa-set", "heldout", "--upload", "--target", "legacy", "--skip-judges"], client=client) == 0
    assert len(client.examples) == 30
    _, kw = client.evaluated[0]
    assert kw["data"] == config.HELDOUT_DATASET_NAME
    assert kw["metadata"]["dataset"] == config.HELDOUT_DATASET_NAME
