"""Phase 9 unit tests for InterpretationEngine and ReportGenerator."""

from __future__ import annotations

import json
import numpy as np
import pytest

from emolab.eval import EvaluationEngine, FoldEvaluationRecord, ModelEvaluationBundle
from emolab.interpret import InterpretationEngine
from emolab.models import LogisticRegressionModel
from emolab.report import ReportGenerator
from emolab.splits import ClaimLevel, PermittedClaim


def test_interpretation_and_report_generation(tmp_path):
    X = np.random.default_rng(5).standard_normal((12, 3))
    y = np.array([0, 1] * 6)
    model = LogisticRegressionModel().fit(X, y)

    ie = InterpretationEngine()
    exp = ie.explain_classical(model, ("f1", "f2", "f3"))
    assert exp.causal_claim_permitted is False
    assert exp.importance_type == "predictive_importance"
    assert len(exp.importances) == 3

    exp_perm = ie.explain_permutation(model, X, y, ("f1", "f2", "f3"), lambda a, b: float(np.mean(a == b)), n_repeats=2)
    assert exp_perm.method == "permutation_importance"

    claim = PermittedClaim(
        requested_protocol="P01",
        executed_protocol="P01",
        claim_level=ClaimLevel.SUBJECT_GENERALIZATION,
        allowed_axes=("subject_id",),
        prohibited_claims=(),
    )
    bundle = ModelEvaluationBundle(
        run_id="run_rep",
        dataset_id="ds_rep",
        dataset_fingerprint="a" * 64,
        model_id="L1_LOGREG",
        model_family="classical",
        representation="tabular",
        protocol_id="P01",
        class_names=("neg", "pos"),
        permitted_claim=claim,
        folds=(
            FoldEvaluationRecord(fold_id=0, sample_ids=("s0", "s1", "s2", "s3"), group_ids=("G0", "G0", "G1", "G1"), y_true=y[:4], y_pred=model.predict(X[:4]), y_proba=model.predict_proba(X[:4])),
        ),
    )
    summary = EvaluationEngine().evaluate_bundle(bundle, n_boot=10)
    rg = ReportGenerator()
    run_dir = tmp_path / "run_rep"
    art = rg.write_run_reports(run_dir, summary, explanation=exp)
    assert "manifest.json" in art.files
    assert (run_dir / "evaluation_report.md").exists()
    assert json.loads((run_dir / "evaluation_report.json").read_text(encoding="utf-8"))["model_id"] == "L1_LOGREG"

    # Refuses silent overwrite
    with pytest.raises(FileExistsError):
        rg.write_run_reports(run_dir, summary)
