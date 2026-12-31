"""Phase 9 unit tests for metrics, group bootstrap, permutation test, and model comparison."""

from __future__ import annotations

import numpy as np
import pytest

from emolab.eval import (
    EvaluationEngine,
    FoldEvaluationRecord,
    ModelEvaluationBundle,
    compare_models,
    compute_classification_metrics,
    group_bootstrap_ci,
    grouped_permutation_test,
)
from emolab.splits import ClaimLevel, PermittedClaim


def _bundle(model_id: str, preds: np.ndarray, *, proto: str = "P01") -> ModelEvaluationBundle:
    claim = PermittedClaim(
        requested_protocol=proto,
        executed_protocol=proto,
        claim_level=ClaimLevel.SUBJECT_GENERALIZATION,
        allowed_axes=("subject_id",),
        prohibited_claims=(),
    )
    folds = []
    for f in range(3):
        yt = np.array([0, 1, 0, 1])
        yp = preds[f * 4 : (f + 1) * 4]
        ypr = np.eye(2)[yp] * 0.8 + 0.1
        folds.append(FoldEvaluationRecord(
            fold_id=f,
            sample_ids=tuple(f"s_{f}_{i}" for i in range(4)),
            group_ids=tuple(f"G_{f}" for _ in range(4)),
            y_true=yt,
            y_pred=yp,
            y_proba=ypr,
        ))
    return ModelEvaluationBundle(
        run_id=f"run_{model_id}",
        dataset_id="ds_p9",
        dataset_fingerprint="a" * 64,
        model_id=model_id,
        model_family="classical",
        representation="tabular",
        protocol_id=proto,
        class_names=("neg", "pos"),
        permitted_claim=claim,
        folds=tuple(folds),
    )


def test_metrics_with_and_without_probabilities():
    yt = np.array([0, 0, 1, 1, 0, 1])
    yp = np.array([0, 1, 1, 1, 0, 0])
    ypr = np.array([[0.9, 0.1], [0.4, 0.6], [0.2, 0.8], [0.1, 0.9], [0.8, 0.2], [0.7, 0.3]])
    m = compute_classification_metrics(yt, yp, y_proba=ypr, class_names=("neg", "pos"))
    assert 0.0 <= m.balanced_accuracy <= 1.0
    assert m.auroc is not None and m.auprc is not None

    m_no_p = compute_classification_metrics(yt, yp, y_proba=None, class_names=("neg", "pos"))
    assert m_no_p.auroc is None and m_no_p.log_loss_val is None


def test_group_bootstrap_permutation_and_comparison():
    yt = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    yp = np.array([0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 1, 1])
    gids = tuple(f"S{i // 3}" for i in range(12))

    ci = group_bootstrap_ci(yt, yp, gids, lambda a, b: float(np.mean(a == b)), n_boot=50, seed=42)
    assert ci.supported is True
    assert ci.ci_low is not None and ci.ci_high is not None

    perm = grouped_permutation_test(yt, yp, gids, lambda a, b: float(np.mean(a == b)), n_permutations=30, seed=42)
    assert perm.supported is True
    assert perm.p_value is not None

    b1 = _bundle("M1", np.array([0, 1, 0, 1] * 3))
    b2 = _bundle("M2", np.array([0, 0, 0, 1] * 3))
    cmp = compare_models(b1, b2)
    assert cmp.mean_a > cmp.mean_b

    summary = EvaluationEngine().evaluate_bundle(b1, n_boot=20, n_permutations=10)
    assert summary.pooled_metrics.accuracy == pytest.approx(1.0)
