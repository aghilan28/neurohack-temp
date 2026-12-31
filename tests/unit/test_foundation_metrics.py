"""Work Package B5: Functional verification of foundation.evaluation.metrics."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from foundation.evaluation.metrics import compute_metrics, confusion_matrix


def test_metrics_numerical_correctness_against_independent_calculation(synthetic_imbalanced_predictions):
    y_true = synthetic_imbalanced_predictions["y_true"]
    probs = synthetic_imbalanced_predictions["probs"]
    names = synthetic_imbalanced_predictions["class_names"]

    cm = confusion_matrix(y_true, probs.argmax(axis=1), len(names))
    # Expected: class 0 -> 6 TP, 1 FN (pred 1); class 1 -> 1 TP, 1 FN (pred 0); class 2 -> 1 TP
    expected_cm = np.array([[6, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=np.int64)
    assert np.array_equal(cm, expected_cm)

    overall, per_class = compute_metrics(probs, y_true, names)
    assert overall["accuracy"] == pytest.approx(8 / 10, abs=1e-6)
    assert overall["n"] == 10
    assert per_class["low"]["sensitivity"] == pytest.approx(6 / 7, abs=1e-6)
    assert per_class["mid"]["sensitivity"] == pytest.approx(1 / 2, abs=1e-6)
    assert per_class["high"]["sensitivity"] == pytest.approx(1.0, abs=1e-6)

    # Independent AUROC verification via scikit-learn
    for idx, name in enumerate(names):
        expected_auc = roc_auc_score((y_true == idx).astype(int), probs[:, idx])
        assert per_class[name]["auroc"] == pytest.approx(expected_auc, abs=1e-6)


def test_metrics_missing_class_and_tie_handling():
    # Class 2 has 0 samples in y_true -> AUROC must be None, sensitivity 0.0
    y_true = np.array([0, 0, 1, 1], dtype=int)
    # Tied probabilities for class 0 and class 1
    probs = np.array([
        [0.5, 0.5, 0.0],
        [0.5, 0.5, 0.0],
        [0.5, 0.5, 0.0],
        [0.2, 0.8, 0.0],
    ], dtype=np.float64)
    overall, per_class = compute_metrics(probs, y_true, ("c0", "c1", "c2"))
    assert per_class["c2"]["support"] == 0
    assert per_class["c2"]["auroc"] is None
    assert per_class["c0"]["auroc"] is not None
    assert overall["macro_auroc"] is not None
