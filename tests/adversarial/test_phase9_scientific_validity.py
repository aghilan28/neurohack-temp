"""Phase 9 adversarial tests for scientific validity & statistical guardrails."""

from __future__ import annotations

import numpy as np
import pytest

from emolab.eval import (
    FoldEvaluationRecord,
    IncompatibleComparisonError,
    ModelEvaluationBundle,
    compare_models,
    group_bootstrap_ci,
)
from emolab.splits import ClaimLevel, PermittedClaim


def _make_b(proto: str, fp: str) -> ModelEvaluationBundle:
    return ModelEvaluationBundle(
        run_id=f"r_{proto}",
        dataset_id="ds",
        dataset_fingerprint=fp,
        model_id="M",
        model_family="classical",
        representation="tabular",
        protocol_id=proto,
        class_names=("a", "b"),
        permitted_claim=PermittedClaim(
            requested_protocol=proto,
            executed_protocol=proto,
            claim_level=ClaimLevel.EXPLORATORY_ONLY,
            allowed_axes=(),
            prohibited_claims=("subject_generalization",),
            exploratory_only=True,
        ),
        folds=(FoldEvaluationRecord(fold_id=0, sample_ids=("s0", "s1"), group_ids=("G0", "G0"), y_true=np.array([0, 1]), y_pred=np.array([0, 1])),),
    )


def test_incompatible_protocol_and_fingerprint_comparison_rejected():
    b1 = _make_b("P01", "a" * 64)
    b2 = _make_b("P06", "a" * 64)
    with pytest.raises(IncompatibleComparisonError):
        compare_models(b1, b2)

    b3 = _make_b("P01", "b" * 64)
    with pytest.raises(IncompatibleComparisonError):
        compare_models(b1, b3)


def test_insufficient_groups_blocks_bootstrap_ci():
    ci = group_bootstrap_ci(
        np.array([0, 1, 0, 1]),
        np.array([0, 1, 0, 1]),
        ("G0", "G0", "G1", "G1"),  # only 2 groups (< 3)
        lambda a, b: float(np.mean(a == b)),
    )
    assert ci.supported is False
    assert ci.ci_low is None and ci.ci_high is None
