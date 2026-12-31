"""Phase 6 unit tests for SplitBoundary, SplitManifest, and Claim-Strength Governance."""

from __future__ import annotations

import pytest

from emolab.splits import (
    ClaimLevel,
    ProtocolID,
    SplitBoundary,
    SplitManifest,
    SplitManifestError,
    derive_permitted_claim,
)


def test_split_boundary_and_manifest_roundtrip():
    b = SplitBoundary(
        experiment_id="exp_1",
        protocol_id="P01",
        fold_id=0,
        train_indices=(0, 1, 2),
        test_indices=(3, 4),
        train_sample_ids=("s0", "s1", "s2"),
        test_sample_ids=("s3", "s4"),
        enforced_disjoint_keys=("subject_id",),
    )
    m = SplitManifest(
        experiment_id="exp_1",
        protocol_id="P01",
        seed=42,
        dataset_id="ds_1",
        dataset_fingerprint="a" * 64,
        config_fingerprint="b" * 64,
        enforced_disjoint_keys=("subject_id",),
        folds=(b,),
    )
    raw = m.to_json()
    loaded = SplitManifest.from_json(
        raw,
        expected_dataset_fingerprint="a" * 64,
        expected_config_fingerprint="b" * 64,
    )
    assert loaded.folds[0].train_indices == (0, 1, 2)

    with pytest.raises(SplitManifestError):
        SplitManifest.from_json(raw, expected_dataset_fingerprint="c" * 64)


def test_claim_strength_governance():
    c_subj = derive_permitted_claim(
        requested_protocol="P01",
        executed_protocol=ProtocolID.P01_LOSO,
        enforced_keys=("subject_id",),
        n_groups=6,
    )
    assert c_subj.claim_level == ClaimLevel.SUBJECT_GENERALIZATION
    assert not c_subj.exploratory_only

    c_sess = derive_permitted_claim(
        requested_protocol="P06",
        executed_protocol=ProtocolID.P06_SESSION_DISJOINT,
        enforced_keys=("subject_id", "session_id"),
        n_groups=4,
    )
    assert c_sess.claim_level == ClaimLevel.WITHIN_SUBJECT_SESSION
    assert "subject_generalization" in c_sess.prohibited_claims

    c_exp = derive_permitted_claim(
        requested_protocol="P10",
        executed_protocol=ProtocolID.P10_EXPLORATORY,
        enforced_keys=(),
        n_groups=1,
    )
    assert c_exp.claim_level == ClaimLevel.EXPLORATORY_ONLY
    assert c_exp.exploratory_only is True
