"""Phase 6 unit tests for P01-P10 protocol registry, grouping, and deterministic splits."""

from __future__ import annotations

import numpy as np
import pytest

from emolab.config import load_config
from emolab.contracts import DatasetIdentity, EEGDataset, Field, RepresentationType, SampleRef
from emolab.splits import (
    AdaptiveSplitSelector,
    ProtocolID,
    SplitEligibilityError,
    create_default_protocol_registry,
    resolve_groups,
)


def _make_dataset(n_subj: int = 4, n_sess: int = 2, n_trials: int = 2) -> EEGDataset:
    samples = []
    labels = []
    rng = np.random.default_rng(11)
    idx = 0
    for s in range(n_subj):
        for se in range(n_sess):
            for t in range(n_trials):
                samples.append(SampleRef(
                    sample_id=f"smp_{idx}",
                    subject_id=Field.known(f"S{s}"),
                    session_id=Field.known(f"SES{se}"),
                    trial_id=Field.known(f"T{t}"),  # non-unique globally; composite required!
                    stimulus_id=Field.known(f"STIM{t}"),
                ))
                labels.append(idx % 2)
                idx += 1
    X = rng.standard_normal((len(samples), 3))
    return EEGDataset(
        identity=DatasetIdentity(dataset_id="synth_p6", dataset_version="v1"),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=X,
        axes=("samples", "features"),
        feature_names=("f1", "f2", "f3"),
        samples=tuple(samples),
        labels=np.array(labels, dtype=int),
    )


def test_protocol_registry_preserves_p01_to_p10():
    reg = create_default_protocol_registry()
    assert reg.list_protocols() == tuple(f"P{i:02d}" for i in range(1, 11))
    assert reg.get("P01").name == "LOSO"
    with pytest.raises(SplitEligibilityError):
        reg.get("P99")


def test_composite_grouping_and_deterministic_splits():
    ds = _make_dataset(n_subj=4, n_sess=2, n_trials=2)
    grp_trial = resolve_groups(ds, ("subject_id", "session_id", "trial_id"))
    assert grp_trial.n_unique_groups == 16  # 4 * 2 * 2 distinct composite trials

    sel = AdaptiveSplitSelector()
    p1 = sel.generate_splits(ds, protocol_id=ProtocolID.P01_LOSO)
    p2 = sel.generate_splits(ds, protocol_id=ProtocolID.P01_LOSO)
    assert p1.n_folds == 4
    assert p1.manifest.folds == p2.manifest.folds

    # Mandated P01 on 2-subject dataset must fail (no silent fallback)
    ds_small = _make_dataset(n_subj=2, n_sess=2, n_trials=2)
    cfg = load_config(overrides={"evaluation": {"protocol_id": "P01"}})
    with pytest.raises(SplitEligibilityError):
        sel.generate_splits(ds_small, cfg)
