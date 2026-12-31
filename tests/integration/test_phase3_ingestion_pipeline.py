"""Phase 3 integration tests for end-to-end IngestionService across all 3 representations."""

from __future__ import annotations

import numpy as np
import pytest

from emolab.config import load_config
from emolab.contracts import RepresentationType
from emolab.ingest import (
    AmbiguousRepresentationError,
    IngestionService,
    SemanticMapping,
)


def test_ingestion_service_all_three_representations(eeg_fixture_paths, tmp_path):
    svc = IngestionService()

    # 1. Continuous EEG (EDF fixture)
    res_cont = svc.ingest(eeg_fixture_paths["valid.edf"])
    assert res_cont.validation.valid is True
    assert res_cont.dataset.representation_type == RepresentationType.CONTINUOUS_EEG
    assert res_cont.dataset.sampling_frequency.value == 256.0
    assert res_cont.provenance is not None

    # 2. Epoched EEG (3D NPZ)
    npz_p = tmp_path / "epoched.npz"
    np.savez(npz_p, eeg=np.ones((4, 3, 64), dtype=np.float64))
    cfg_ep = load_config(overrides={"dataset": {"representation": "epoched_eeg"}})
    map_ep = SemanticMapping(
        array_key="eeg",
        sampling_frequency_hz=128.0,
        units="uV",
        channel_labels=("Fp1", "Fp2", "Cz"),
    )
    res_ep = svc.ingest(npz_p, config=cfg_ep, mapping=map_ep)
    assert res_ep.validation.valid is True
    assert res_ep.dataset.representation_type == RepresentationType.EPOCHED_EEG
    assert res_ep.dataset.data.shape == (4, 3, 64)

    # 3. Pre-extracted features (CSV)
    csv_p = tmp_path / "feats.csv"
    csv_p.write_text("subj,f1,f2,target\nS1,0.1,0.2,neg\nS2,0.3,0.4,pos\n", encoding="utf-8")
    cfg_feat = load_config(overrides={"dataset": {"representation": "pre_extracted_features"}})
    map_feat = SemanticMapping(
        subject_field="subj",
        feature_columns=("f1", "f2"),
        label_field="target",
        label_mapping={"neg": 0, "pos": 1},
        class_names=("neg", "pos"),
    )
    res_feat = svc.ingest(csv_p, config=cfg_feat, mapping=map_feat)
    assert res_feat.validation.valid is True
    assert res_feat.dataset.representation_type == RepresentationType.PRE_EXTRACTED_FEATURES

    # Ambiguous 2D NPY without declaration must fail clearly
    npy_p = tmp_path / "amb2d.npy"
    np.save(npy_p, np.zeros((5, 4), dtype=np.float64), allow_pickle=False)
    with pytest.raises(AmbiguousRepresentationError):
        svc.ingest(npy_p)
