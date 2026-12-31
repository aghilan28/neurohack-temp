"""Phase 5 integration tests: Phase 3 -> Phase 4 -> Phase 5 across all 3 paths."""

from __future__ import annotations

from emolab.config import load_config
from emolab.contracts import RepresentationType
from emolab.features import FeatureEngine, FeatureValidationStatus
from emolab.ingest import IngestionService
from emolab.prep import PreprocessingEngine, WindowingConfig


def test_end_to_end_ingest_prep_features(eeg_fixture_paths, tmp_path):
    # Path A/B/C from real EDF fixture
    ing = IngestionService().ingest(eeg_fixture_paths["valid.edf"])
    cfg = load_config(overrides={
        "signal": {"sfreq_hz": 256.0, "powerline_hz": 50.0},
        "preprocessing": {"band_hz": [1.0, 40.0], "qc_enabled": True},
    })
    prep_res = PreprocessingEngine().run(
        ing.dataset,
        cfg,
        window_cfg=WindowingConfig(window_sec=0.5, overlap=0.0),
    )
    fe = FeatureEngine()

    # Path A: Tabular features
    feat_ds, val_res = fe.extract_tabular(prep_res.dataset, config=cfg)
    assert feat_ds.representation_type == RepresentationType.PRE_EXTRACTED_FEATURES
    assert val_res.usable is True
    assert feat_ds.provenance is not None

    # Path B: Covariance/SPD
    cov_res = fe.extract_covariance(prep_res.dataset)
    assert cov_res.valid is True
    assert cov_res.matrices.shape[0] == prep_res.dataset.data.shape[0]

    # Path C: Raw EEG Tensor
    ten_res = fe.prepare_tensor(prep_res.dataset)
    assert ten_res.tensor.shape == prep_res.dataset.data.shape

    # Pre-extracted features pass through without raw extraction
    csv_p = tmp_path / "pre.csv"
    csv_p.write_text("f1,f2\n0.1,0.2\n0.3,0.4\n", encoding="utf-8")
    ing_pre = IngestionService().ingest(
        csv_p,
        config=load_config(overrides={"dataset": {"representation": "pre_extracted_features"}}),
    )
    out_pre, val_pre = fe.extract_tabular(ing_pre.dataset)
    assert out_pre is ing_pre.dataset
    assert val_pre.status == FeatureValidationStatus.PASS
