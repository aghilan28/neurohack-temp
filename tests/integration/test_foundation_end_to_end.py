"""Work Package K: End-to-end foundation readiness smoke tests."""

from __future__ import annotations

import numpy as np

from emolab.config import get_settings, configure_logging
from foundation.datasets.splits import patient_disjoint_split
from foundation.eeg_ingestion.ingestion import load_eeg
from foundation.evaluation.metrics import compute_metrics
from foundation.provenance.provenance import hash_obj, write_json, read_json
from foundation.signal_processing.filtering.filters import FilteringEngine
from foundation.signal_processing.preprocessing.loader import load_raw_signal
from foundation.signal_processing.preprocessing.pipeline import ProcessingPipeline


def test_end_to_end_foundation_smoke(eeg_fixture_paths, synthetic_multi_subject_metadata, tmp_path):
    settings = get_settings()
    logger = configure_logging(settings.log_level)
    logger.info("Running Phase 4 end-to-end foundation readiness smoke test")

    # 1. Ingest real deterministic EDF fixture
    edf_path = str(eeg_fixture_paths["valid.edf"])
    parsed = load_eeg(edf_path)
    assert parsed.parse_ok is True

    # 2. Load raw signal and run filtering + preprocessing pipeline
    raw_data, sfreq, ch_names = load_raw_signal(edf_path, "EDF")
    bp_data, _ = FilteringEngine().bandpass(raw_data, sfreq, 1.0, 40.0)
    clean_data, steps, _, _, _ = ProcessingPipeline().run(
        bp_data, sfreq, ch_names, (), powerline_hz=settings.default_powerline_hz, band=(0.5, 40.0)
    )
    assert clean_data.shape == raw_data.shape
    assert np.isfinite(clean_data).all()
    assert len(steps) == 2

    # 3. Group-disjoint split on synthetic metadata
    sids = synthetic_multi_subject_metadata["sample_ids"]
    pids = synthetic_multi_subject_metadata["patient_ids"]
    sp = patient_disjoint_split(sids, pids, seed=42)
    assert sp.patient_disjoint is True

    # 4. Deterministic metrics
    probs = np.array([[0.85, 0.15], [0.10, 0.90]], dtype=np.float64)
    overall, _ = compute_metrics(probs, np.array([0, 1]), ("neg", "pos"))
    assert overall["accuracy"] == 1.0

    # 5. Deterministic provenance round-trip
    summary = {"run_hash": hash_obj({"sfreq": sfreq, "steps": [s.output_fingerprint for s in steps]}), "acc": overall["accuracy"]}
    out_file = tmp_path / "smoke_provenance.json"
    sha = write_json(str(out_file), summary)
    assert len(sha) == 64
    assert read_json(str(out_file)) == summary
