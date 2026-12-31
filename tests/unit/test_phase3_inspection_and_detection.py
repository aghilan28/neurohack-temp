"""Phase 3 unit tests for DatasetProfile inspection and representation detection."""

from __future__ import annotations

import numpy as np

from emolab.contracts import RepresentationType
from emolab.ingest import (
    InspectionMode,
    RepresentationConfidence,
    create_default_reader_registry,
    detect_representation,
    inspect_dataset,
)


def test_inspect_dataset_profile_and_serialization(tmp_path):
    csv_p = tmp_path / "features.csv"
    csv_p.write_text("participant_id,session,f1,f2,emotion\nP1,1,0.1,0.2,calm\nP2,1,,0.4,happy\n", encoding="utf-8")

    prof_meta = inspect_dataset(tmp_path, mode=InspectionMode.METADATA_ONLY)
    assert prof_meta.file_count == 1
    assert prof_meta.detected_formats == {}

    prof_struct = inspect_dataset(tmp_path, mode=InspectionMode.STRUCTURAL)
    assert prof_struct.detected_formats == {"CSV": 1}
    assert "participant_id" in prof_struct.candidate_subject_fields
    assert "emotion" in prof_struct.candidate_label_fields
    assert prof_struct.missing_value_columns == {"f1": 1}
    assert "pre_extracted_features" in prof_struct.representation_candidates
    assert "Dataset Root:" in prof_struct.to_summary_text()
    assert prof_struct.model_dump()["file_count"] == 1


def test_representation_detection_ambiguous_2d_and_confirmed(eeg_fixture_paths, tmp_path):
    reg = create_default_reader_registry()

    # EDF -> confirmed continuous_eeg
    r_edf, _ = reg.select_for_file(eeg_fixture_paths["valid.edf"])
    det_edf = detect_representation(r_edf.inspect(eeg_fixture_paths["valid.edf"]))
    assert det_edf.confidence == RepresentationConfidence.CONFIRMED
    assert det_edf.representation == RepresentationType.CONTINUOUS_EEG

    # 2D NPY -> ambiguous without declaration
    npy_p = tmp_path / "matrix2d.npy"
    np.save(npy_p, np.zeros((10, 20), dtype=np.float64), allow_pickle=False)
    r_npy, _ = reg.select_for_file(npy_p)
    p_npy = r_npy.read(npy_p)
    det_amb = detect_representation(p_npy)
    assert det_amb.confidence == RepresentationConfidence.AMBIGUOUS
    assert det_amb.requires_confirmation is True

    # With explicit declaration -> confirmed
    det_conf = detect_representation(p_npy, declared_representation=RepresentationType.PRE_EXTRACTED_FEATURES)
    assert det_conf.confidence == RepresentationConfidence.CONFIRMED
    assert det_conf.representation == RepresentationType.PRE_EXTRACTED_FEATURES
