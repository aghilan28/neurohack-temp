"""Phase 3 unit tests for dataset discovery and format detection."""

from __future__ import annotations

import pytest

from emolab.ingest import (
    DatasetDiscoveryError,
    FileCategory,
    detect_file_format,
    discover_dataset,
)


def test_discover_single_and_nested_directory(eeg_fixture_paths, tmp_path):
    # Single file
    res_single = discover_dataset(eeg_fixture_paths["valid.edf"])
    assert res_single.is_single_file is True
    assert res_single.total_files == 1
    assert res_single.files[0].category == FileCategory.SIGNAL

    # Nested directory with duplicate filenames
    sub1 = tmp_path / "sub01"
    sub2 = tmp_path / "sub02"
    sub1.mkdir()
    sub2.mkdir()
    (sub1 / "data.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (sub2 / "data.csv").write_text("a,b\n3,4\n", encoding="utf-8")
    (tmp_path / "notes.xyz").write_text("unsupported", encoding="utf-8")

    res_dir = discover_dataset(tmp_path)
    assert res_dir.is_single_file is False
    assert res_dir.total_files == 3
    assert "data.csv" in res_dir.duplicate_filenames
    assert any(f.category == FileCategory.UNSUPPORTED for f in res_dir.files)


def test_discover_missing_or_empty_directory_raises(tmp_path):
    with pytest.raises(DatasetDiscoveryError):
        discover_dataset(tmp_path / "does_not_exist")

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(DatasetDiscoveryError):
        discover_dataset(empty_dir)


def test_format_detection_signatures_and_misleading_extension(eeg_fixture_paths, tmp_path):
    det_edf = detect_file_format(eeg_fixture_paths["valid.edf"])
    assert det_edf.detected_format == "EDF"
    assert det_edf.confidence == "confirmed"

    # Misleading extension: copy valid.edf to .csv
    fake_csv = tmp_path / "misleading.csv"
    fake_csv.write_bytes(eeg_fixture_paths["valid.edf"].read_bytes())
    det_fake = detect_file_format(fake_csv)
    assert det_fake.detected_format == "EDF"

    det_unsup = detect_file_format(eeg_fixture_paths["unsupported.eeg"])
    assert det_unsup.detected_format is None
    assert det_unsup.confidence == "unsupported"
