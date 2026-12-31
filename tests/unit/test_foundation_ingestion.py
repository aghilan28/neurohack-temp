"""Work Package B2: Functional verification of foundation.eeg_ingestion."""

from __future__ import annotations

import pytest

from foundation.eeg_ingestion.ingestion import detect_format, detect_format_from_bytes, load_eeg
from foundation.eeg_ingestion.models.domain import EEGFormat


@pytest.mark.parametrize(
    "filename,expected_fmt",
    [
        ("valid.edf", EEGFormat.EDF),
        ("valid_edf_plus.edf", EEGFormat.EDF_PLUS),
        ("valid.bdf", EEGFormat.BDF),
        ("valid_bdf_plus.bdf", EEGFormat.BDF_PLUS),
        ("valid_raw.fif", EEGFormat.FIF),
        ("valid.set", EEGFormat.SET),
    ],
)
def test_eeg_ingestion_supported_formats(eeg_fixture_paths, filename, expected_fmt):
    path = str(eeg_fixture_paths[filename])
    detected, declared = detect_format(path)
    assert detected == expected_fmt
    assert declared is not None

    parsed = load_eeg(path)
    assert parsed.parse_ok is True
    assert parsed.error is None
    assert parsed.detected_format == expected_fmt
    assert parsed.sampling_frequency > 0
    assert parsed.n_channels > 0
    assert parsed.n_samples > 0
    assert len(parsed.checksum_sha256) == 64


@pytest.mark.parametrize("filename", ["corrupted.edf", "corrupted.bdf", "unsupported.eeg"])
def test_eeg_ingestion_corrupted_and_unsupported_fail_cleanly(eeg_fixture_paths, filename):
    path = str(eeg_fixture_paths[filename])
    parsed = load_eeg(path)
    assert parsed.parse_ok is False
    assert parsed.error is not None and len(parsed.error) > 0


def test_eeg_ingestion_missing_file_and_unknown_bytes(tmp_path):
    missing = str(tmp_path / "does_not_exist.edf")
    parsed = load_eeg(missing)
    assert parsed.parse_ok is False
    assert parsed.error is not None and "unreadable" in parsed.error

    assert detect_format_from_bytes(b"") is None
    assert detect_format_from_bytes(b"col1,col2,col3\n1,2,3\n") is None
