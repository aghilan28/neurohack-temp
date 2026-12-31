"""Shared pytest configuration and deterministic SYNTHETIC EEG fixtures.

All synthetic fixtures in this file are strictly for Phase 4 infrastructure and
foundation verification. They must NEVER be presented as real emotion-classification
performance data.
"""

from __future__ import annotations

import pathlib
import numpy as np
import pytest

from emolab._compat import install_foundation_shims

install_foundation_shims()

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
EEG_FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "eeg"


@pytest.fixture(scope="session")
def eeg_fixture_paths() -> dict[str, pathlib.Path]:
    """Paths to the real deterministic EEG container fixtures under tests/fixtures/eeg/."""
    names = [
        "valid.edf",
        "valid_edf_plus.edf",
        "valid.bdf",
        "valid_bdf_plus.bdf",
        "valid_raw.fif",
        "valid.set",
        "corrupted.edf",
        "corrupted.bdf",
        "unsupported.eeg",
    ]
    return {name: EEG_FIXTURE_DIR / name for name in names}


@pytest.fixture
def synthetic_eeg_signal() -> tuple[np.ndarray, float, tuple[str, ...]]:
    """SYNTHETIC multi-channel EEG signal (4 channels, 256 Hz, 4 seconds).

    Contains 10 Hz alpha + 50 Hz powerline + 60 Hz powerline components.
    """
    sfreq = 256.0
    n_samples = int(sfreq * 4)
    t = np.arange(n_samples, dtype=np.float64) / sfreq
    channels = ("Fp1", "Fp2", "F3", "F4")
    rng = np.random.default_rng(42)
    base = (
        20e-6 * np.sin(2 * np.pi * 10.0 * t)
        + 10e-6 * np.sin(2 * np.pi * 50.0 * t)
        + 10e-6 * np.sin(2 * np.pi * 60.0 * t)
    )
    data = np.vstack([base + 1e-6 * rng.standard_normal(n_samples) for _ in channels])
    return np.ascontiguousarray(data, dtype=np.float64), sfreq, channels


@pytest.fixture(params=[128.0, 256.0, 500.0])
def synthetic_multi_sfreq_signal(request) -> tuple[np.ndarray, float, tuple[str, ...]]:
    """SYNTHETIC EEG signal parametrized across multiple sampling frequencies."""
    sfreq = float(request.param)
    n_samples = int(sfreq * 2)
    t = np.arange(n_samples, dtype=np.float64) / sfreq
    channels = ("F3", "F4", "C3", "C4", "P3", "P4")
    data = np.vstack([np.sin(2 * np.pi * (8.0 + i) * t) for i in range(len(channels))])
    return np.ascontiguousarray(data, dtype=np.float64), sfreq, channels


@pytest.fixture
def synthetic_short_signal() -> tuple[np.ndarray, float, tuple[str, ...]]:
    """SYNTHETIC very short EEG signal (2 channels, 12 samples at 256 Hz)."""
    rng = np.random.default_rng(7)
    data = rng.standard_normal((2, 12)).astype(np.float64)
    return data, 256.0, ("Fp1", "Fp2")


@pytest.fixture
def synthetic_invalid_signal() -> tuple[np.ndarray, float, tuple[str, ...]]:
    """SYNTHETIC EEG signal containing NaN and Inf values."""
    rng = np.random.default_rng(99)
    data = rng.standard_normal((3, 512)).astype(np.float64)
    data[0, 10] = np.nan
    data[1, 20] = np.inf
    data[2, 30] = -np.inf
    return data, 256.0, ("Fp1", "Fp2", "Cz")


@pytest.fixture
def synthetic_multi_subject_metadata() -> dict:
    """SYNTHETIC multi-subject, multi-session, multi-trial metadata (non-real)."""
    sample_ids = []
    patient_ids = []
    sessions = []
    trials = []
    labels = []
    for subj_idx in range(1, 7):
        pid = f"SYNTH_S{subj_idx:02d}"
        for sess in ("ses1", "ses2"):
            for trial in range(1, 4):
                sample_ids.append(f"{pid}_{sess}_t{trial}")
                patient_ids.append(pid)
                sessions.append(sess)
                trials.append(trial)
                labels.append((subj_idx + trial) % 3)
    return {
        "sample_ids": tuple(sample_ids),
        "patient_ids": tuple(patient_ids),
        "sessions": tuple(sessions),
        "trials": tuple(trials),
        "labels": np.array(labels, dtype=int),
        "is_synthetic": True,
    }


@pytest.fixture
def synthetic_imbalanced_predictions() -> dict:
    """SYNTHETIC imbalanced 3-class predictions for metric verification."""
    # 10 samples: 7 of class 0, 2 of class 1, 1 of class 2
    y_true = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 2], dtype=int)
    probs = np.array([
        [0.9, 0.05, 0.05],
        [0.8, 0.1, 0.1],
        [0.7, 0.2, 0.1],
        [0.85, 0.1, 0.05],
        [0.4, 0.5, 0.1],  # misclassified as 1
        [0.95, 0.03, 0.02],
        [0.6, 0.2, 0.2],
        [0.2, 0.7, 0.1],
        [0.6, 0.3, 0.1],  # misclassified as 0
        [0.1, 0.2, 0.7],
    ], dtype=np.float64)
    return {"y_true": y_true, "probs": probs, "class_names": ("low", "mid", "high")}


@pytest.fixture
def synthetic_inconsistent_channels_dataset() -> list[dict]:
    """SYNTHETIC recordings with inconsistent channel sets and missing metadata."""
    rng = np.random.default_rng(123)
    return [
        {"subject": "SYNTH_A", "sfreq": 256.0, "channels": ("Fp1", "Fp2", "Cz"), "data": rng.standard_normal((3, 256))},
        {"subject": None, "sfreq": 128.0, "channels": ("Fp1", "Cz", "O1", "O2"), "data": rng.standard_normal((4, 128))},
    ]
