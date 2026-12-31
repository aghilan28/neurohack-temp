"""Phase 4 unit tests for preprocessing policy and unit conversion (synthetic data)."""

from __future__ import annotations

import numpy as np
import pytest

from emolab.config import load_config
from emolab.contracts import DatasetIdentity, EEGDataset, Field, RepresentationType
from emolab.prep import (
    OperationDisposition,
    PreprocessingProfile,
    UnitConversionError,
    convert_units,
    plan_preprocessing,
)


def _ident() -> DatasetIdentity:
    return DatasetIdentity(dataset_id="synth_p4", dataset_version="v1")


def test_policy_for_three_representations():
    # Pre-extracted features -> raw ops NOT_APPLICABLE
    feat_ds = EEGDataset(
        identity=_ident(),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=np.ones((4, 3), dtype=np.float64),
        axes=("samples", "features"),
        feature_names=("f1", "f2", "f3"),
    )
    cfg = load_config(overrides={"preprocessing": {"band_hz": [1.0, 40.0]}})
    plan_feat = plan_preprocessing(feat_ds, cfg, profile=PreprocessingProfile.P1_STANDARD_CONFIGURED)
    assert plan_feat.can_execute is True
    by_op = {o.operation: o.disposition for o in plan_feat.operations}
    assert by_op["bandpass"] == OperationDisposition.NOT_APPLICABLE
    assert by_op["resample"] == OperationDisposition.NOT_APPLICABLE

    # Continuous EEG without known sfreq -> bandpass blocked
    cont_no_sf = EEGDataset(
        identity=_ident(),
        representation_type=RepresentationType.CONTINUOUS_EEG,
        data=np.ones((2, 128), dtype=np.float64),
        axes=("channels", "time"),
        sampling_frequency=Field.unknown("missing"),
    )
    plan_bad = plan_preprocessing(cont_no_sf, cfg)
    assert plan_bad.can_execute is False


def test_explicit_unit_conversion_and_unknown_rejection():
    arr = np.ones((2, 10), dtype=np.float64) * 1e-6  # 1 uV in Volts
    res = convert_units(arr, Field.known("V"), "uV")
    assert res.converted is True
    assert res.scale_factor == pytest.approx(1e6)
    assert np.allclose(res.data, 1.0)

    with pytest.raises(UnitConversionError):
        convert_units(arr, Field.unknown("no unit"), "uV")
