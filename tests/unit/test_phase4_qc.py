"""Phase 4 unit tests for QualityControlEngine (synthetic data)."""

from __future__ import annotations

import numpy as np

from emolab.contracts import ChannelMeta, DatasetIdentity, EEGDataset, Field, RepresentationType
from emolab.prep import QCStatus, QualityControlEngine


def _ident() -> DatasetIdentity:
    return DatasetIdentity(dataset_id="synth_qc", dataset_version="v1")


def test_qc_flat_channel_nonfinite_and_feature_checks():
    arr = np.ones((2, 64), dtype=np.float64)
    arr[1, :] = np.linspace(0, 1, 64)
    ds = EEGDataset(
        identity=_ident(),
        representation_type=RepresentationType.CONTINUOUS_EEG,
        data=arr,
        axes=("channels", "time"),
        sampling_frequency=Field.known(256.0),
        channels=(ChannelMeta(index=0, original_label="FLAT_CH"), ChannelMeta(index=1, original_label="GOOD_CH")),
    )
    qc = QualityControlEngine(exclusion_policy="record_only")
    rep = qc.evaluate(ds)
    assert rep.overall_status == QCStatus.WARNING
    assert rep.usable is True
    assert len(rep.exclusions) == 1
    assert rep.exclusions[0].excluded_identities == ("FLAT_CH",)

    # Non-finite fails QC
    arr_nan = arr.copy()
    arr_nan[1, 5] = np.nan
    ds_nan = EEGDataset(
        identity=_ident(),
        representation_type=RepresentationType.CONTINUOUS_EEG,
        data=arr_nan,
        axes=("channels", "time"),
        sampling_frequency=Field.known(256.0),
        allow_nonfinite=True,
    )
    rep_nan = qc.evaluate(ds_nan)
    assert rep_nan.overall_status == QCStatus.FAIL
    assert rep_nan.usable is False

    # Pre-extracted features constant feature warning + channel N/A
    feat_ds = EEGDataset(
        identity=_ident(),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=np.array([[1.0, 0.1], [1.0, 0.2], [1.0, 0.3]]),
        axes=("samples", "features"),
        feature_names=("const_f", "var_f"),
    )
    rep_feat = qc.evaluate(feat_ds)
    by_id = {c.check_id: c for c in rep_feat.checks}
    assert by_id["QC_CONSTANT_FEATURES"].status == QCStatus.WARNING
    assert by_id["QC_CHANNEL_LEVEL"].status == QCStatus.NOT_APPLICABLE
