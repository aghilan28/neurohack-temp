"""Focused unit tests for Phase 1 EEG Dataset Adaptability Foundation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from emolab.contracts import (
    ChannelMeta,
    DatasetIdentity,
    EEGDataset,
    Field,
    ProvenanceRecord,
    RepresentationType,
    SampleRef,
)
from emolab.ingest import (
    CompatibilityReport,
    CompatibilityValidationError,
    DefaultCompatibilityValidator,
    DefaultDiscoveryBoundary,
    IngestionError,
    InterpretationError,
    InterpretationResult,
    NormalizationResult,
    ResolutionResult,
    append_provenance_step,
)


def test_adaptability_exception_hierarchy():
    err_i = InterpretationError("ambiguous mat struct", context={"key": "EEG"})
    err_c = CompatibilityValidationError("missing sfreq", context={"field": "sfreq"})
    assert isinstance(err_i, IngestionError)
    assert isinstance(err_c, IngestionError)
    assert err_i.context == {"key": "EEG"}
    assert err_c.context == {"field": "sfreq"}


def test_append_provenance_step_preserves_chain():
    base = ProvenanceRecord(
        source_id="sub01.edf",
        source_path="/data/sub01.edf",
        source_sha256="a" * 64,
        dataset_id="ds1",
        component="foundation_mne_container",
        transformation_history=("read_container",),
    )
    p2 = append_provenance_step(
        base,
        component="metadata_resolver",
        step="resolve_labels",
        config_fingerprint="cfg_fp_1",
    )
    assert p2.source_id == "sub01.edf"
    assert p2.source_sha256 == "a" * 64
    assert p2.dataset_id == "ds1"
    assert p2.component == "metadata_resolver"
    assert p2.transformation_history == ("read_container", "resolve_labels")
    assert p2.config_fingerprint == "cfg_fp_1"

    fresh = append_provenance_step(None, component="interp", step="init", source_id="s.csv")
    assert fresh.source_id == "s.csv"
    assert fresh.transformation_history == ("init",)


def test_default_compatibility_validator_checks():
    validator = DefaultCompatibilityValidator()

    # Valid signal EEG without labels (inference mode -> compatible with warning)
    res_ok = ResolutionResult(
        identity=DatasetIdentity(dataset_id="d1", dataset_version="v1"),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=np.ones((2, 3, 64), dtype=np.float64),
        axes=("trials", "channels", "time"),
        sampling_frequency=Field.known(128.0),
        channels=(
            ChannelMeta(index=0, original_label="C3"),
            ChannelMeta(index=1, original_label="C4"),
            ChannelMeta(index=2, original_label="Cz"),
        ),
        require_labels=False,
    )
    rep_ok = validator.validate(res_ok)
    assert isinstance(rep_ok, CompatibilityReport)
    assert rep_ok.compatible is True
    assert rep_ok.checks["data"] == "PASS"
    assert rep_ok.checks["sampling_frequency"] == "PASS"
    assert rep_ok.checks["labels"] == "WARNING"
    assert rep_ok.checks["channels"] == "PASS"

    # Missing sampling_frequency for signal EEG -> CompatibilityValidationError
    res_no_sf = ResolutionResult(
        identity=DatasetIdentity(dataset_id="d2", dataset_version="v1"),
        representation_type=RepresentationType.CONTINUOUS_EEG,
        data=np.ones((2, 64), dtype=np.float64),
        axes=("channels", "time"),
        sampling_frequency=Field.unknown("missing"),
    )
    with pytest.raises(CompatibilityValidationError, match="sampling_frequency"):
        validator.validate(res_no_sf)

    # require_labels=True with labels=None -> CompatibilityValidationError
    res_no_lbl = ResolutionResult(
        identity=DatasetIdentity(dataset_id="d3", dataset_version="v1"),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=np.ones((4, 3), dtype=np.float64),
        axes=("samples", "features"),
        require_labels=True,
    )
    with pytest.raises(CompatibilityValidationError, match="require_labels=True"):
        validator.validate(res_no_lbl)

    # Channel count mismatch -> CompatibilityValidationError
    res_bad_ch = ResolutionResult(
        identity=DatasetIdentity(dataset_id="d4", dataset_version="v1"),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=np.ones((2, 3, 64), dtype=np.float64),
        axes=("trials", "channels", "time"),
        sampling_frequency=Field.known(128.0),
        channels=(ChannelMeta(index=0, original_label="C3"),),
    )
    with pytest.raises(CompatibilityValidationError, match="Channel metadata count"):
        validator.validate(res_bad_ch)


def test_discovery_and_canonical_normalization_contract_bridge(tmp_path: Path):
    csv_p = tmp_path / "feats.csv"
    csv_p.write_text("f1,f2,label\n1.0,2.0,0\n3.0,4.0,1\n", encoding="utf-8")

    disc = DefaultDiscoveryBoundary().discover(csv_p)
    assert disc.is_single_file is True
    assert len(disc.files) == 1

    interp = InterpretationResult(
        discovery=disc,
        payloads=(),
        proposed_representation=RepresentationType.PRE_EXTRACTED_FEATURES,
        provenance=append_provenance_step(None, component="interpreter", step="inspect_csv", source_id="feats.csv"),
    )
    resolved = ResolutionResult(
        identity=DatasetIdentity(dataset_id="feats", dataset_version="v1"),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64),
        axes=("samples", "features"),
        feature_names=("f1", "f2"),
        samples=(
            SampleRef(sample_id="r0", subject_id=Field.missing("none"), session_id=Field.missing("none"), trial_id=Field.missing("none")),
            SampleRef(sample_id="r1", subject_id=Field.missing("none"), session_id=Field.missing("none"), trial_id=Field.missing("none")),
        ),
        labels=np.array([0, 1], dtype=np.int64),
        provenance=append_provenance_step(interp.provenance, component="resolver", step="resolve_csv"),
    )
    compat = DefaultCompatibilityValidator().validate(resolved)
    assert compat.compatible is True

    ds = EEGDataset(
        identity=resolved.identity,
        representation_type=resolved.representation_type,
        data=resolved.data,
        axes=resolved.axes,
        feature_names=resolved.feature_names,
        samples=resolved.samples,
        labels=resolved.labels,
        provenance=resolved.provenance,
    )
    norm = NormalizationResult(dataset=ds, compatibility=compat, validation=ds.validate(), provenance=ds.provenance)
    assert norm.validation.valid is True
    assert norm.provenance is not None
    assert norm.provenance.transformation_history == ("inspect_csv", "resolve_csv")
