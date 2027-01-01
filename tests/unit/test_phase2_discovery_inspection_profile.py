"""Phase 2 tests: Universal Dataset Discovery, Inspection, and YAML Profile System."""

from __future__ import annotations

from pathlib import Path

import h5py
import mne
import numpy as np
import pytest
from scipy.io import savemat

from emolab.cli.commands import cmd_inspect
from emolab.ingest import (
    PROFILE_SCHEMA_VERSION,
    DatasetDiscoveryError,
    DatasetProfileConfig,
    EvidenceStatus,
    FileRole,
    ProfileValidationError,
    ReadinessStatus,
    discover_dataset,
    generate_draft_profile,
    inspect_dataset_full,
    load_dataset_profile,
    save_dataset_profile,
    validate_dataset_profile,
)


def test_discovery_nested_roles_limits_and_safety(tmp_path: Path):
    # Empty directory raises DatasetDiscoveryError by default, returns empty when allow_empty=True
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(DatasetDiscoveryError):
        discover_dataset(empty_dir)
    empty_res = discover_dataset(empty_dir, allow_empty=True)
    assert empty_res.total_files == 0

    # Nested subject/session structure with mixed roles + hidden + duplicate + unsupported
    root = tmp_path / "ds_root"
    (root / "sub-01" / "ses-01").mkdir(parents=True)
    (root / "sub-02" / "ses-01").mkdir(parents=True)
    (root / "sub-01" / "ses-01" / "eeg.edf").write_bytes(b"0")
    (root / "sub-02" / "ses-01" / "eeg.edf").write_bytes(b"0")
    (root / "participants.tsv").write_text("subject_id\tage\nsub-01\t25\n", encoding="utf-8")
    (root / "emotion_labels.csv").write_text("subject_id,valence\nsub-01,7.5\n", encoding="utf-8")
    (root / "sub-01" / "ses-01" / "events.tsv").write_text("onset\tduration\ttrial_type\n", encoding="utf-8")
    (root / "sub-01" / "ses-01" / "ecg_physio.csv").write_text("ecg\n1.0\n", encoding="utf-8")
    (root / "README.md").write_text("# Dataset\n", encoding="utf-8")
    (root / ".hidden_note.txt").write_text("hidden", encoding="utf-8")
    (root / "blob.xyz").write_bytes(b"123")

    res = discover_dataset(root)
    assert "eeg.edf" in res.duplicate_filenames
    by_name = {f.relative_path: f for f in res.files}
    assert by_name["sub-01/ses-01/eeg.edf"].role == FileRole.RAW_EEG
    assert by_name["participants.tsv"].role == FileRole.METADATA_TABLE
    assert by_name["emotion_labels.csv"].role == FileRole.LABELS_OR_RATINGS
    assert by_name["sub-01/ses-01/events.tsv"].role == FileRole.EVENTS_OR_ANNOTATIONS
    assert by_name["sub-01/ses-01/ecg_physio.csv"].role == FileRole.AUXILIARY_PHYSIOLOGICAL
    assert by_name["README.md"].role == FileRole.DOCUMENTATION
    assert by_name[".hidden_note.txt"].is_hidden is True
    assert by_name["blob.xyz"].role == FileRole.UNRECOGNIZED

    # Traversal limit enforcement
    limited = discover_dataset(root, max_files=2)
    assert limited.limit_reached is True
    assert len(limited.files) == 2


def test_full_inspection_mat_hdf5_metadata_and_readiness(tmp_path: Path):
    root = tmp_path / "multi"
    (root / "sub-01").mkdir(parents=True)

    # Real FIF container
    sfreq = 128.0
    raw = mne.io.RawArray(np.ones((2, 256)) * 1e-5, mne.create_info(["C3", "C4"], sfreq, "eeg"))
    raw.save(root / "sub-01" / "sub-01_raw.fif", overwrite=True, verbose=False)

    # MAT v5 with cell array
    savemat(root / "trials.mat", {"X": np.ones((2, 2, 32)), "labels": np.array(["sad", "happy"], dtype=object)})

    # HDF5 with groups & datasets
    with h5py.File(root / "extra.h5", "w") as hf:
        grp = hf.create_group("eeg")
        grp.create_dataset("signals", data=np.zeros((2, 32)))

    # Metadata table with duplicate key and missing value
    (root / "participants.csv").write_text("subject_id,age,valence\nsub-01,25,7.0\nsub-01,,5.5\n", encoding="utf-8")

    rep = inspect_dataset_full(root)
    assert rep.readiness_status in {ReadinessStatus.REQUIRES_CONFIGURATION, ReadinessStatus.PARTIALLY_INSPECTABLE}
    assert "FIF" in rep.supported_formats
    assert "MAT" in rep.supported_formats
    assert "HDF5" in rep.supported_formats
    assert len(rep.mat_hdf5_structures) == 2
    assert any(st["has_cell_arrays"] for st in rep.mat_hdf5_structures)
    assert "valence" in rep.label_and_rating_info["candidate_rating_fields"]
    tables = rep.identity_and_metadata_info["metadata_tables"]
    assert tables[0]["duplicate_candidate_keys"] == ["subject_id"]
    assert tables[0]["missing_counts"]["age"] == 1
    assert rep.draft_profile is not None
    assert rep.draft_profile["draft"] is True
    assert rep.draft_profile["confirmed_by_user"] is False

    # Unsupported directory
    unsup = tmp_path / "unsup"
    unsup.mkdir()
    (unsup / "a.xyz").write_bytes(b"abc")
    rep_unsup = inspect_dataset_full(unsup)
    assert rep_unsup.readiness_status == ReadinessStatus.UNSUPPORTED


def test_profile_validation_draft_generation_and_cli(tmp_path: Path):
    # Invalid profiles rejected
    with pytest.raises(ProfileValidationError, match="schema_version"):
        validate_dataset_profile({"dataset": {"dataset_id": "x"}})
    with pytest.raises(ProfileValidationError, match="Unsupported profile schema_version"):
        validate_dataset_profile({"schema_version": "9.9.9"})
    with pytest.raises(ProfileValidationError, match="Unknown reader_id"):
        validate_dataset_profile({"schema_version": PROFILE_SCHEMA_VERSION, "signals": {"reader_id": "bogus_reader"}})
    with pytest.raises(ProfileValidationError, match="Unsafe"):
        validate_dataset_profile({"schema_version": PROFILE_SCHEMA_VERSION, "files": {"signal_patterns": ("../escape/*.edf",)}})

    # Deterministic draft generation & user confirmation gate
    csv_p = tmp_path / "features.csv"
    csv_p.write_text("subject_id,f1,f2,label\nS1,1.0,2.0,0\nS2,3.0,4.0,1\n", encoding="utf-8")
    rep = inspect_dataset_full(csv_p)
    d1 = generate_draft_profile(rep)
    d2 = generate_draft_profile(rep)
    assert d1 == d2
    assert d1.draft is True
    assert d1.confirmed_by_user is False
    assert d1.evidence["structure.representation"] == EvidenceStatus.INFERRED

    prof_p = tmp_path / "draft_profile.yaml"
    save_dataset_profile(d1, prof_p)
    with pytest.raises(ProfileValidationError, match="unconfirmed draft"):
        load_dataset_profile(prof_p, require_confirmed=True)

    confirmed = DatasetProfileConfig.model_validate({**d1.model_dump(), "draft": False, "confirmed_by_user": True})
    save_dataset_profile(confirmed, prof_p)
    loaded = load_dataset_profile(prof_p, require_confirmed=True)
    assert loaded.confirmed_by_user is True

    # CLI cmd_inspect --full --draft-profile
    cli_prof = tmp_path / "cli_draft.yaml"
    out = cmd_inspect(csv_p, full=True, draft_profile=cli_prof)
    assert cli_prof.exists()
    assert out["draft_profile"]["draft"] is True


def test_invalid_structure_representation_rejected():
    with pytest.raises(ProfileValidationError, match="structure.representation"):
        validate_dataset_profile(
            {"schema_version": PROFILE_SCHEMA_VERSION, "structure": {"representation": "bogus_rep"}}
        )


def test_valid_structure_representation_accepted():
    for rep in ("continuous_eeg", "epoched_eeg", "pre_extracted_features"):
        prof = validate_dataset_profile(
            {"schema_version": PROFILE_SCHEMA_VERSION, "structure": {"representation": rep}}
        )
        assert prof.structure.representation == rep


def test_every_profile_validator_is_registered():
    from emolab.ingest import profile as profile_mod

    checked = 0
    for obj in vars(profile_mod).values():
        if isinstance(obj, type) and issubclass(obj, profile_mod.BaseModel) and obj is not profile_mod.BaseModel:
            registered = (
                set(obj.__pydantic_decorators__.field_validators.keys())
                | {d.func.__name__ for d in obj.__pydantic_decorators__.field_validators.values()}
                | set(obj.__pydantic_decorators__.model_validators.keys())
                | {d.func.__name__ for d in obj.__pydantic_decorators__.model_validators.values()}
            )
            for attr_name in obj.__dict__:
                if attr_name.startswith("_check_"):
                    checked += 1
                    assert attr_name in registered, f"{obj.__name__}.{attr_name} is not registered as a validator"
    assert checked > 0


def test_discovery_runs_once_per_ingest(tmp_path: Path, monkeypatch):
    from emolab.ingest import adaptability_pipeline as ap_mod
    from emolab.ingest import inspection as insp_mod

    csv_p = tmp_path / "feat.csv"
    csv_p.write_text("subject_id,f1,f2,label\nS1,1.0,2.0,0\nS2,3.0,4.0,1\n", encoding="utf-8")
    calls = 0
    orig_discover = insp_mod.discover_dataset

    def counting_discover(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_discover(*args, **kwargs)

    monkeypatch.setattr(insp_mod, "discover_dataset", counting_discover)
    pipe = ap_mod.AdaptabilityPipeline()
    orig_boundary_discover = pipe.discovery.discover

    def counting_boundary_discover(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_boundary_discover(*args, **kwargs)

    monkeypatch.setattr(pipe.discovery, "discover", counting_boundary_discover)
    prof = DatasetProfileConfig.model_validate({
        "schema_version": PROFILE_SCHEMA_VERSION,
        "structure": {"representation": "pre_extracted_features"},
        "identities": {"subject_source": "subject_id"},
        "labels": {"field_or_column": "label"},
    })
    pipe.ingest(csv_p, profile=prof, require_confirmed_profile=False)
    assert calls == 1


def test_log_level_applied(tmp_path: Path):
    """BLK-24: project.log_level in the config YAML must reach the logger via the CLI path."""
    import logging

    from emolab.cli.commands import main

    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "project:\n"
        "  name: t\n"
        "  track: BioGen\n"
        f"  runs_dir: {tmp_path / 'runs'}\n"
        "  log_level: DEBUG\n"
        "dataset:\n"
        "  path: examples/sample_features.csv\n"
        "  dataset_id: d\n"
        "  representation: pre_extracted_features\n"
        "metadata:\n"
        "  subject_field: subject\n"
        "  feature_columns: [f1, f2, f3]\n"
        "labels:\n"
        "  target_field: label\n"
        "  task_type: binary_classification\n"
        "evaluation:\n"
        "  protocol_id: P01\n"
        "  seed: 42\n"
        "model:\n"
        "  model_id: L1_LOGREG\n",
        encoding="utf-8",
    )
    main(["validate", str(cfg)])
    assert logging.getLogger("emolab").level == logging.DEBUG

    cfg2 = tmp_path / "cfg2.yaml"
    cfg2.write_text(cfg.read_text(encoding="utf-8").replace("log_level: DEBUG", "log_level: INFO"), encoding="utf-8")
    main(["validate", str(cfg2)])
    assert logging.getLogger("emolab").level == logging.INFO
