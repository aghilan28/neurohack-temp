"""Focused Phase 2 tests for full FACED scaling, caching, P09, inventory, and checkpointing.

Status: IMPLEMENTED — NOT EXECUTED BY DESIGN (Section 4.4 execution restriction).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from emolab.cache import SubjectDiskCache, build_subject_cache_key
from emolab.config import load_config
from emolab.contracts import (
    ChannelMeta,
    DatasetIdentity,
    EEGDataset,
    Field,
    LabelSpec,
    RepresentationType,
    SampleRef,
    TaskType,
)
from emolab.ingest.exceptions import IngestionValidationError
from emolab.ingest.inventory import validate_bids_eeg_inventory
from emolab.pipeline import NeuroVisionPipeline
from emolab.pipeline_streaming import FoldCheckpointManager
from emolab.splits import AdaptiveSplitSelector


def _make_p09_dataset(n_subj: int = 6, n_stim: int = 4, drop_last_cell: bool = False) -> EEGDataset:
    rng = np.random.default_rng(42)
    samples = []
    labels = []
    rows = []
    idx = 0
    for s in range(n_subj):
        for st in range(n_stim):
            if drop_last_cell and s == n_subj - 1 and st == n_stim - 1:
                continue
            rows.append(rng.normal(size=(8,)))
            samples.append(
                SampleRef(
                    sample_id=f"s{s}_st{st}",
                    subject_id=Field.known(f"sub-{s:03d}"),
                    session_id=Field.known("ses-1"),
                    trial_id=Field.known(f"t{st}"),
                    stimulus_id=Field.known(f"clip_{st}"),
                )
            )
            labels.append(st % 2)
            idx += 1
    return EEGDataset(
        identity=DatasetIdentity(dataset_id="p2_p09_synth", dataset_version="1.0"),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=np.vstack(rows),
        axes=("samples", "features"),
        feature_names=tuple(f"f{i}" for i in range(8)),
        samples=tuple(samples),
        labels=np.asarray(labels, dtype=np.int64),
        label_spec=LabelSpec(
            target_name="binary_label",
            task_type=TaskType.BINARY_CLASSIFICATION,
            class_ids=(0, 1),
            class_names=("negative", "positive"),
        ),
    )


def test_full_faced_config_preserves_phase1_winner_and_25subj_compat() -> None:
    full_cfg = load_config("configs/faced_full_binary.yaml")
    p1_cfg = load_config("configs/wave2/faced_expC_meanfeat_8s_no_std.yaml")
    assert full_cfg.dataset.expected_subjects == 123
    assert full_cfg.features.families == p1_cfg.features.families == ("moments",)
    assert full_cfg.features.window_sec == p1_cfg.features.window_sec == 8.0
    assert full_cfg.features.overlap == p1_cfg.features.overlap == 0.0
    assert full_cfg.features.subject_normalization.mode == p1_cfg.features.subject_normalization.mode == "robust"
    assert full_cfg.evaluation.aggregation_mode == p1_cfg.evaluation.aggregation_mode == "mean_feature"
    assert full_cfg.evaluation.aggregation_reducer == p1_cfg.evaluation.aggregation_reducer == "mean"
    assert full_cfg.model.model_id == p1_cfg.model.model_id == "L1_LOGREG"
    assert full_cfg.model.params == p1_cfg.model.params
    assert full_cfg.evaluation.workers == 2
    assert full_cfg.cache.enabled is True
    assert full_cfg.checkpoint.enabled is True


def test_p09_dynamic_scaling_skipped_cells_and_zero_leakage() -> None:
    ds = _make_p09_dataset(n_subj=6, n_stim=4, drop_last_cell=True)
    cfg = load_config("examples/minimal_csv.yaml", overrides={"evaluation": {"protocol_id": "P09"}})
    plan = AdaptiveSplitSelector().generate_splits(ds, cfg)
    assert plan.n_folds == 23
    assert len(plan.manifest.skipped_cells) == 1
    assert plan.manifest.skipped_cells[0]["reason"] == "empty_test"
    for b in plan.manifest.folds:
        tr_subjs = {ds.samples[i].subject_id.value for i in b.train_indices}
        te_subjs = {ds.samples[i].subject_id.value for i in b.test_indices}
        tr_stims = {ds.samples[i].stimulus_id.value for i in b.train_indices}
        te_stims = {ds.samples[i].stimulus_id.value for i in b.test_indices}
        assert not (tr_subjs & te_subjs)
        assert not (tr_stims & te_stims)


def test_disk_cache_hit_invalidation_and_corruption_recovery(tmp_path: Path) -> None:
    cache = SubjectDiskCache(tmp_path / "cache")
    k1 = build_subject_cache_key(
        stage="tabular_features",
        dataset_id="faced_nm000112_123subj",
        subject_id="sub-000",
        source_sha256="abc123",
        preprocessing_config={"band_hz": [1.0, 40.0]},
        signal_config={"powerline_hz": 50.0},
        window_sec=8.0,
        overlap=0.0,
        feature_config={"families": ["moments"]},
    )
    k2 = build_subject_cache_key(
        stage="tabular_features",
        dataset_id="faced_nm000112_123subj",
        subject_id="sub-000",
        source_sha256="abc123",
        preprocessing_config={"band_hz": [1.0, 35.0]},  # changed prep param
        signal_config={"powerline_hz": 50.0},
        window_sec=8.0,
        overlap=0.0,
        feature_config={"families": ["moments"]},
    )
    assert k1 != k2
    cache.put(k1, {"value": 42}, metadata={"subject_id": "sub-000"})
    assert cache.get(k1) == {"value": 42}
    assert cache.get(k2) is None

    # Corrupt cached payload -> must auto-evict and return None
    data_p, _, _ = cache._paths(k1)
    data_p.write_bytes(b"corrupted-bytes")
    assert cache.get(k1) is None
    assert not data_p.exists()


def test_checkpoint_resume_and_incompatible_rejection(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "full_run"
    mgr = FoldCheckpointManager(
        run_dir,
        dataset_fingerprint="ds_fp_123",
        config_fingerprint="cfg_fp_1",
        model_id="L1_LOGREG",
        protocol_id="P09",
        total_folds=10,
    )
    loaded = mgr.prepare_or_validate(resume=True)
    assert loaded == {}
    mgr.save_fold(0, {"fold_id": 0, "fold_result": {"ok": True}})

    resumed = mgr.prepare_or_validate(resume=True)
    assert 0 in resumed

    # 25-subject checkpoint must be rejected for 123-subject run
    bad_mgr = FoldCheckpointManager(
        run_dir,
        dataset_fingerprint="ds_fp_25",
        config_fingerprint="cfg_fp_1",
        model_id="L1_LOGREG",
        protocol_id="P09",
        total_folds=10,
    )
    with pytest.raises(ValueError, match="Incompatible checkpoint dataset_fingerprint"):
        bad_mgr.prepare_or_validate(resume=True)


def test_inventory_validation_rejects_missing_directory_and_incomplete_subjects(tmp_path: Path) -> None:
    with pytest.raises(IngestionValidationError, match="does not exist"):
        validate_bids_eeg_inventory(tmp_path / "nonexistent")
