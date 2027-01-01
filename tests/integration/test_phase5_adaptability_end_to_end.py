"""Phase 5 synthetic end-to-end adaptability integration tests (Discovery -> Engine)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from emolab.cli.commands import cmd_inspect, cmd_run, cmd_validate
from emolab.config import load_config
from emolab.contracts import OperationStatus, RepresentationType
from emolab.features import FeatureEngine
from emolab.ingest import (
    AdaptabilityPipeline,
    DatasetProfileConfig,
    DatasetValidationLevel,
    IdentityConflictError,
    IdentityOverride,
    IngestionService,
    InterpretationError,
    JoinSpec,
    ProfileValidationError,
    ReadinessStatus,
    SemanticMapping,
    TargetTransformSpec,
    discover_dataset,
    execute_metadata_join,
    load_dataset_profile,
    resolve_identities,
    save_dataset_profile,
)
from emolab.pipeline import NeuroVisionPipeline
from emolab.prep import WindowingConfig, WindowingEngine


def test_end_to_end_cli_profile_onboarding_and_engine_run(tmp_path: Path):
    # Synthetic nested dataset directory with mixed signal + metadata files
    ds_dir = tmp_path / "synthetic_ds"
    (ds_dir / "sub-01").mkdir(parents=True)
    rng = np.random.default_rng(101)
    # 12 epochs x 3 channels (C4, C3, ECG) x 128 samples; 3 subjects via positional/filename + labels
    X = rng.normal(size=(12, 3, 128)) * 1e-5
    y = np.array([1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3])  # non-zero-indexed labels
    npz_p = ds_dir / "sub-01" / "sub-01_epochs.npz"
    np.savez(npz_p, eeg=X, y=y, subj=np.array([f"S{i % 3}" for i in range(12)]))

    # 1. Inspect -> generates draft profile (must fail require_confirmed=True)
    draft_p = tmp_path / "draft_profile.yaml"
    insp = cmd_inspect(npz_p, full=True, draft_profile=draft_p)
    assert insp["readiness_status"] in {
        ReadinessStatus.REQUIRES_CONFIGURATION.value,
        ReadinessStatus.READY_FOR_PROFILE_REVIEW.value,
    }
    with pytest.raises(ProfileValidationError, match="unconfirmed draft"):
        load_dataset_profile(draft_p, require_confirmed=True)

    # 2. User reviews and confirms profile (explicit axes, channels, sfreq, units)
    confirmed_prof = DatasetProfileConfig.model_validate({
        "schema_version": "1.0.0",
        "draft": False,
        "confirmed_by_user": True,
        "dataset": {"dataset_id": "synth_e2e", "version": "1.0"},
        "structure": {"representation": "epoched_eeg"},
        "axes": {"order": ("trials", "channels", "time")},
        "sampling": {"sfreq_hz": 128.0, "units": "V"},
        "channels": {"names": ("C3", "C4", "ECG")},
        "channel_policy": {"channel_types": {"C3": "eeg", "C4": "eeg", "ECG": "ecg"}},
        "preprocessing": {"filtered": None},
    })
    conf_p = tmp_path / "confirmed_profile.yaml"
    save_dataset_profile(confirmed_prof, conf_p)

    # 3. Validate & Run via CLI with --profile
    cfg_p = tmp_path / "run_cfg.yaml"
    cfg_p.write_text(
        f"project:\n  runs_dir: {(tmp_path / 'runs').as_posix()}\n"
        f"dataset:\n  path: {npz_p.as_posix()}\n  representation: epoched_eeg\n"
        "  array_key: eeg\n  label_key: y\n  subject_key: subj\n  require_labels: true\n"
        "signal:\n  sfreq_hz: 128.0\n  units: uV\n  channels: [C3, C4, ECG]\n"
        "model:\n  model_id: L1_LOGREG\n"
        "evaluation:\n  protocol_id: P10\n  n_splits: 2\n",
        encoding="utf-8",
    )
    val_out = cmd_validate(cfg_p, profile_path=conf_p)
    assert val_out["profile_confirmed"] is True
    assert val_out["validation_evidence"]["level_achieved"] == DatasetValidationLevel.L3_INGESTION_CORRECTNESS.value

    # Run full engine via AdaptabilityPipeline -> EEGDataset -> NeuroVisionPipeline
    adapt_res = IngestionService().ingest_with_profile(
        npz_p,
        profile_path=conf_p,
        config=load_config(cfg_p),
        mapping=SemanticMapping(require_labels=False),
    )
    ds_canon = adapt_res.normalization.dataset
    assert ds_canon.preprocessing_state.bandpass_status == OperationStatus.UNKNOWN
    assert ds_canon.data.shape == (12, 3, 128)


def test_archetype_patterns_dreamer_deap_seed_and_inference(tmp_path: Path):
    rng = np.random.default_rng(202)

    # 1. DREAMER-style nested MAT + variable-length trials -> WindowingEngine -> FeatureEngine -> Model
    t0 = rng.normal(size=(2, 256))
    t1 = rng.normal(size=(2, 384))
    cells = np.empty((1, 2), dtype=object)
    cells[0, 0] = t0
    cells[0, 1] = t1
    mat_p = tmp_path / "dreamer_like.mat"
    savemat(mat_p, {"DREAMER": {"EEG": {"stimuli": cells}}})

    prof_dreamer = DatasetProfileConfig.model_validate({
        "schema_version": "1.0.0",
        "draft": False,
        "confirmed_by_user": True,
        "signals": {"nested_field_path": "DREAMER.EEG.stimuli"},
        "structure": {"representation": "epoched_eeg"},
        "axes": {"order": ("channels", "time")},
        "sampling": {"sfreq_hz": 128.0, "units": "uV"},
    })
    disc = discover_dataset(mat_p)
    interp_res = AdaptabilityPipeline().interpreter.interpret(disc, profile=prof_dreamer)
    tc = interp_res.metadata["trial_collections"]["dreamer_like.mat"]
    assert tc.has_variable_lengths is True
    assert tc.sample_lengths == (256, 384)
    # Individual trial enters canonical EEGDataset -> WindowingEngine -> FeatureEngine
    w_ds = WindowingEngine().segment(tc.trials[1].to_canonical_dataset(), WindowingConfig(window_sec=1.0, overlap=0.0)).dataset
    f_ds, _ = FeatureEngine().extract_tabular(w_ds)
    assert f_ds.data.shape[0] == 3  # 384 samples / 128 Hz = 3s = 3 windows

    # 2. DEAP-style continuous ratings + peripheral channel exclusion + explicit threshold -> NeuroVisionPipeline.run
    deap_npz = tmp_path / "sub-01_deap.npz"
    np.savez(deap_npz, eeg=rng.normal(size=(12, 3, 128)) * 1e-5)
    # Build via AdaptabilityPipeline with continuous ratings & select policy
    prof_deap = DatasetProfileConfig.model_validate({
        "schema_version": "1.0.0",
        "draft": False,
        "confirmed_by_user": True,
        "dataset": {"dataset_id": "deap_like", "version": "1.0"},
        "structure": {"representation": "epoched_eeg"},
        "axes": {"order": ("trials", "channels", "time")},
        "sampling": {"sfreq_hz": 128.0, "units": "V"},
        "channels": {"names": ("C4", "C3", "ECG")},
        "channel_policy": {
            "selected_channels": ("C3", "C4"),
            "channel_types": {"C3": "eeg", "C4": "eeg", "ECG": "ecg"},
        },
        "identities": {"filename_regex": r"(sub-\d+)"},
    })
    disc_d = discover_dataset(deap_npz)
    interp_d = AdaptabilityPipeline().interpreter.interpret(disc_d, profile=prof_deap)
    # Attach continuous ratings to payload metadata as if read from rating array
    pld_d = interp_d.payloads[0]
    pld_with_r = type(pld_d)(
        **{
            **pld_d.__dict__,
            "raw_metadata": {
                **pld_d.raw_metadata,
                "continuous_ratings": {"valence": np.array([2.0, 7.0] * 6)},
            },
        }
    )
    interp_d2 = type(interp_d)(
        discovery=interp_d.discovery,
        payloads=(pld_with_r,),
        proposed_representation=RepresentationType.EPOCHED_EEG,
    )
    res_d = AdaptabilityPipeline().resolver.resolve(
        interp_d2,
        profile=prof_deap,
        mapping=SemanticMapping(require_labels=True),
        target_transform=TargetTransformSpec(source_dimension="valence", threshold=5.0),
        channel_policy="select",
    )
    compat_d = AdaptabilityPipeline().validator.validate(res_d)
    norm_d = AdaptabilityPipeline().normalizer.normalize(res_d, compat_d)
    assert norm_d.dataset.data.shape == (12, 2, 128)
    assert norm_d.dataset.labels.tolist() == [0, 1] * 6

    cfg_run = load_config(overrides={
        "project": {"runs_dir": str(tmp_path / "runs_deap")},
        "model": {"model_id": "L1_LOGREG"},
        "evaluation": {"protocol_id": "P10", "n_splits": 2},
    })
    run_res = NeuroVisionPipeline().run(cfg_run, dataset=norm_d.dataset, run_id="deap_run")
    assert run_res.evaluation_summary.mean_fold_balanced_accuracy >= 0.0

    # 3. Inference without labels (missing labels preserved as None)
    inf_res = AdaptabilityPipeline().ingest(
        deap_npz,
        profile=prof_deap,
        mapping=SemanticMapping(require_labels=False),
        channel_policy="select",
    )
    assert inf_res.normalization.dataset.labels is None
    pred_out = NeuroVisionPipeline().predict(
        run_res.model_artifact_path,
        inf_res.normalization.dataset,
        expected_sha256=run_res.artifact_sha256,
    )
    assert pred_out["n_samples"] == 12

    # 4. SEED-style metadata join + identity conflict detection
    meta_df = pd.DataFrame({"file_id": ["f1", "f2"], "subject_id": ["S01", "S02"]})
    joined, jrep = execute_metadata_join(
        [{"file_id": "f1"}, {"file_id": "f2"}],
        meta_df,
        JoinSpec(recording_key="file_id", metadata_key="file_id", cardinality="one_to_one"),
    )
    assert jrep.matched_count == 2
    with pytest.raises(IdentityConflictError):
        resolve_identities([("recording", {"subject_id": "S01"}), ("metadata_table", {"subject_id": "S02"})], record_ref="f1")
    ov_ids, _ = resolve_identities(
        [("recording", {"subject_id": "S01"}), ("metadata_table", {"subject_id": "S02"})],
        record_ref="f1",
        overrides=(IdentityOverride(field="subject_id", value="S01", reason="authoritative header"),),
    )
    assert ov_ids["subject_id"].value == "S01"

    # 5. Ambiguous axes rejected clearly
    with pytest.raises(InterpretationError, match="Ambiguous"):
        AdaptabilityPipeline().interpreter.interpret(
            discover_dataset(mat_p),
            profile=prof_dreamer.model_copy(update={"axes": prof_dreamer.axes.model_copy(update={"order": ()})}),
        )

    # 6. cmd_run with --profile on CSV
    csv_p = tmp_path / "tab.csv"
    pd.DataFrame({
        "subject_id": [f"S{i % 3}" for i in range(12)],
        "f1": rng.normal(size=12),
        "f2": rng.normal(size=12),
        "label": [i % 2 for i in range(12)],
    }).to_csv(csv_p, index=False)
    tab_prof_p = tmp_path / "tab_prof.yaml"
    save_dataset_profile(
        DatasetProfileConfig.model_validate({
            "schema_version": "1.0.0",
            "draft": False,
            "confirmed_by_user": True,
            "structure": {"representation": "pre_extracted_features"},
        }),
        tab_prof_p,
    )
    tab_cfg_p = tmp_path / "tab_cfg.yaml"
    tab_cfg_p.write_text(
        f"project:\n  runs_dir: {(tmp_path / 'runs_tab').as_posix()}\n"
        f"dataset:\n  path: {csv_p.as_posix()}\n  require_labels: true\n"
        "metadata:\n  subject_field: subject_id\n  feature_columns: [f1, f2]\n"
        "labels:\n  target_field: label\n"
        "model:\n  model_id: L1_LOGREG\n"
        "evaluation:\n  protocol_id: P10\n  n_splits: 2\n",
        encoding="utf-8",
    )
    tab_out = cmd_run(tab_cfg_p, run_id="tab_prof_run", profile_path=tab_prof_p)
    assert tab_out["model_id"] == "L1_LOGREG"
