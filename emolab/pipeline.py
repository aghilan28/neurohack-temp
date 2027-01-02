"""Central end-to-end NeuroVision application orchestrator (Phase 10)."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from emolab.config import EmolabConfig, get_logger, serialize_config
from emolab.contracts import EEGDataset, FieldState, RepresentationType
from emolab.eval import (
    EvaluationEngine,
    EvaluationSummary,
    FoldEvaluationRecord,
    ModelEvaluationBundle,
    aggregate_oof,
)
from emolab.features import CovarianceValidationError, FeatureEngine
from emolab.ingest import IngestionService, SemanticMapping
from emolab.interpret import ExplanationResult, InterpretationEngine
from emolab.models import (
    EligibilityReport,
    FoldTrainingConfig,
    FoldTrainingPipeline,
    ModelArtifactMetadata,
    ModelCompatibilityError,
    ModelEligibilityStatus,
    TrainingBudgetExceeded,
    TrainingError,
    create_default_model_registry,
    evaluate_model_eligibility,
    load_model_artifact,
    save_model_artifact,
)
from emolab.prep import PreprocessingEngine, PreprocessingProfile, WindowingConfig, WindowingEngine
from emolab.report import PredictionExporter, ReportArtifact, ReportGenerator
from emolab.splits import AdaptiveSplitSelector, FitLedger, FoldContext
from emolab.tracking import config_fingerprint, short_id


_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_logger = get_logger(__name__)


def _composite_trial_key(sample: Any) -> str:
    """Build a globally unique composite trial key ``subject::session::trial``."""
    if sample.trial_id.state in {FieldState.KNOWN, FieldState.DECLARED} and sample.trial_id.value:
        s_part = (
            str(sample.subject_id.value)
            if sample.subject_id.state in {FieldState.KNOWN, FieldState.DECLARED} and sample.subject_id.value
            else "nosubj"
        )
        sess_part = (
            str(sample.session_id.value)
            if sample.session_id.state in {FieldState.KNOWN, FieldState.DECLARED} and sample.session_id.value
            else "nosess"
        )
        return f"{s_part}::{sess_part}::{sample.trial_id.value}"
    return str(sample.sample_id)


def _validate_run_id(run_id: str, base_runs: Path) -> Path:
    if not _RUN_ID_PATTERN.match(run_id) or ".." in run_id:
        raise ValueError(
            f"Invalid run_id {run_id!r}: must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,127}}$ and must not contain '..'"
        )
    base_resolved = base_runs.resolve()
    resolved = (base_resolved / run_id).resolve()
    if not resolved.is_relative_to(base_resolved) or resolved == base_resolved:
        raise ValueError(f"Invalid run_id {run_id!r}: escapes runs directory {base_runs}")
    return base_runs / run_id


@dataclass(frozen=True)
class RunResult:
    run_id: str
    run_dir: Path
    model_id: str
    representation_used: str
    eligibility_report: EligibilityReport
    evaluation_summary: EvaluationSummary
    explanation: Optional[ExplanationResult]
    report_artifact: ReportArtifact
    model_artifact_path: Path
    artifact_sha256: str
    predictions_path: Optional[Path]


class NeuroVisionPipeline:
    """Coordinates Phases 2-9 into one reproducible, leakage-safe workflow."""

    def __init__(self) -> None:
        self.ingest_svc = IngestionService()
        self.prep_eng = PreprocessingEngine()
        self.feat_eng = FeatureEngine()
        self.split_sel = AdaptiveSplitSelector()
        self.model_reg = create_default_model_registry()
        self.train_pipe = FoldTrainingPipeline(self.model_reg)
        self.eval_eng = EvaluationEngine()
        self.interp_eng = InterpretationEngine()
        self.report_gen = ReportGenerator()
        self.pred_exp = PredictionExporter()

    def run(
        self,
        config: EmolabConfig,
        *,
        dataset: Optional[EEGDataset] = None,
        source: Optional[str | Path] = None,
        mapping: Optional[SemanticMapping] = None,
        run_id: Optional[str] = None,
        runs_dir: Optional[str | Path] = None,
        selection: str = "fixed",
        selection_metric: str = "balanced_accuracy",
        validation_evidence: Optional[Any] = None,
        strict_budget: bool = False,
    ) -> RunResult:
        """Execute the full NeuroVision pipeline into an immutable ``runs/<run_id>/`` directory."""
        if selection not in {"fixed", "nested"}:
            raise ValueError(f"Unsupported selection mode {selection!r}; expected 'fixed' or 'nested'")
        base_runs = Path(runs_dir) if runs_dir else config.project.runs_dir
        if run_id is not None:
            _validate_run_id(run_id, base_runs)

        inventory_report = None
        stream_res = None
        model_id = config.model.model_id
        spec = self.model_reg.get_spec(model_id)
        req_rep = spec.required_representation  # "tabular" | "covariance" | "tensor"
        if "representation" in config.features.model_fields_set and config.features.representation != req_rep:
            raise ModelCompatibilityError(
                f"Configured features.representation={config.features.representation!r} is incompatible "
                f"with model {model_id!r} (requires {req_rep!r})"
            )

        if dataset is None:
            src = source or config.dataset.path
            if src is None:
                raise ValueError("Either dataset, source, or config.dataset.path must be provided")
            if Path(src).is_dir():
                from emolab.ingest.inventory import validate_bids_eeg_inventory

                inventory_report = validate_bids_eeg_inventory(
                    src,
                    expected_subjects=config.dataset.expected_subjects,
                    target_field=config.labels.target_field,
                    label_mapping=config.labels.mapping,
                    fail_on_incomplete=(config.dataset.expected_subjects is not None),
                )
            from emolab.pipeline_streaming import stream_prepare_directory

            stream_res = stream_prepare_directory(
                src,
                config,
                ingest_svc=self.ingest_svc,
                prep_eng=self.prep_eng,
                feat_eng=self.feat_eng,
                req_rep=req_rep,
                mapping=mapping,
            )
            if stream_res is None:
                ing = self.ingest_svc.ingest(src, config=config, mapping=mapping)
                cur_ds = ing.dataset
            else:
                cur_ds = None
        else:
            cur_ds = dataset

        n_windows_excluded = 0
        qc_exclusion_summary: Optional[dict[str, Any]] = None
        has_cov = False
        cov_res = None
        ledger = FitLedger()
        is_input_collapsed = False
        n_trials_after_aggregation: Optional[int] = None
        aggregation_dropped_trials = 0
        subj_norm_cfg = config.features.subject_normalization

        if stream_res is not None:
            prepared_ds = stream_res.dataset
            feat_ds = stream_res.dataset
            n_windows_excluded = stream_res.n_windows_excluded
            qc_exclusion_summary = stream_res.qc_exclusion_summary
            is_input_collapsed = stream_res.is_input_collapsed
            n_trials_after_aggregation = stream_res.n_trials_after_aggregation
            aggregation_dropped_trials = stream_res.aggregation_dropped_trials
            prep_res = None
            if req_rep == "tabular" and subj_norm_cfg.mode != "none" and feat_ds.samples:
                from emolab.splits.ledger import FitLedgerEntry, OperationCategory

                s_arr = np.asarray([
                    str(s.subject_id.value) if s.subject_id.state in {FieldState.KNOWN, FieldState.DECLARED} and s.subject_id.value else s.sample_id
                    for s in feat_ds.samples
                ], dtype=object)
                for s_id in dict.fromkeys(s_arr.tolist()):
                    s_idxs = tuple(int(i) for i in np.flatnonzero(s_arr == s_id))
                    ledger.record(
                        FitLedgerEntry(
                            fit_id=f"within_subj_{s_id}",
                            component_name=f"SubjectNormalizer({subj_norm_cfg.mode})",
                            operation_category=OperationCategory.WITHIN_SUBJECT_TRANSFORM,
                            experiment_id="pre_split",
                            protocol_id=str(config.evaluation.protocol_id or "auto"),
                            fold_id=-1,
                            train_sample_fingerprint=str(s_id),
                            train_sample_fingerprint_indices=s_idxs,
                            authorized=True,
                            executed=True,
                            reason="within_subject_only",
                        )
                    )
        else:
            # 1. Preprocessing & optional windowing (ACC-06: filter/resample/reference CONTINUOUS_EEG before epoching)
            _logger.info("Stage 1/4: Preprocessing dataset (shape=%s, rep=%s)", cur_ds.data.shape, cur_ds.representation_type.value)
            if cur_ds.representation_type == RepresentationType.CONTINUOUS_EEG:
                prep_res = self.prep_eng.run_continuous(
                    cur_ds,
                    config,
                    profile=PreprocessingProfile.P1_STANDARD_CONFIGURED,
                    target_unit=config.signal.units,
                )
                win_cfg = WindowingConfig(
                    window_sec=config.features.window_sec,
                    overlap=config.features.overlap,
                )
                if prep_res.dataset.metadata.get("event_annotations") and prep_res.dataset.metadata.get("label_mapping_resolved"):
                    w_ds = WindowingEngine().segment_by_annotations(
                        prep_res.dataset,
                        win_cfg,
                        prep_res.dataset.metadata["event_annotations"],
                        prep_res.dataset.metadata["label_mapping_resolved"],
                    ).dataset
                else:
                    w_ds = WindowingEngine().segment(prep_res.dataset, win_cfg).dataset
                prepared_ds = w_ds
            else:
                prep_res = self.prep_eng.run(
                    cur_ds,
                    config,
                    profile=PreprocessingProfile.P1_STANDARD_CONFIGURED,
                    target_unit=config.signal.units,
                    window_cfg=None,
                )
                prepared_ds = prep_res.dataset

            # ACC2-08: Run QC (flag or exclude) and actually remove excluded windows before feature extraction
            if config.preprocessing.qc_enabled and prepared_ds.representation_type == RepresentationType.EPOCHED_EEG:
                from dataclasses import replace as _dc_replace_qc
                from emolab.prep.exceptions import PolicyError
                from emolab.prep.qc import QualityControlEngine

                qc_cfg = dict(config.preprocessing.qc or {})
                qc_eng = QualityControlEngine(**qc_cfg) if qc_cfg else self.prep_eng.qc_eng if hasattr(self.prep_eng, "qc_eng") else QualityControlEngine()
                qc_res = qc_eng.evaluate(prepared_ds)
                prep_res = _dc_replace_qc(prep_res, qc_report=qc_res)
                if qc_res.exclusions and qc_cfg.get("exclusion_policy", "none") == "exclude":
                    bad_ids = {
                        str(wid)
                        for exc in qc_res.exclusions
                        if exc.scope == "epoch"
                        for wid in exc.excluded_identities
                    }
                    keep_idx = [
                        i for i, s in enumerate(prepared_ds.samples)
                        if (
                            str(i) not in bad_ids
                            and (str(s.window_id.value) if s.window_id.state in {FieldState.KNOWN, FieldState.DECLARED} and s.window_id.value is not None else str(i)) not in bad_ids
                            and s.sample_id not in bad_ids
                        )
                    ]
                    drop_idx = [i for i in range(len(prepared_ds.samples)) if i not in set(keep_idx)]
                    if drop_idx:
                        n_windows_excluded = len(drop_idx)
                        before_dist = (
                            {int(k): int(v) for k, v in zip(*np.unique(prepared_ds.labels, return_counts=True))}
                            if prepared_ds.labels is not None
                            else {}
                        )
                        if not keep_idx:
                            raise PolicyError(
                                f"QC exclusion removed all {len(prepared_ds.samples)} windows; cannot continue",
                                context={"n_windows_excluded": n_windows_excluded},
                            )
                        after_labels = prepared_ds.labels[keep_idx] if prepared_ds.labels is not None else None
                        after_dist = (
                            {int(k): int(v) for k, v in zip(*np.unique(after_labels, return_counts=True))}
                            if after_labels is not None
                            else {}
                        )
                        affected_trials = sorted({_composite_trial_key(prepared_ds.samples[i]) for i in drop_idx})
                        affected_subjects = sorted({
                            str(prepared_ds.samples[i].subject_id.value)
                            if prepared_ds.samples[i].subject_id.state in {FieldState.KNOWN, FieldState.DECLARED} and prepared_ds.samples[i].subject_id.value
                            else "unknown"
                            for i in drop_idx
                        })
                        exclusion_reasons = sorted({exc.reason for exc in qc_res.exclusions if exc.scope == "epoch"})
                        qc_exclusion_summary = {
                            "n_windows_before": len(prepared_ds.samples),
                            "n_windows_after": len(keep_idx),
                            "n_windows_excluded": n_windows_excluded,
                            "affected_trials_count": len(affected_trials),
                            "affected_subjects": affected_subjects,
                            "exclusion_reasons": exclusion_reasons,
                            "class_distribution_before": before_dist,
                            "class_distribution_after": after_dist,
                        }
                        if before_dist and set(after_dist.keys()) != set(before_dist.keys()):
                            raise PolicyError(
                                f"QC exclusion removed entire class(es): before={before_dist}, after={after_dist}",
                                context=qc_exclusion_summary,
                            )
                        _logger.info("QC excluded %d/%d windows", n_windows_excluded, len(prepared_ds.samples))
                        prepared_ds = _dc_replace_qc(
                            prepared_ds,
                            data=prepared_ds.data[keep_idx],
                            samples=tuple(prepared_ds.samples[i] for i in keep_idx),
                            windows=tuple(prepared_ds.windows[i] for i in keep_idx) if prepared_ds.windows else (),
                            labels=after_labels,
                        )

            # 2. Check model eligibility & representation routing (Phase 8)
            _logger.info("Stage 2/4: Extracting features for model=%s (shape=%s)", model_id, prepared_ds.data.shape)
            if req_rep == "covariance":
                cov_res = self.feat_eng.extract_covariance(prepared_ds)
                if not cov_res.valid:
                    raise CovarianceValidationError(
                        f"Covariance matrices failed strict SPD validation for Riemannian routing at indices {cov_res.invalid_indices}",
                        context={"invalid_indices": cov_res.invalid_indices},
                    )
                has_cov = cov_res.valid
                feat_ds = prepared_ds
            elif req_rep == "fusion":
                cov_res = self.feat_eng.extract_covariance(prepared_ds)
                if not cov_res.valid:
                    raise CovarianceValidationError(
                        f"Covariance matrices failed strict SPD validation for fusion routing at indices {cov_res.invalid_indices}",
                        context={"invalid_indices": cov_res.invalid_indices},
                    )
                has_cov = cov_res.valid
                feat_ds, _ = self.feat_eng.extract_tabular(prepared_ds, config=config)
            elif req_rep == "tabular":
                feat_ds, _ = self.feat_eng.extract_tabular(prepared_ds, config=config)
            else:
                feat_ds = prepared_ds

            # ACC2-01 & ACC-02: Within-subject / per-recording normalization (cov + tab) without cross-subject leakage
            subj_keys = tuple(
                str(s.subject_id.value)
                if s.subject_id.state in {FieldState.KNOWN, FieldState.DECLARED} and s.subject_id.value
                else s.sample_id
                for s in feat_ds.samples
            ) if feat_ds.samples else ()

            cov_mats = cov_res.matrices if cov_res is not None else None
            if cov_mats is not None and req_rep in {"covariance", "fusion"} and subj_keys:
                from emolab.models.riemannian import per_subject_recenter
                from emolab.splits.ledger import FitLedgerEntry, OperationCategory

                cov_mats = per_subject_recenter(cov_mats, subj_keys)
                subj_arr_cov = np.asarray(subj_keys, dtype=object)
                for s_id in dict.fromkeys(subj_keys):
                    s_idxs = tuple(int(i) for i in np.flatnonzero(subj_arr_cov == s_id))
                    ledger.record(
                        FitLedgerEntry(
                            fit_id=f"within_subj_cov_{s_id}",
                            component_name="PerSubjectRiemannianRecenter",
                            operation_category=OperationCategory.WITHIN_SUBJECT_TRANSFORM,
                            experiment_id="pre_split",
                            protocol_id=str(config.evaluation.protocol_id or "auto"),
                            fold_id=-1,
                            train_sample_fingerprint=str(s_id),
                            train_sample_fingerprint_indices=s_idxs,
                            authorized=True,
                            executed=True,
                            reason="within_subject_only",
                        )
                    )

            if subj_norm_cfg.mode != "none" and req_rep in {"tabular", "fusion"} and feat_ds.samples:
                from dataclasses import replace as _dc_replace_sn
                from emolab.config import ConfigError
                from emolab.features.subject_normalization import SubjectNormalizer
                from emolab.splits.ledger import FitLedgerEntry, OperationCategory

                baseline_mask = None
                raw_bmask = feat_ds.metadata.get("baseline_mask") if feat_ds.metadata else None
                if raw_bmask is not None and len(raw_bmask) == len(feat_ds.samples):
                    baseline_mask = np.asarray(raw_bmask, dtype=bool)
                elif feat_ds.metadata and feat_ds.metadata.get("event_annotations"):
                    rest_trials = {
                        str(ev.get("trial_id"))
                        for ev in feat_ds.metadata["event_annotations"]
                        if str(ev.get("label", ev.get("trial_type", ""))).lower() in {"rest", "baseline", "fixation"}
                        and ev.get("trial_id") is not None
                    }
                    if rest_trials:
                        baseline_mask = np.asarray([
                            (s.trial_id.value in rest_trials) if s.trial_id.state in {FieldState.KNOWN, FieldState.DECLARED} else False
                            for s in feat_ds.samples
                        ], dtype=bool)

                if subj_norm_cfg.mode == "baseline_logratio" and baseline_mask is None:
                    raise ConfigError(
                        "baseline_logratio requires baseline intervals; none found. "
                        "Set features.subject_normalization.mode='robust' explicitly."
                    )

                sn_norm = SubjectNormalizer(
                    mode=subj_norm_cfg.mode,
                    causal_prefix_windows=subj_norm_cfg.causal_prefix_windows,
                )
                normed_X, _ = sn_norm.transform(feat_ds.data, subj_keys, baseline_mask=baseline_mask)
                feat_ds = _dc_replace_sn(feat_ds, data=normed_X)
                subj_arr = np.asarray(subj_keys, dtype=object)
                for s_id in dict.fromkeys(subj_keys):
                    s_idxs = tuple(int(i) for i in np.flatnonzero(subj_arr == s_id))
                    ledger.record(
                        FitLedgerEntry(
                            fit_id=f"within_subj_{s_id}",
                            component_name=f"SubjectNormalizer({subj_norm_cfg.mode})",
                            operation_category=OperationCategory.WITHIN_SUBJECT_TRANSFORM,
                            experiment_id="pre_split",
                            protocol_id=str(config.evaluation.protocol_id or "auto"),
                            fold_id=-1,
                            train_sample_fingerprint=str(s_id),
                            train_sample_fingerprint_indices=s_idxs,
                            authorized=True,
                            executed=True,
                            reason="within_subject_only",
                        )
                    )

            # W1-03: Composite trial keys + label-consistency check for input-side trial aggregation
            if config.evaluation.aggregation_mode == "mean_feature" and req_rep == "tabular" and feat_ds.samples:
                from dataclasses import replace as _dc_replace_agg
                from emolab.eval.aggregation import aggregate_features

                eff_reducer = config.evaluation.aggregation_reducer
                t_keys_list = [_composite_trial_key(s) for s in feat_ds.samples]
                agg_f = aggregate_features(
                    feat_ds.data,
                    tuple(t_keys_list),
                    y=feat_ds.labels,
                    reducer=eff_reducer,
                    min_windows=config.evaluation.aggregation_min_windows,
                )
                f_idx = list(agg_f.first_indices)
                if eff_reducer == "mean":
                    new_names = tuple(f"{n}__mean" for n in feat_ds.feature_names)
                else:
                    new_names = tuple(f"{n}__mean" for n in feat_ds.feature_names) + tuple(f"{n}__std" for n in feat_ds.feature_names)
                feat_ds = _dc_replace_agg(
                    feat_ds,
                    data=agg_f.X,
                    samples=tuple(feat_ds.samples[i] for i in f_idx),
                    windows=tuple(feat_ds.windows[i] for i in f_idx) if feat_ds.windows else (),
                    labels=feat_ds.labels[f_idx] if feat_ds.labels is not None else None,
                    feature_names=new_names,
                )
                is_input_collapsed = True
                n_trials_after_aggregation = len(agg_f.trial_keys)
                aggregation_dropped_trials = len(agg_f.dropped_trials)

        elig = evaluate_model_eligibility(
            prepared_ds,
            registry=self.model_reg,
            has_tabular_features=(req_rep in {"tabular", "fusion"}),
            has_covariance=has_cov,
            has_tensor=(prepared_ds.representation_type != RepresentationType.PRE_EXTRACTED_FEATURES),
        )
        if req_rep == "fusion":
            model_elig = next((r for r in elig.results if r.model_id == model_id), None)
        else:
            model_elig = next(r for r in elig.results if r.model_id == model_id)
            if model_elig.status not in {ModelEligibilityStatus.ELIGIBLE, ModelEligibilityStatus.CONDITIONALLY_ELIGIBLE}:
                raise ModelCompatibilityError(
                    f"Model {model_id!r} is not eligible ({model_elig.status.value}): {model_elig.reason}"
                )

        # 3. Adaptive splitting & leakage-safe fold execution (Phases 6 & 7)
        split_ds = feat_ds if req_rep in {"tabular", "fusion"} else prepared_ds
        stim_fallback = bool(
            (prepared_ds.metadata or {}).get("stimulus_id_fallback_used")
            or (prepared_ds.metadata or {}).get("stimulus_id_missing")
        )
        if stim_fallback and str(config.evaluation.protocol_id or "").upper() == "P09":
            from emolab.splits.exceptions import SplitEligibilityError

            raise SplitEligibilityError(
                "Protocol P09 requires genuine shared stimulus_id; fallback per-recording IDs detected."
            )
        plan = self.split_sel.generate_splits(split_ds, config)

        cfg_fp = config_fingerprint(config)
        eff_run_id = run_id or short_id("run", {"ds": plan.manifest.dataset_fingerprint, "cfg": cfg_fp, "m": model_id}).replace("+", "_")
        base_runs = Path(runs_dir) if runs_dir else config.project.runs_dir
        run_dir = _validate_run_id(eff_run_id, base_runs)
        if (run_dir / "manifest.json").exists():
            raise FileExistsError(f"Run directory already exists (refusing silent overwrite): {run_dir}")

        if req_rep == "fusion":
            from emolab.models.riemannian import TangentSpaceCache

            X_model: Any = {
                "cov": cov_mats,
                "tab": feat_ds.data,
                "ts_cache": TangentSpaceCache(cov_mats),
            }
        elif req_rep == "covariance":
            X_model = cov_mats
        else:
            X_model = feat_ds.data
        y_model = split_ds.labels
        if y_model is None:
            raise ValueError("Labels are required for supervised evaluation")

        class_names = (
            split_ds.label_spec.class_names
            if split_ds.label_spec and split_ds.label_spec.class_names
            else tuple(f"class_{c}" for c in sorted(np.unique(y_model).tolist()))
        )

        nested_selections: list[dict[str, Any]] = []
        budget_failures: list[dict[str, Any]] = []
        fold_records: list[FoldEvaluationRecord] = []
        last_res = None

        all_groups = np.array([
            str(s.subject_id.value) if s.subject_id.state in {FieldState.KNOWN, FieldState.DECLARED} and s.subject_id.value else s.sample_id
            for s in split_ds.samples
        ]) if split_ds.samples else None

        if selection == "nested":
            from emolab.models import select_best_model_nested
            from sklearn.metrics import balanced_accuracy_score, f1_score

            score_fn = (
                (lambda yt, yp: float(f1_score(yt, yp, average="macro", zero_division=0)))
                if selection_metric == "macro_f1"
                else (lambda yt, yp: float(balanced_accuracy_score(yt, yp)))
            )
            eligible_same_rep = tuple(
                r.model_id
                for r in elig.results
                if r.status in {ModelEligibilityStatus.ELIGIBLE, ModelEligibilityStatus.CONDITIONALLY_ELIGIBLE}
                and self.model_reg.get_spec(r.model_id).required_representation == req_rep
            )
            sel_candidates = eligible_same_rep if eligible_same_rep else (model_id,)
            sel_ds = feat_ds if req_rep == "tabular" else split_ds
            if req_rep == "covariance":
                sel_ds = EEGDataset(
                    identity=split_ds.identity,
                    representation_type=split_ds.representation_type,
                    data=X_model,
                    axes=("trials", "channels", "channels"),
                    samples=split_ds.samples,
                    labels=y_model,
                    label_spec=split_ds.label_spec,
                )
        else:
            sel_candidates = (model_id,)
            sel_ds = feat_ds
            score_fn = None

        total_folds = len(plan.manifest.folds)
        eff_workers = min(int(config.evaluation.workers), os.cpu_count() or 1, total_folds) if selection == "fixed" else 1

        ckpt_mgr = None
        resumed_folds: dict[int, Any] = {}
        if config.checkpoint.enabled and selection == "fixed":
            from emolab.pipeline_streaming import FoldCheckpointManager

            ckpt_mgr = FoldCheckpointManager(
                run_dir,
                dataset_fingerprint=plan.manifest.dataset_fingerprint,
                config_fingerprint=cfg_fp,
                model_id=model_id,
                protocol_id=plan.manifest.protocol_id,
                total_folds=total_folds,
            )
            resumed_folds = ckpt_mgr.prepare_or_validate(resume=config.checkpoint.resume)
            if resumed_folds:
                _logger.info("Resuming from checkpoint: %d/%d folds already completed", len(resumed_folds), total_folds)

        def _exec_fold(fold_idx_and_b: tuple[int, Any]) -> tuple[int, Any, FitLedger, Optional[dict[str, Any]], Optional[dict[str, Any]]]:
            f_idx, b = fold_idx_and_b
            if b.fold_id in resumed_folds:
                rec_c = resumed_folds[b.fold_id]
                return f_idx, rec_c["fold_result"], FitLedger(), None, None
            if f_idx == 1 or f_idx == total_folds or f_idx % 50 == 0 or total_folds <= 100:
                _logger.info("Stage 3/4: Training fold [%d/%d] (model=%s)", f_idx, total_folds, model_id)
            fold_ledger = FitLedger() if eff_workers > 1 else ledger
            ctx = FoldContext(b, ledger=fold_ledger, dataset_fingerprint=plan.manifest.dataset_fingerprint, config_fingerprint=cfg_fp)
            fold_model_id = model_id
            nested_rec = None
            if selection == "nested" and score_fn is not None:
                n_inner = max(2, min(3, len(b.train_indices) // 2))
                sel_res = select_best_model_nested(
                    candidate_ids=sel_candidates,
                    dataset=sel_ds,
                    outer_ctx=ctx,
                    score_fn=score_fn,
                    representation=req_rep,
                    n_inner_splits=n_inner,
                    seed=config.evaluation.seed,
                    pipeline=self.train_pipe,
                )
                fold_model_id = sel_res.selected_model_id
                nested_rec = sel_res.model_dump(mode="json")
            try:
                f_res = self.train_pipe.fit_predict(
                    X=X_model,
                    y=y_model,
                    fold_ctx=ctx,
                    cfg=FoldTrainingConfig(
                        model_id=fold_model_id,
                        model_params=config.model.params if fold_model_id == model_id else {},
                        device=config.model.device,
                        seed=config.evaluation.seed,
                        max_train_seconds=config.model.max_train_seconds,
                        strict_budget=strict_budget,
                        checkpoint_dir=str(run_dir / "models" / "checkpoints") if req_rep == "tensor" else None,
                        reduce_dim=config.features.reduce_dim,
                        whiten=config.features.whiten,
                    ),
                    representation=req_rep,
                    groups=all_groups,
                )
            except TrainingBudgetExceeded as exc:
                return f_idx, None, fold_ledger, nested_rec, {"fold_id": b.fold_id, "aborted": True, **(exc.context or {})}  # type: ignore[return-value]
            if ckpt_mgr is not None:
                ckpt_mgr.save_fold(b.fold_id, {"fold_id": b.fold_id, "fold_result": f_res})
            b_fail = None
            if getattr(f_res, "time_budget_exceeded", False):
                b_fail = {
                    "fold_id": b.fold_id,
                    "model_id": f_res.model_id,
                    "training_seconds": f_res.training_seconds,
                    "max_train_seconds": config.model.max_train_seconds,
                    "aborted": False,
                }
            return f_idx, f_res, fold_ledger, nested_rec, b_fail

        if eff_workers > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                fold_outputs = list(pool.map(_exec_fold, enumerate(plan.manifest.folds, start=1)))
            fold_outputs.sort(key=lambda t: t[0])
            for _, _, fl, _, _ in fold_outputs:
                for entry in fl.entries:
                    ledger.record(entry)
        else:
            fold_outputs = [_exec_fold((fi, b)) for fi, b in enumerate(plan.manifest.folds, start=1)]

        for _, f_res, _, nested_rec, b_fail in fold_outputs:
            if nested_rec is not None:
                nested_selections.append(nested_rec)
            if b_fail is not None:
                budget_failures.append(b_fail)
            if f_res is None:
                continue
            last_res = f_res
            gids_list: list[str] = []
            for idx in f_res.test_indices:
                s = split_ds.samples[idx]
                if not plan.permitted_claim.exploratory_only:
                    if plan.manifest.protocol_id == "P02" and config.evaluation.group_key:
                        gk = config.evaluation.group_key
                        f_obj = getattr(s, gk)
                        g_val = f_obj.value if f_obj.state in {FieldState.KNOWN, FieldState.DECLARED} else None
                    elif plan.manifest.protocol_id == "P02" and s.group_id.state in {FieldState.KNOWN, FieldState.DECLARED}:
                        g_val = s.group_id.value
                    elif plan.manifest.protocol_id == "P08_STIMULUS_DISJOINT" or plan.manifest.protocol_id == "P08":
                        g_val = s.stimulus_id.value if s.stimulus_id.state in {FieldState.KNOWN, FieldState.DECLARED} else None
                    elif s.subject_id.state in {FieldState.KNOWN, FieldState.DECLARED}:
                        g_val = s.subject_id.value
                    else:
                        g_val = None
                    if not g_val:
                        raise ValueError(
                            f"Missing genuine group/subject identity on test sample {s.sample_id!r} "
                            f"for non-exploratory protocol {plan.manifest.protocol_id}"
                        )
                    gids_list.append(str(g_val))
                else:
                    gids_list.append(
                        str(s.subject_id.value)
                        if s.subject_id.state in {FieldState.KNOWN, FieldState.DECLARED} and s.subject_id.value
                        else s.sample_id
                    )
            gids = tuple(gids_list)
            stims = tuple(
                str(split_ds.samples[idx].stimulus_id.value)
                if split_ds.samples[idx].stimulus_id.state in {FieldState.KNOWN, FieldState.DECLARED}
                and split_ds.samples[idx].stimulus_id.value is not None
                else ""
                for idx in f_res.test_indices
            )
            eff_stims = stims if all(stims) else ()
            fold_records.append(FoldEvaluationRecord(
                fold_id=f_res.fold_id,
                sample_ids=f_res.test_sample_ids,
                group_ids=gids,
                stimulus_ids=eff_stims,
                y_true=f_res.y_true,
                y_pred=f_res.y_pred,
                y_proba=f_res.y_proba,
            ))

        if budget_failures and not fold_records:
            raise TrainingError(
                "All folds exceeded max_train_seconds; raise the budget or run without --strict-budget",
                context={"budget_failures": budget_failures},
            )

        # 4. Statistical Evaluation, Interpretation, Persistence & Reporting (Phase 9)
        _logger.info("Stage 4/4: Evaluating and writing reports to %s", run_dir)
        bundle = ModelEvaluationBundle(
            run_id=eff_run_id,
            dataset_id=split_ds.identity.dataset_id,
            dataset_fingerprint=plan.manifest.dataset_fingerprint,
            config_fingerprint=cfg_fp,
            model_id=model_id,
            model_family=spec.family,
            representation=req_rep,
            protocol_id=plan.manifest.protocol_id,
            class_names=class_names,
            seed=config.evaluation.seed,
            permitted_claim=plan.permitted_claim,
            folds=tuple(fold_records),
            model_params=config.model.params,
            is_repeated_split=(plan.manifest.protocol_id == "P05"),
        )
        trial_agg = None
        if config.evaluation.aggregation_mode not in {"none", "mean_feature"} and split_ds.samples and plan.manifest.protocol_id != "P05":
            yt_all, yp_all, ypr_all, sids_all, gids_all = bundle.pooled_arrays()
            sid_to_trial = {
                s.sample_id: _composite_trial_key(s)
                for s in split_ds.samples
            }
            trial_keys = tuple(sid_to_trial.get(sid, sid) for sid in sids_all)
            fold_of_list: list[int] = []
            for fr in fold_records:
                fold_of_list.extend([fr.fold_id] * len(fr.sample_ids))
            class_ids_tuple = tuple(sorted(int(c) for c in np.unique(yt_all).tolist()))
            try:
                trial_agg = aggregate_oof(
                    yt_all,
                    yp_all,
                    ypr_all,
                    trial_keys,
                    np.asarray(fold_of_list, dtype=int),
                    class_ids_tuple,
                    group_ids=gids_all,
                    mode=config.evaluation.aggregation_mode,
                    min_windows=config.evaluation.aggregation_min_windows,
                )
            except ValueError:
                trial_agg = None

        summary = self.eval_eng.evaluate_bundle(
            bundle,
            seed=config.evaluation.seed,
            trial_result=trial_agg,
            headline_unit=config.evaluation.headline_unit,
            n_windows_excluded=n_windows_excluded,
            is_input_collapsed=is_input_collapsed,
            n_trials_after_aggregation=n_trials_after_aggregation,
        )
        if trial_agg is not None and trial_agg.dropped_trials:
            aggregation_dropped_trials += len(trial_agg.dropped_trials)
        if aggregation_dropped_trials > 0:
            summary = summary.model_copy(update={"aggregation_dropped_trials": aggregation_dropped_trials})

        agg_diag = None
        if trial_agg is not None and summary.window_balanced_accuracy is not None and summary.trial_balanced_accuracy is not None:
            delta_agg = float(summary.trial_balanced_accuracy - summary.window_balanced_accuracy)
            mean_w = float(np.mean(trial_agg.n_windows_per_trial))
            agg_diag = {
                "window_bacc": float(summary.window_balanced_accuracy),
                "trial_bacc": float(summary.trial_balanced_accuracy),
                "delta": delta_agg,
                "mean_windows_per_trial": mean_w,
            }
            if delta_agg < 0.02 and mean_w >= 20.0:
                import warnings as _warn

                _warn.warn(
                    f"window posteriors are trial-correlated (delta={delta_agg:.4f}, mean_windows={mean_w:.1f}); "
                    "posterior averaging is not informative — use aggregation_mode='mean_feature'",
                    UserWarning,
                    stacklevel=2,
                )

        explanation: Optional[ExplanationResult] = None
        if req_rep == "tabular" and feat_ds.feature_names:
            try:
                explanation = self.interp_eng.explain_classical(last_res.fitted_model, feat_ds.feature_names, model_id=model_id)
            except ValueError:
                explanation = None

        # Persist run artifacts
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config").mkdir(exist_ok=True)
        (run_dir / "splits").mkdir(exist_ok=True)
        (run_dir / "preprocessing").mkdir(exist_ok=True)
        (run_dir / "config" / "resolved_config.json").write_text(
            json.dumps(serialize_config(config), indent=2), encoding="utf-8"
        )
        (run_dir / "splits" / "split_manifest.json").write_text(plan.manifest.to_json(), encoding="utf-8")
        from emolab.splits.grouping import resolve_groups
        from emolab.splits.leakage import run_leakage_checks

        grp_res = resolve_groups(split_ds, plan.manifest.enforced_disjoint_keys)
        leakage_reports = [
            {
                "fold_id": b.fold_id,
                **run_leakage_checks(split_ds, b, grp_res, ledger=ledger, raise_on_violation=False).model_dump(mode="json"),
            }
            for b in plan.manifest.folds
        ]
        (run_dir / "splits" / "leakage_report.json").write_text(
            json.dumps(leakage_reports, indent=2), encoding="utf-8"
        )
        (run_dir / "splits" / "fit_ledger.json").write_text(
            json.dumps([e.model_dump(mode="json") for e in ledger.entries], indent=2), encoding="utf-8"
        )
        if validation_evidence is not None:
            from emolab.ingest.adaptability_pipeline import AdaptabilityPipeline, DatasetValidationLevel

            ap = AdaptabilityPipeline()
            ev_rec = validation_evidence
            if leakage_reports and all(r.get("passed") for r in leakage_reports):
                ev_rec = ap.advance_validation_level(ev_rec, DatasetValidationLevel.L4_PROCESSING_COMPATIBILITY)
                if not ledger.rejected_entries() and len(ledger.entries) > 0:
                    ev_rec = ap.advance_validation_level(ev_rec, DatasetValidationLevel.L5_MODEL_COMPATIBILITY)
                    if summary.dataset_fingerprint and summary.config_fingerprint:
                        ev_rec = ap.advance_validation_level(ev_rec, DatasetValidationLevel.L6_SCIENTIFIC_EVALUATION)
            (run_dir / "validation_evidence.json").write_text(
                ev_rec.model_dump_json(indent=2), encoding="utf-8"
            )
        prep_payload = {
            "dataset_id": split_ds.identity.dataset_id,
            "dataset_fingerprint": plan.manifest.dataset_fingerprint,
            "config_fingerprint": cfg_fp,
            "powerline_hz": config.signal.powerline_hz,
            "applied_steps": list(prep_res.provenance.transformation_history) if prep_res is not None else list(stream_res.applied_steps if stream_res else ()),
            "planned_operations": [op.model_dump(mode="json") for op in prep_res.plan.operations] if prep_res is not None else [],
            "preprocessing_state": prepared_ds.preprocessing_state.model_dump(mode="json"),
            "provenance": prep_res.provenance.model_dump(mode="json") if prep_res is not None else (prepared_ds.provenance.model_dump(mode="json") if prepared_ds.provenance else None),
            "qc_report": prep_res.qc_report.model_dump(mode="json") if (prep_res is not None and prep_res.qc_report is not None) else None,
            "qc_exclusion_summary": qc_exclusion_summary,
        }
        (run_dir / "preprocessing" / "qc_report.json").write_text(
            json.dumps(prep_payload, indent=2, sort_keys=True), encoding="utf-8"
        )
        if inventory_report is not None:
            (run_dir / "dataset_inventory.json").write_text(
                inventory_report.model_dump_json(indent=2), encoding="utf-8"
            )
        (run_dir / "evaluation_bundle.json").write_text(bundle.model_dump_json(), encoding="utf-8")

        model_path = run_dir / "models" / f"{model_id}.joblib"
        ch_names = tuple(c.original_label for c in prepared_ds.channels)
        ch_types = tuple(c.channel_type for c in prepared_ds.channels)
        sfreq_val = (
            float(prepared_ds.sampling_frequency.value)
            if prepared_ds.sampling_frequency.state in {FieldState.KNOWN, FieldState.DECLARED} and prepared_ds.sampling_frequency.value is not None
            else None
        )
        units_val = (
            str(prepared_ds.units.value)
            if prepared_ds.units.state in {FieldState.KNOWN, FieldState.DECLARED} and prepared_ds.units.value is not None
            else None
        )
        artifact_policy = "last_outer_fold"
        artifact_model = last_res.fitted_model
        artifact_imputer = last_res.fitted_imputer
        artifact_scaler = last_res.fitted_scaler
        artifact_reducer = last_res.fitted_reducer
        artifact_fold_id = last_res.fold_id

        if config.output.refit_on_all_data:
            from sklearn.impute import SimpleImputer
            from sklearn.preprocessing import StandardScaler
            artifact_policy = "refit_all_data"
            artifact_fold_id = -1
            artifact_model = self.model_reg.create(model_id, **config.model.params)
            if req_rep == "tabular":
                artifact_imputer = SimpleImputer(strategy="median")
                X_refit = artifact_imputer.fit_transform(X_model)
                artifact_scaler = StandardScaler()
                X_refit = artifact_scaler.fit_transform(X_refit)
                artifact_model.fit(X_refit, y_model)
            elif req_rep == "covariance":
                artifact_imputer = None
                artifact_scaler = None
                artifact_model.fit(X_model, y_model)
            else:
                artifact_imputer = None
                artifact_scaler = None
                artifact_model.fit(X_model, y_model, device=config.model.device, seed=config.evaluation.seed)

        artifact_sha = save_model_artifact(
            model_path,
            model=artifact_model,
            imputer=artifact_imputer,
            scaler=artifact_scaler,
            reducer=artifact_reducer,
            write_sidecar=True,
            metadata=ModelArtifactMetadata(
                model_id=model_id,
                family=spec.family,
                representation=req_rep,
                eeg_representation=prepared_ds.representation_type.value,
                feature_names=feat_ds.feature_names,
                channel_names=ch_names,
                channel_types=ch_types,
                sampling_frequency_hz=sfreq_val,
                units=units_val,
                preprocessing_config=config.preprocessing.model_dump(mode="json"),
                feature_config=config.features.model_dump(mode="json"),
                signal_config={
                    "sfreq_hz": sfreq_val if sfreq_val is not None else config.signal.sfreq_hz,
                    "units": units_val if units_val is not None else config.signal.units,
                    "powerline_hz": config.signal.powerline_hz,
                    "channels": list(ch_names) if ch_names else list(config.signal.channels),
                    "channel_types": list(ch_types),
                },
                label_spec=split_ds.label_spec.model_dump(mode="json") if split_ds.label_spec else None,
                class_names=class_names,
                class_ids=split_ds.label_spec.class_ids if split_ds.label_spec else tuple(sorted(np.unique(y_model).tolist())),
                model_params=config.model.params,
                artifact_policy=artifact_policy,
                protocol_id=plan.manifest.protocol_id,
                fold_id=artifact_fold_id,
                dataset_fingerprint=plan.manifest.dataset_fingerprint,
                config_fingerprint=cfg_fp,
                aggregation_mode=config.evaluation.aggregation_mode,
                aggregation_min_windows=config.evaluation.aggregation_min_windows,
                aggregation_reducer=config.evaluation.aggregation_reducer,
                subject_normalization_mode=subj_norm_cfg.mode,
                subject_normalization_causal_prefix=subj_norm_cfg.causal_prefix_windows,
                evaluation_config=config.evaluation.model_dump(mode="json"),
            ),
        )

        pred_path: Optional[Path] = None
        if config.output.save_predictions:
            yt_out, yp, ypr, sids, _ = bundle.pooled_arrays()
            pred_path = self.pred_exp.export_csv(
                run_dir / "predictions" / "oof_predictions.csv",
                sample_ids=sids,
                y_pred=yp,
                class_names=class_names,
                y_proba=ypr,
                y_true=yt_out,
                allow_duplicate_ids=(plan.manifest.protocol_id == "P05"),
            )
        pooled_sids = tuple(sid for fr in fold_records for sid in fr.sample_ids)
        unique_stims = {
            str(s.stimulus_id.value)
            for s in split_ds.samples
            if s.stimulus_id.state in {FieldState.KNOWN, FieldState.DECLARED} and s.stimulus_id.value is not None
        }
        unique_subjs = {
            str(s.subject_id.value)
            for s in split_ds.samples
            if s.subject_id.state in {FieldState.KNOWN, FieldState.DECLARED} and s.subject_id.value is not None
        }
        extra_manifest: dict[str, Any] = {
            "subject_normalization": {
                "mode": subj_norm_cfg.mode,
                "causal_prefix_windows": subj_norm_cfg.causal_prefix_windows,
                "transductive": subj_norm_cfg.causal_prefix_windows is None,
            },
            "fold_accounting": {
                "expected_folds": total_folds,
                "executed_folds": len(fold_records),
                "pooled_n": len(pooled_sids),
                "unique_sample_ids": len(set(pooled_sids)),
                "n_trials_expected": n_trials_after_aggregation if is_input_collapsed else None,
            },
            "stimulus_cardinality": {
                "n_unique_stimuli": len(unique_stims),
                "n_unique_subjects": len(unique_subjs),
                "stimulus_id_fallback_used": stim_fallback,
            },
            "aggregation_dropped_trials": aggregation_dropped_trials,
            "skipped_cells_count": len(plan.manifest.skipped_cells),
            "skipped_cells": list(plan.manifest.skipped_cells),
            "streaming": (
                {
                    "subjects_processed": stream_res.subjects_processed,
                    "cache_hits": stream_res.cache_hits,
                    "cache_misses": stream_res.cache_misses,
                }
                if stream_res is not None
                else None
            ),
        }
        if agg_diag is not None:
            extra_manifest["aggregation_diagnostic"] = agg_diag
        if last_res.checkpoint_path:
            extra_manifest["dl_checkpoint"] = last_res.checkpoint_path
        if nested_selections:
            extra_manifest["nested_selection"] = {
                "metric": selection_metric,
                "candidates": list(sel_candidates),
                "folds": nested_selections,
            }
        if budget_failures:
            extra_manifest["budget_failures"] = budget_failures
        report_art = self.report_gen.write_run_reports(
            run_dir,
            summary,
            explanation=explanation,
            model_artifact_path=str(model_path.relative_to(run_dir).as_posix()),
            model_artifact_sha256=artifact_sha,
            artifact_policy=artifact_policy,
            extra_manifest=extra_manifest or None,
        )

        return RunResult(
            run_id=eff_run_id,
            run_dir=run_dir,
            model_id=model_id,
            representation_used=req_rep,
            eligibility_report=elig,
            evaluation_summary=summary,
            explanation=explanation,
            report_artifact=report_art,
            model_artifact_path=model_path,
            artifact_sha256=artifact_sha,
            predictions_path=pred_path,
        )

    def predict(
        self,
        model_artifact_path: str | Path,
        dataset: EEGDataset,
        *,
        out_csv: Optional[str | Path] = None,
        expected_sha256: Optional[str] = None,
        trusted_local: bool = False,
        allow_legacy_v1: bool = False,
    ) -> dict[str, Any]:
        """Run reproducible label-free inference using a persisted v2 (or explicit v1) model artifact."""
        bundle = load_model_artifact(
            model_artifact_path,
            expected_sha256=expected_sha256,
            trusted_local=trusted_local,
            allow_legacy_v1=allow_legacy_v1,
        )
        return self.predict_from_artifact(bundle, dataset, out_csv=out_csv)

    def predict_from_artifact(
        self,
        bundle: dict[str, Any],
        dataset: EEGDataset,
        *,
        out_csv: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        """Run reproducible label-free inference from an already-loaded model artifact bundle."""
        model = bundle["model"]
        imputer = bundle.get("imputer")
        scaler = bundle.get("scaler")
        reducer = bundle.get("reducer")
        meta = bundle["metadata"]
        art_ver = str(meta.get("artifact_version", "1.0.0"))

        cur_ds = dataset
        if art_ver == "2.0.0" and meta.get("eeg_representation") in {"continuous_eeg", "epoched_eeg"}:
            exp_eeg_rep = meta["eeg_representation"]
            if cur_ds.representation_type == RepresentationType.PRE_EXTRACTED_FEATURES:
                raise ModelCompatibilityError(
                    f"Model expects raw EEG ({exp_eeg_rep}) but received pre_extracted_features"
                )
            if cur_ds.representation_type == RepresentationType.CONTINUOUS_EEG and exp_eeg_rep != "continuous_eeg":
                # Allow continuous_eeg to be windowed into epoched_eeg via saved feature_config
                pass
            elif cur_ds.representation_type.value != exp_eeg_rep:
                raise ModelCompatibilityError(
                    f"Representation mismatch: model expects {exp_eeg_rep!r}, got {cur_ds.representation_type.value!r}"
                )

            # Validate sampling frequency, units, and exact channel names & ordering
            exp_sfreq = meta.get("sampling_frequency_hz")
            if exp_sfreq is not None and cur_ds.sampling_frequency.state in {FieldState.KNOWN, FieldState.DECLARED}:
                if float(cur_ds.sampling_frequency.value) != float(exp_sfreq):
                    raise ModelCompatibilityError(
                        f"Sampling frequency mismatch: model expects {exp_sfreq} Hz, got {cur_ds.sampling_frequency.value} Hz"
                    )
            exp_units = meta.get("units")
            if exp_units is not None and cur_ds.units.state in {FieldState.KNOWN, FieldState.DECLARED}:
                if str(cur_ds.units.value) != str(exp_units):
                    raise ModelCompatibilityError(
                        f"Physical units mismatch: model expects {exp_units!r}, got {cur_ds.units.value!r}"
                    )
            exp_chs = tuple(meta.get("channel_names") or ())
            actual_chs = tuple(c.original_label for c in cur_ds.channels)
            if exp_chs and actual_chs != exp_chs:
                raise ModelCompatibilityError(
                    f"Channel names/order mismatch: model expects {exp_chs}, got {actual_chs}"
                )
            exp_ch_types = tuple(meta.get("channel_types") or ())
            actual_ch_types = tuple(c.channel_type for c in cur_ds.channels)
            if exp_ch_types and actual_ch_types and len(exp_ch_types) == len(actual_ch_types):
                if actual_ch_types != exp_ch_types:
                    raise ModelCompatibilityError(
                        f"Channel types mismatch: model expects {exp_ch_types}, got {actual_ch_types}"
                    )

            # Replay training-time signal, preprocessing & windowing config
            sig_cfg_dict = dict(meta.get("signal_config") or {})
            prep_cfg_dict = dict(meta.get("preprocessing_config") or {})
            feat_cfg_dict = dict(meta.get("feature_config") or {})
            replay_sig = {
                "sfreq_hz": sig_cfg_dict.get("sfreq_hz", exp_sfreq),
                "units": sig_cfg_dict.get("units", exp_units),
                "powerline_hz": sig_cfg_dict.get("powerline_hz", 50.0) if "powerline_hz" in sig_cfg_dict else 50.0,
                "channels": sig_cfg_dict.get("channels", list(exp_chs)),
            }
            replay_cfg = EmolabConfig.model_validate({
                "signal": replay_sig,
                "preprocessing": prep_cfg_dict,
                "features": feat_cfg_dict,
            })
            win_cfg = None
            if cur_ds.representation_type == RepresentationType.CONTINUOUS_EEG:
                win_cfg = WindowingConfig(
                    window_sec=replay_cfg.features.window_sec,
                    overlap=replay_cfg.features.overlap,
                )
            cur_ds = self.prep_eng.run(
                cur_ds,
                replay_cfg,
                profile=PreprocessingProfile.P1_STANDARD_CONFIGURED,
                window_cfg=win_cfg,
            ).dataset
        elif art_ver == "2.0.0" and meta.get("eeg_representation") == "pre_extracted_features":
            if cur_ds.representation_type != RepresentationType.PRE_EXTRACTED_FEATURES:
                raise ModelCompatibilityError(
                    f"Model expects pre_extracted_features, got {cur_ds.representation_type.value!r}"
                )
            replay_cfg = None
        else:
            replay_cfg = None

        X = cur_ds.data
        agg_mode = str(meta.get("aggregation_mode", "none"))
        agg_min_win = int(meta.get("aggregation_min_windows", 1))
        agg_reducer = str(meta.get("aggregation_reducer", "mean_stats"))
        norm_mode = str(meta.get("subject_normalization_mode", "none"))
        norm_causal = meta.get("subject_normalization_causal_prefix")

        def _subj_keys_for(ds_obj: EEGDataset) -> tuple[str, ...]:
            return tuple(
                str(s.subject_id.value)
                if s.subject_id.state in {FieldState.KNOWN, FieldState.DECLARED} and s.subject_id.value
                else s.sample_id
                for s in ds_obj.samples
            )

        pred_samples = tuple(cur_ds.samples) if cur_ds.samples else ()
        if meta["representation"] == "tabular":
            if cur_ds.representation_type != RepresentationType.PRE_EXTRACTED_FEATURES:
                feat_ds, _ = self.feat_eng.extract_tabular(cur_ds, config=replay_cfg)
                X = feat_ds.data
                actual_names = feat_ds.feature_names
                sample_ds = feat_ds
            else:
                actual_names = cur_ds.feature_names
                sample_ds = cur_ds

            if norm_mode != "none" and sample_ds.samples:
                from emolab.features.subject_normalization import SubjectNormalizer

                X, _ = SubjectNormalizer(mode=norm_mode, causal_prefix_windows=norm_causal).transform(
                    X, _subj_keys_for(sample_ds)
                )

            if agg_mode == "mean_feature" and sample_ds.samples:
                from emolab.eval.aggregation import aggregate_features

                t_keys_pred = [_composite_trial_key(s) for s in sample_ds.samples]
                # Label consistency check skipped during prediction (labels unavailable)
                agg_p = aggregate_features(X, tuple(t_keys_pred), reducer=agg_reducer, min_windows=agg_min_win)
                X = agg_p.X
                if agg_reducer == "mean":
                    actual_names = tuple(f"{n}__mean" for n in actual_names)
                else:
                    actual_names = tuple(f"{n}__mean" for n in actual_names) + tuple(f"{n}__std" for n in actual_names)
                pred_samples = tuple(sample_ds.samples[i] for i in agg_p.first_indices)

            expected_names = tuple(meta.get("feature_names") or ())
            if expected_names and actual_names:
                if tuple(actual_names) != expected_names:
                    raise ModelCompatibilityError(
                        f"Feature schema/order mismatch: expected {expected_names}, got {tuple(actual_names)}"
                    )
            if imputer is not None:
                X = imputer.transform(X)
            if scaler is not None:
                X = scaler.transform(X)
            if reducer is not None:
                X = reducer.transform(X)
        elif meta["representation"] == "covariance":
            cov_res = self.feat_eng.extract_covariance(cur_ds)
            if not cov_res.valid:
                raise CovarianceValidationError(
                    f"Prediction covariance matrices failed strict SPD validation at indices {cov_res.invalid_indices}"
                )
            cov_x = cov_res.matrices
            if cur_ds.samples:
                from emolab.models.riemannian import per_subject_recenter

                cov_x = per_subject_recenter(cov_x, _subj_keys_for(cur_ds))
            X = cov_x
        elif meta["representation"] == "fusion":
            cov_res = self.feat_eng.extract_covariance(cur_ds)
            if not cov_res.valid:
                raise CovarianceValidationError(
                    f"Prediction covariance matrices failed strict SPD validation at indices {cov_res.invalid_indices}"
                )
            cov_x = cov_res.matrices
            if cur_ds.samples:
                from emolab.models.riemannian import per_subject_recenter

                cov_x = per_subject_recenter(cov_x, _subj_keys_for(cur_ds))
            feat_ds, _ = self.feat_eng.extract_tabular(cur_ds, config=replay_cfg)
            tab_x = feat_ds.data
            if norm_mode != "none" and feat_ds.samples:
                from emolab.features.subject_normalization import SubjectNormalizer

                tab_x, _ = SubjectNormalizer(mode=norm_mode, causal_prefix_windows=norm_causal).transform(
                    tab_x, _subj_keys_for(feat_ds)
                )
            if imputer is not None:
                tab_x = imputer.transform(tab_x)
            if scaler is not None:
                tab_x = scaler.transform(tab_x)
            if reducer is not None:
                tab_x = reducer.transform(tab_x)
            X = {"cov": cov_x, "tab": tab_x}

        y_pred = model.predict(X)
        y_proba = model.predict_proba(X) if model.spec.supports_proba else None
        sids = tuple(s.sample_id for s in pred_samples) if pred_samples else tuple(f"sample_{i}" for i in range(X.shape[0]))
        saved_cnames = tuple(meta.get("class_names") or ())
        class_names = saved_cnames if saved_cnames else tuple(f"class_{c}" for c in model.classes_.tolist())
        saved_cids = tuple(meta.get("class_ids") or ())
        if saved_cnames and saved_cids and len(saved_cnames) == len(saved_cids):
            id_to_name = dict(zip(saved_cids, saved_cnames))
            decoded_labels = [id_to_name.get(int(v), str(v)) for v in y_pred.tolist()]
        else:
            decoded_labels = [class_names[int(v)] if 0 <= int(v) < len(class_names) else str(v) for v in y_pred.tolist()]

        if out_csv is not None:
            self.pred_exp.export_csv(out_csv, sample_ids=sids, y_pred=y_pred, class_names=class_names, y_proba=y_proba)

        return {
            "model_id": meta["model_id"],
            "n_samples": len(sids),
            "sample_ids": sids,
            "y_pred": y_pred,
            "decoded_labels": decoded_labels,
            "y_proba": y_proba,
        }

    def run_protocol_matrix(
        self,
        config: EmolabConfig,
        *,
        dataset: Optional[EEGDataset] = None,
        protocols: tuple[str, ...] = ("P01", "P09"),
        runs_dir: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        """Run multiple evaluation protocols on the same dataset and enforce claim_gate (ACC-03)."""
        per_proto: dict[str, dict[str, Any]] = {}
        for proto in protocols:
            p_cfg = config.model_copy(
                update={"evaluation": config.evaluation.model_copy(update={"protocol_id": proto})}
            )
            res = self.run(p_cfg, dataset=dataset, runs_dir=runs_dir)
            ev = res.evaluation_summary
            per_proto[proto] = {
                "run_id": res.run_id,
                "trial_bacc": ev.trial_balanced_accuracy if ev.trial_balanced_accuracy is not None else ev.headline_balanced_accuracy,
                "window_bacc": ev.window_balanced_accuracy,
                "stimulus_confounded": ev.permitted_claim.stimulus_confounded,
                "claim_level": ev.permitted_claim.claim_level.value,
            }
        best_proto = min(per_proto.keys(), key=lambda p: per_proto[p]["trial_bacc"])
        headline_val = per_proto[best_proto]["trial_bacc"]
        gate_passed = not bool(per_proto[best_proto]["stimulus_confounded"])
        if config.evaluation.claim_gate == "strict" and not gate_passed:
            from emolab.splits.exceptions import ClaimGovernanceError

            raise ClaimGovernanceError(
                f"Strict claim_gate failed: headline protocol {best_proto!r} is stimulus_confounded"
            )
        return {
            "headline_protocol": best_proto,
            "headline_trial_balanced_accuracy": headline_val,
            "per_protocol": per_proto,
            "claim_gate": {
                "rule": "headline = min over required_protocols",
                "passed": gate_passed,
                "reason": "ok" if gate_passed else f"{best_proto} is stimulus_confounded",
            },
        }
