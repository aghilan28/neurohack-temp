"""Central end-to-end NeuroVision application orchestrator (Phase 10)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from emolab.config import EmolabConfig, serialize_config
from emolab.contracts import EEGDataset, FieldState, RepresentationType
from emolab.eval import (
    EvaluationEngine,
    EvaluationSummary,
    FoldEvaluationRecord,
    ModelEvaluationBundle,
)
from emolab.features import FeatureEngine
from emolab.ingest import IngestionService, SemanticMapping
from emolab.interpret import ExplanationResult, InterpretationEngine
from emolab.models import (
    EligibilityReport,
    FoldTrainingConfig,
    FoldTrainingPipeline,
    ModelArtifactMetadata,
    ModelCompatibilityError,
    ModelEligibilityStatus,
    create_default_model_registry,
    evaluate_model_eligibility,
    load_model_artifact,
    save_model_artifact,
)
from emolab.prep import PreprocessingEngine, PreprocessingProfile, WindowingConfig
from emolab.report import PredictionExporter, ReportArtifact, ReportGenerator
from emolab.splits import AdaptiveSplitSelector, FitLedger, FoldContext
from emolab.tracking import config_fingerprint, short_id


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
    predictions_path: Path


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
    ) -> RunResult:
        """Execute the full NeuroVision pipeline into an immutable ``runs/<run_id>/`` directory."""
        if dataset is None:
            src = source or config.dataset.path
            if src is None:
                raise ValueError("Either dataset, source, or config.dataset.path must be provided")
            ing = self.ingest_svc.ingest(src, config=config, mapping=mapping)
            cur_ds = ing.dataset
        else:
            cur_ds = dataset

        # 1. Preprocessing & optional windowing (Phase 4)
        win_cfg = None
        if cur_ds.representation_type == RepresentationType.CONTINUOUS_EEG:
            win_cfg = WindowingConfig(
                window_sec=config.features.window_sec,
                overlap=config.features.overlap,
            )
        prep_res = self.prep_eng.run(
            cur_ds,
            config,
            profile=PreprocessingProfile.P1_STANDARD_CONFIGURED,
            window_cfg=win_cfg,
        )
        prepared_ds = prep_res.dataset

        # 2. Check model eligibility & representation routing (Phase 8)
        model_id = config.model.model_id
        spec = self.model_reg.get_spec(model_id)
        req_rep = spec.required_representation  # "tabular" | "covariance" | "tensor"

        has_cov = False
        cov_res = None
        if req_rep == "covariance":
            cov_res = self.feat_eng.extract_covariance(prepared_ds)
            has_cov = cov_res.valid
            feat_ds = prepared_ds
        elif req_rep == "tabular":
            feat_ds, _ = self.feat_eng.extract_tabular(prepared_ds, config=config)
        else:
            feat_ds = prepared_ds

        elig = evaluate_model_eligibility(
            prepared_ds,
            registry=self.model_reg,
            has_tabular_features=(req_rep == "tabular"),
            has_covariance=has_cov,
            has_tensor=(prepared_ds.representation_type != RepresentationType.PRE_EXTRACTED_FEATURES),
        )
        model_elig = next(r for r in elig.results if r.model_id == model_id)
        if model_elig.status not in {ModelEligibilityStatus.ELIGIBLE, ModelEligibilityStatus.CONDITIONALLY_ELIGIBLE}:
            raise ModelCompatibilityError(
                f"Model {model_id!r} is not eligible ({model_elig.status.value}): {model_elig.reason}"
            )

        # 3. Adaptive splitting & leakage-safe fold execution (Phases 6 & 7)
        split_ds = feat_ds if req_rep == "tabular" else prepared_ds
        plan = self.split_sel.generate_splits(split_ds, config)

        cfg_fp = config_fingerprint(config)
        eff_run_id = run_id or short_id("run", {"ds": plan.manifest.dataset_fingerprint, "cfg": cfg_fp, "m": model_id})
        base_runs = Path(runs_dir) if runs_dir else config.project.runs_dir
        run_dir = base_runs / eff_run_id
        if (run_dir / "manifest.json").exists():
            raise FileExistsError(f"Run directory already exists (refusing silent overwrite): {run_dir}")

        X_model = cov_res.matrices if req_rep == "covariance" else feat_ds.data
        y_model = split_ds.labels
        if y_model is None:
            raise ValueError("Labels are required for supervised evaluation")

        class_names = (
            split_ds.label_spec.class_names
            if split_ds.label_spec and split_ds.label_spec.class_names
            else tuple(f"class_{c}" for c in sorted(np.unique(y_model).tolist()))
        )

        ledger = FitLedger()
        fold_records: list[FoldEvaluationRecord] = []
        last_res = None

        for b in plan.manifest.folds:
            ctx = FoldContext(b, ledger=ledger, dataset_fingerprint=plan.manifest.dataset_fingerprint, config_fingerprint=cfg_fp)
            f_res = self.train_pipe.fit_predict(
                X=X_model,
                y=y_model,
                fold_ctx=ctx,
                cfg=FoldTrainingConfig(model_id=model_id, model_params=config.model.params),
                representation=req_rep,
            )
            last_res = f_res
            gids = tuple(
                split_ds.samples[idx].subject_id.value or split_ds.samples[idx].sample_id
                if split_ds.samples[idx].subject_id.state in {FieldState.KNOWN, FieldState.DECLARED}
                else split_ds.samples[idx].sample_id
                for idx in f_res.test_indices
            )
            fold_records.append(FoldEvaluationRecord(
                fold_id=f_res.fold_id,
                sample_ids=f_res.test_sample_ids,
                group_ids=gids,
                y_true=f_res.y_true,
                y_pred=f_res.y_pred,
                y_proba=f_res.y_proba,
            ))

        # 4. Statistical Evaluation, Interpretation, Persistence & Reporting (Phase 9)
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
        )
        summary = self.eval_eng.evaluate_bundle(bundle, seed=config.evaluation.seed)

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
        (run_dir / "config" / "resolved_config.json").write_text(
            json.dumps(serialize_config(config), indent=2), encoding="utf-8"
        )
        (run_dir / "splits" / "split_manifest.json").write_text(plan.manifest.to_json(), encoding="utf-8")
        (run_dir / "evaluation_bundle.json").write_text(bundle.model_dump_json(), encoding="utf-8")

        model_path = run_dir / "models" / f"{model_id}.joblib"
        save_model_artifact(
            model_path,
            model=last_res.fitted_model,
            imputer=last_res.fitted_imputer,
            scaler=last_res.fitted_scaler,
            metadata=ModelArtifactMetadata(
                model_id=model_id,
                family=spec.family,
                representation=req_rep,
                feature_names=feat_ds.feature_names,
                protocol_id=plan.manifest.protocol_id,
                fold_id=last_res.fold_id,
                dataset_fingerprint=plan.manifest.dataset_fingerprint,
                config_fingerprint=cfg_fp,
            ),
        )

        _, yp, ypr, sids, _ = bundle.pooled_arrays()
        pred_path = self.pred_exp.export_csv(
            run_dir / "predictions" / "oof_predictions.csv",
            sample_ids=sids,
            y_pred=yp,
            class_names=class_names,
            y_proba=ypr,
        )
        report_art = self.report_gen.write_run_reports(run_dir, summary, explanation=explanation)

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
            predictions_path=pred_path,
        )

    def predict(
        self,
        model_artifact_path: str | Path,
        dataset: EEGDataset,
        *,
        out_csv: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        """Run label-free inference using a persisted Phase 7/10 model artifact."""
        bundle = load_model_artifact(model_artifact_path)
        model = bundle["model"]
        imputer = bundle.get("imputer")
        scaler = bundle.get("scaler")
        meta = bundle["metadata"]

        X = dataset.data
        if meta["representation"] == "tabular":
            if dataset.representation_type != RepresentationType.PRE_EXTRACTED_FEATURES:
                feat_ds, _ = self.feat_eng.extract_tabular(dataset)
                X = feat_ds.data
            if imputer is not None:
                X = imputer.transform(X)
            if scaler is not None:
                X = scaler.transform(X)
        elif meta["representation"] == "covariance":
            X = self.feat_eng.extract_covariance(dataset).matrices

        y_pred = model.predict(X)
        y_proba = model.predict_proba(X) if model.spec.supports_proba else None
        sids = tuple(s.sample_id for s in dataset.samples) if dataset.samples else tuple(f"sample_{i}" for i in range(X.shape[0]))
        class_names = tuple(f"class_{c}" for c in model.classes_.tolist())

        if out_csv is not None:
            self.pred_exp.export_csv(out_csv, sample_ids=sids, y_pred=y_pred, class_names=class_names, y_proba=y_proba)

        return {
            "model_id": meta["model_id"],
            "n_samples": len(sids),
            "sample_ids": sids,
            "y_pred": y_pred,
            "y_proba": y_proba,
        }
