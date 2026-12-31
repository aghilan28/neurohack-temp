"""Phase 9 end-to-end integration test: Splits -> Models -> Evaluation -> Interpretation -> Report."""

from __future__ import annotations

import numpy as np

from emolab.contracts import DatasetIdentity, EEGDataset, Field, RepresentationType, SampleRef
from emolab.eval import EvaluationEngine, FoldEvaluationRecord, ModelEvaluationBundle
from emolab.interpret import InterpretationEngine
from emolab.models import FoldTrainingConfig, FoldTrainingPipeline
from emolab.report import PredictionExporter, ReportGenerator
from emolab.splits import AdaptiveSplitSelector, FoldContext, ProtocolID


def test_end_to_end_phase6_7_to_phase9_reporting(tmp_path):
    rng = np.random.default_rng(99)
    samples = tuple(
        SampleRef(sample_id=f"s_{i}", subject_id=Field.known(f"S{i // 4}"), session_id=Field.known("ses1"), trial_id=Field.known(f"t{i}"))
        for i in range(16)
    )
    ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="p9_e2e", dataset_version="v1"),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=rng.standard_normal((16, 4)),
        axes=("samples", "features"),
        feature_names=("f1", "f2", "f3", "f4"),
        samples=samples,
        labels=np.array([i % 2 for i in range(16)], dtype=int),
    )

    plan = AdaptiveSplitSelector().generate_splits(ds, protocol_id=ProtocolID.P01_LOSO)
    pipe = FoldTrainingPipeline()
    fold_records = []
    last_model = None

    for b in plan.manifest.folds:
        res = pipe.fit_predict(X=ds.data, y=ds.labels, fold_ctx=FoldContext(b), cfg=FoldTrainingConfig(model_id="L1_LOGREG"))
        last_model = res.fitted_model
        gids = tuple(ds.samples[idx].subject_id.value for idx in res.test_indices)
        fold_records.append(FoldEvaluationRecord(
            fold_id=res.fold_id,
            sample_ids=res.test_sample_ids,
            group_ids=gids,
            y_true=res.y_true,
            y_pred=res.y_pred,
            y_proba=res.y_proba,
        ))

    bundle = ModelEvaluationBundle(
        run_id="run_p9_e2e",
        dataset_id=ds.identity.dataset_id,
        dataset_fingerprint=plan.manifest.dataset_fingerprint,
        model_id="L1_LOGREG",
        model_family="classical",
        representation="tabular",
        protocol_id="P01",
        class_names=("neg", "pos"),
        permitted_claim=plan.permitted_claim,
        folds=tuple(fold_records),
    )
    summary = EvaluationEngine().evaluate_bundle(bundle, n_boot=20, n_permutations=10)
    exp = InterpretationEngine().explain_classical(last_model, ds.feature_names)
    art = ReportGenerator().write_run_reports(tmp_path / "run_p9_e2e", summary, explanation=exp)
    assert (tmp_path / "run_p9_e2e" / "evaluation_report.md").exists()
    assert "folds.csv" in art.files

    _, yp, ypr, sids, _ = bundle.pooled_arrays()
    pred_csv = PredictionExporter().export_csv(tmp_path / "preds.csv", sample_ids=sids, y_pred=yp, class_names=("neg", "pos"), y_proba=ypr)
    assert pred_csv.exists()
