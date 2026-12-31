"""Phase 9 unit tests for PredictionExporter, SubmissionSchema, and CLI commands."""

from __future__ import annotations

import json
import numpy as np
import pytest

from emolab.cli import cmd_evaluate, cmd_export_predictions, cmd_report
from emolab.eval import FoldEvaluationRecord, ModelEvaluationBundle
from emolab.report import PredictionExporter, SubmissionSchema
from emolab.splits import ClaimLevel, PermittedClaim


def test_prediction_export_and_cli_handlers(tmp_path):
    sids = ("s0", "s1", "s2")
    yp = np.array([0, 1, 0])
    ypr = np.array([[0.8, 0.2], [0.1, 0.9], [0.7, 0.3]])

    exp = PredictionExporter()
    csv_p = exp.export_csv(tmp_path / "preds.csv", sample_ids=sids, y_pred=yp, class_names=("neg", "pos"), y_proba=ypr)
    assert "sample_id,predicted_label,prob_neg,prob_pos" in csv_p.read_text(encoding="utf-8")

    json_p = exp.export_json(tmp_path / "preds.json", sample_ids=sids, y_pred=yp, class_names=("neg", "pos"), model_id="L1", dataset_id="ds", y_proba=ypr)
    assert json.loads(json_p.read_text(encoding="utf-8"))["predictions"][1]["predicted_label"] == "pos"

    with pytest.raises(ValueError):
        exp.export_csv(
            tmp_path / "bad.csv",
            sample_ids=sids,
            y_pred=yp,
            class_names=("neg", "pos"),
            schema=SubmissionSchema(required_columns=("missing_col",)),
        )

    # CLI handlers against saved evaluation_bundle.json
    run_dir = tmp_path / "run_cli"
    run_dir.mkdir()
    bundle = ModelEvaluationBundle(
        run_id="run_cli",
        dataset_id="ds_cli",
        dataset_fingerprint="a" * 64,
        model_id="L1_LOGREG",
        model_family="classical",
        representation="tabular",
        protocol_id="P01",
        class_names=("neg", "pos"),
        permitted_claim=PermittedClaim(
            requested_protocol="P01",
            executed_protocol="P01",
            claim_level=ClaimLevel.SUBJECT_GENERALIZATION,
            allowed_axes=("subject_id",),
            prohibited_claims=(),
        ),
        folds=(FoldEvaluationRecord(fold_id=0, sample_ids=sids, group_ids=("G0", "G1", "G2"), y_true=np.array([0, 1, 0]), y_pred=yp, y_proba=ypr),),
    )
    (run_dir / "evaluation_bundle.json").write_text(bundle.model_dump_json(), encoding="utf-8")

    eval_out = cmd_evaluate(run_dir, n_boot=10)
    assert eval_out["pooled_metrics"]["accuracy"] == 1.0
    rep_out = cmd_report(run_dir)
    assert "manifest.json" in rep_out["files"]
    exp_out = cmd_export_predictions(run_dir, tmp_path / "cli_preds.csv")
    assert exp_out.exists()
