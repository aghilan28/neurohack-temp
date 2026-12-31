"""Complete Phase 9 + Phase 10 CLI command handlers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from emolab.config import EmolabConfig, load_config
from emolab.eval import EvaluationEngine, ModelEvaluationBundle, compare_models
from emolab.ingest import IngestionService, SemanticMapping
from emolab.models import load_model_artifact, read_artifact_sidecar
from emolab.pipeline import NeuroVisionPipeline
from emolab.report import PredictionExporter, ReportGenerator


def _mapping_from_config(cfg: EmolabConfig) -> SemanticMapping:
    return SemanticMapping(
        subject_field=cfg.metadata.subject_field,
        session_field=cfg.metadata.session_field,
        trial_field=cfg.metadata.trial_field,
        stimulus_field=cfg.metadata.stimulus_field,
        group_field=cfg.metadata.group_field,
        label_field=cfg.labels.target_field,
        label_mapping=cfg.labels.mapping,
        class_names=cfg.labels.class_names,
        feature_columns=cfg.metadata.feature_columns,
        array_key=cfg.dataset.array_key,
        label_key=cfg.dataset.label_key,
        subject_key=cfg.dataset.subject_key,
        session_key=cfg.dataset.session_key,
        trial_key=cfg.dataset.trial_key,
        stimulus_key=cfg.dataset.stimulus_key,
        group_key=cfg.dataset.group_key,
        sidecar_path=cfg.dataset.sidecar_path,
        require_labels=cfg.dataset.require_labels,
        sampling_frequency_hz=cfg.signal.sfreq_hz,
        units=cfg.signal.units,
        channel_labels=cfg.signal.channels,
    )


def _load_bundle(run_dir: Path) -> ModelEvaluationBundle:
    bundle_p = run_dir / "evaluation_bundle.json"
    if not bundle_p.exists():
        raise FileNotFoundError(f"Missing evaluation_bundle.json in {run_dir}")
    return ModelEvaluationBundle.model_validate_json(bundle_p.read_text(encoding="utf-8"))


def cmd_inspect(dataset_path: str | Path) -> dict:
    profile = IngestionService().inspect(dataset_path)
    return profile.model_dump()


def cmd_validate(config_path: str | Path) -> dict:
    cfg = load_config(config_path, require_dataset_path=True)
    proposal = IngestionService().validate(cfg.dataset.path, config=cfg)
    return {"config_valid": True, "dataset_path": str(cfg.dataset.path), "mapping_proposal": proposal.model_dump()}


def cmd_run(config_path: str | Path, *, run_id: Optional[str] = None) -> dict:
    cfg = load_config(config_path, require_dataset_path=True)
    mapping = _mapping_from_config(cfg)
    res = NeuroVisionPipeline().run(cfg, mapping=mapping, run_id=run_id)
    ev = res.evaluation_summary
    headline_bacc = ev.pooled_metrics.balanced_accuracy if ev.pooled_is_oof else ev.mean_fold_balanced_accuracy
    headline_src = "pooled_oof" if ev.pooled_is_oof else "mean_fold"
    return {
        "run_id": res.run_id,
        "run_dir": str(res.run_dir),
        "model_id": res.model_id,
        "balanced_accuracy": headline_bacc,
        "headline_balanced_accuracy": headline_bacc,
        "headline_metric_source": headline_src,
        "pooled_is_oof": ev.pooled_is_oof,
        "mean_fold_balanced_accuracy": ev.mean_fold_balanced_accuracy,
        "std_fold_balanced_accuracy": ev.std_fold_balanced_accuracy,
        "pooled_oof_balanced_accuracy": ev.pooled_metrics.balanced_accuracy if ev.pooled_is_oof else None,
        "claim_level": ev.permitted_claim.claim_level.value,
    }


def cmd_predict(
    model_path: str | Path,
    dataset_path: str | Path,
    *,
    config_path: Optional[str | Path] = None,
    out_csv: Optional[str | Path] = None,
    trusted_sha256: Optional[str] = None,
    allow_untrusted_artifact: bool = False,
) -> dict:
    """Run CLI prediction; verifies run-local ``.sha256`` sidecar when no explicit trust flag is set.

    Note: A co-located ``.sha256`` sidecar provides run-local integrity metadata,
    not an independent cryptographic trust anchor for externally supplied artifacts.
    """
    cfg = load_config(config_path) if config_path else None
    eff_sha = trusted_sha256
    if eff_sha is None and not allow_untrusted_artifact:
        eff_sha = read_artifact_sidecar(model_path)

    meta = load_model_artifact(
        model_path,
        expected_sha256=eff_sha,
        trusted_local=allow_untrusted_artifact,
    ).get("metadata", {})
    if cfg is not None:
        mapping = _mapping_from_config(cfg)
    else:
        fnames = tuple(meta.get("feature_names") or ())
        mapping = SemanticMapping(feature_columns=fnames) if fnames else None
    ing = IngestionService().ingest(dataset_path, config=cfg, mapping=mapping)
    out = NeuroVisionPipeline().predict(
        model_path,
        ing.dataset,
        out_csv=out_csv,
        expected_sha256=eff_sha,
        trusted_local=allow_untrusted_artifact,
    )
    return {
        "model_id": out["model_id"],
        "n_samples": out["n_samples"],
        "predictions": out["y_pred"].tolist(),
        "decoded_labels": out["decoded_labels"],
    }


def cmd_evaluate(run_dir: str | Path, *, n_boot: int = 200, n_permutations: int = 0) -> dict:
    rdir = Path(run_dir)
    bundle = _load_bundle(rdir)
    summary = EvaluationEngine().evaluate_bundle(bundle, n_boot=n_boot, n_permutations=n_permutations)
    return summary.model_dump()


def cmd_compare(run_dirs: list[str | Path], *, metric_name: str = "balanced_accuracy") -> dict:
    if len(run_dirs) != 2:
        raise ValueError(f"compare requires exactly 2 run directories, got {len(run_dirs)}")
    bundles = [_load_bundle(Path(d)) for d in run_dirs]
    res = compare_models(bundles[0], bundles[1], metric_name=metric_name)
    return res.model_dump()


def cmd_report(run_dir: str | Path, *, overwrite: bool = False) -> dict:
    rdir = Path(run_dir)
    bundle = _load_bundle(rdir)
    summary = EvaluationEngine().evaluate_bundle(bundle)
    artifact = ReportGenerator().write_run_reports(rdir, summary, overwrite=overwrite)
    return artifact.model_dump()


def cmd_export_predictions(
    run_dir: str | Path,
    out_path: str | Path,
    *,
    fmt: str = "csv",
) -> Path:
    rdir = Path(run_dir)
    bundle = _load_bundle(rdir)
    _, yp, ypr, sids, _ = bundle.pooled_arrays()
    exp = PredictionExporter()
    if fmt == "json":
        return exp.export_json(
            out_path,
            sample_ids=sids,
            y_pred=yp,
            class_names=bundle.class_names,
            model_id=bundle.model_id,
            dataset_id=bundle.dataset_id,
            y_proba=ypr,
        )
    return exp.export_csv(
        out_path,
        sample_ids=sids,
        y_pred=yp,
        class_names=bundle.class_names,
        y_proba=ypr,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="emolab", description="NeuroVision EEG Emotion Classification CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_insp = sub.add_parser("inspect", help="Inspect a dataset path")
    p_insp.add_argument("dataset_path")

    p_val = sub.add_parser("validate", help="Validate config and dataset mapping")
    p_val.add_argument("config_path")

    p_run = sub.add_parser("run", help="Run full NeuroVision pipeline from YAML config")
    p_run.add_argument("config_path")
    p_run.add_argument("--run-id", default=None)

    p_pred = sub.add_parser("predict", help="Run inference with a saved model artifact")
    p_pred.add_argument("model_path")
    p_pred.add_argument("dataset_path")
    p_pred.add_argument("--config", default=None)
    p_pred.add_argument("--out", default=None)
    p_pred.add_argument("--trusted-sha256", default=None)
    p_pred.add_argument("--allow-untrusted-artifact", action="store_true")

    p_eval = sub.add_parser("evaluate", help="Evaluate a saved run directory")
    p_eval.add_argument("run_dir")
    p_eval.add_argument("--n-boot", type=int, default=200)
    p_eval.add_argument("--n-permutations", type=int, default=0)

    p_cmp = sub.add_parser("compare", help="Compare exactly two compatible run directories")
    p_cmp.add_argument("run_dirs", nargs="+", help="Exactly 2 run directories to compare")
    p_cmp.add_argument("--metric", default="balanced_accuracy")

    p_rep = sub.add_parser("report", help="Generate JSON/CSV/Markdown reports for a run directory")
    p_rep.add_argument("run_dir")
    p_rep.add_argument("--overwrite", action="store_true")

    p_exp = sub.add_parser("export-predictions", help="Export predictions from a run directory")
    p_exp.add_argument("run_dir")
    p_exp.add_argument("--out", required=True)
    p_exp.add_argument("--format", choices=["csv", "json"], default="csv")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "inspect":
            print(json.dumps(cmd_inspect(args.dataset_path), indent=2))
        elif args.command == "validate":
            print(json.dumps(cmd_validate(args.config_path), indent=2))
        elif args.command == "run":
            print(json.dumps(cmd_run(args.config_path, run_id=args.run_id), indent=2))
        elif args.command == "predict":
            print(json.dumps(cmd_predict(
                args.model_path,
                args.dataset_path,
                config_path=args.config,
                out_csv=args.out,
                trusted_sha256=args.trusted_sha256,
                allow_untrusted_artifact=args.allow_untrusted_artifact,
            ), indent=2))
        elif args.command == "evaluate":
            print(json.dumps(cmd_evaluate(args.run_dir, n_boot=args.n_boot, n_permutations=args.n_permutations), indent=2))
        elif args.command == "compare":
            print(json.dumps(cmd_compare(args.run_dirs, metric_name=args.metric), indent=2))
        elif args.command == "report":
            print(json.dumps(cmd_report(args.run_dir, overwrite=args.overwrite), indent=2))
        elif args.command == "export-predictions":
            out = cmd_export_predictions(args.run_dir, args.out, fmt=args.format)
            print(str(out))
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 2
