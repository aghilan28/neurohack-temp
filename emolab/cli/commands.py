"""Complete Phase 9 + Phase 10 CLI command handlers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from emolab.config import load_config
from emolab.eval import EvaluationEngine, ModelEvaluationBundle, compare_models
from emolab.ingest import IngestionService, SemanticMapping, semantic_mapping_from_config
from emolab.models import load_model_artifact, read_artifact_sidecar
from emolab.pipeline import NeuroVisionPipeline
from emolab.report import PredictionExporter, ReportGenerator


_mapping_from_config = semantic_mapping_from_config


def _load_bundle(run_dir: Path) -> ModelEvaluationBundle:
    bundle_p = run_dir / "evaluation_bundle.json"
    if not bundle_p.exists():
        raise FileNotFoundError(f"Missing evaluation_bundle.json in {run_dir}")
    return ModelEvaluationBundle.model_validate_json(bundle_p.read_text(encoding="utf-8"))


def cmd_inspect(
    dataset_path: str | Path,
    *,
    full: bool = False,
    draft_profile: Optional[str | Path] = None,
) -> dict:
    svc = IngestionService()
    if full or draft_profile is not None:
        rep = svc.inspect_full(dataset_path, include_draft_profile=True)
        if draft_profile is not None:
            svc.write_draft_profile(dataset_path, draft_profile)
        return rep.model_dump(mode="json")
    profile = svc.inspect(dataset_path)
    return profile.model_dump()


def cmd_validate(config_path: str | Path, *, profile_path: Optional[str | Path] = None) -> dict:
    cfg = load_config(config_path, require_dataset_path=True)
    svc = IngestionService()
    if profile_path is not None:
        res = svc.ingest_with_profile(cfg.dataset.path, profile_path=profile_path, config=cfg, mapping=_mapping_from_config(cfg))
        return {
            "config_valid": True,
            "profile_confirmed": True,
            "dataset_path": str(cfg.dataset.path),
            "validation_evidence": res.validation_evidence.model_dump(mode="json"),
        }
    proposal = svc.validate(cfg.dataset.path, config=cfg)
    out = {"config_valid": True, "dataset_path": str(cfg.dataset.path), "mapping_proposal": proposal.model_dump()}
    if cfg.dataset.path is not None and Path(cfg.dataset.path).is_dir():
        from emolab.ingest.inventory import validate_bids_eeg_inventory

        inv = validate_bids_eeg_inventory(
            cfg.dataset.path,
            expected_subjects=cfg.dataset.expected_subjects,
            target_field=cfg.labels.target_field,
            label_mapping=cfg.labels.mapping,
            fail_on_incomplete=(cfg.dataset.expected_subjects is not None),
        )
        out["inventory_summary"] = {
            "dataset_name": inv.dataset_name,
            "dataset_version": inv.dataset_version,
            "expected_subjects": inv.expected_subjects,
            "discovered_subjects": len(inv.discovered_subjects),
            "valid_subjects": len(inv.valid_subjects),
            "missing_subjects": list(inv.missing_subjects),
            "malformed_recordings": len(inv.malformed_recordings),
            "unique_stimuli": len(inv.unique_stimuli),
            "sampling_frequencies_hz": list(inv.sampling_frequencies_hz),
            "channel_counts": list(inv.channel_counts),
            "valid": inv.valid,
        }
    return out


def cmd_run(
    config_path: str | Path,
    *,
    run_id: Optional[str] = None,
    profile_path: Optional[str | Path] = None,
    selection: str = "fixed",
    selection_metric: str = "balanced_accuracy",
    strict_budget: bool = False,
) -> dict:
    cfg = load_config(config_path, require_dataset_path=True)
    mapping = _mapping_from_config(cfg)
    dataset_override = None
    validation_ev = None
    if profile_path is not None:
        adapt_res = IngestionService().ingest_with_profile(
            cfg.dataset.path,
            profile_path=profile_path,
            config=cfg,
            mapping=mapping,
        )
        dataset_override = adapt_res.normalization.dataset
        validation_ev = adapt_res.validation_evidence

    pipe = NeuroVisionPipeline()
    if cfg.evaluation.required_protocols:
        mat = pipe.run_protocol_matrix(
            cfg,
            dataset=dataset_override,
            protocols=cfg.evaluation.required_protocols,
        )
        if cfg.evaluation.claim_gate == "strict" and not mat["claim_gate"]["passed"]:
            from emolab.splits.exceptions import ClaimGovernanceError

            raise ClaimGovernanceError(
                f"Headline protocol failed strict claim_gate: {mat['claim_gate'].get('reason', 'stimulus_confounded')}"
            )
        return mat

    res = pipe.run(
        cfg,
        dataset=dataset_override,
        mapping=None if dataset_override is not None else mapping,
        run_id=run_id,
        selection=selection,
        selection_metric=selection_metric,
        validation_evidence=validation_ev,
        strict_budget=strict_budget,
    )
    ev = res.evaluation_summary
    headline_bacc = ev.headline_balanced_accuracy if ev.pooled_is_oof else ev.mean_fold_balanced_accuracy
    headline_src = ev.headline_unit if ev.pooled_is_oof else "mean_fold"
    if ev.permitted_claim.stimulus_confounded:
        import sys as _sys

        print(
            f"WARNING: Protocol {ev.protocol_id} is stimulus-confounded — do not present as stimulus-generalising.",
            file=_sys.stderr,
        )
    return {
        "run_id": res.run_id,
        "run_dir": str(res.run_dir),
        "model_id": res.model_id,
        "protocol_id": ev.protocol_id,
        "balanced_accuracy": headline_bacc,
        "headline_balanced_accuracy": headline_bacc,
        "headline_unit": ev.headline_unit,
        "headline_metric_source": headline_src,
        "window_balanced_accuracy": ev.window_balanced_accuracy,
        "trial_balanced_accuracy": ev.trial_balanced_accuracy,
        "subject_macro_balanced_accuracy": ev.subject_macro_balanced_accuracy,
        "stimulus_macro_balanced_accuracy": ev.stimulus_macro_balanced_accuracy,
        "n_trials": ev.n_trials,
        "pooled_is_oof": ev.pooled_is_oof,
        "mean_fold_balanced_accuracy": ev.mean_fold_balanced_accuracy,
        "std_fold_balanced_accuracy": ev.std_fold_balanced_accuracy,
        "pooled_oof_balanced_accuracy": ev.pooled_metrics.balanced_accuracy if ev.pooled_is_oof else None,
        "claim_level": ev.permitted_claim.claim_level.value,
        "stimulus_confounded": ev.permitted_claim.stimulus_confounded,
    }


def cmd_predict(
    model_path: str | Path,
    dataset_path: str | Path,
    *,
    config_path: Optional[str | Path] = None,
    profile_path: Optional[str | Path] = None,
    out_csv: Optional[str | Path] = None,
    trusted_sha256: Optional[str] = None,
    allow_untrusted_artifact: bool = False,
    trust_run_sidecar: bool = False,
) -> dict:
    """Run CLI prediction; requires explicit trust via ``--trusted-sha256``, ``--trust-run-sidecar``, or ``--allow-untrusted-artifact``."""
    from emolab.models.exceptions import ArtifactSecurityError

    cfg = load_config(config_path) if config_path else None
    eff_sha = trusted_sha256
    if eff_sha is None and trust_run_sidecar:
        sidecar_sha = read_artifact_sidecar(model_path)
        if sidecar_sha is None:
            raise ArtifactSecurityError(
                f"No .sha256 sidecar found for --trust-run-sidecar: {model_path}",
                context={"path": str(model_path)},
            )
        m_path = Path(model_path).resolve()
        manifest_p = m_path.parent.parent / "manifest.json"
        if not manifest_p.exists():
            raise ArtifactSecurityError(
                f"Run manifest.json not found to anchor --trust-run-sidecar: {manifest_p}",
                context={"path": str(model_path), "manifest_path": str(manifest_p)},
            )
        try:
            manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ArtifactSecurityError(
                f"Corrupt run manifest.json at {manifest_p}: {exc}",
                context={"path": str(model_path), "manifest_path": str(manifest_p)},
            ) from exc
        if not isinstance(manifest, dict):
            raise ArtifactSecurityError(f"Invalid manifest.json structure at {manifest_p}")
        rel_model = m_path.relative_to(manifest_p.parent).as_posix()
        manifest_sha = manifest.get("model_artifact_sha256") or (manifest.get("files") or {}).get(rel_model)
        if not isinstance(manifest_sha, str) or manifest_sha.strip().lower() != sidecar_sha.lower():
            raise ArtifactSecurityError(
                f"Run manifest.json digest does not match .sha256 sidecar for {m_path}",
                context={"sidecar_sha256": sidecar_sha, "manifest_sha256": manifest_sha},
            )
        eff_sha = manifest_sha.strip().lower()

    bundle = load_model_artifact(
        model_path,
        expected_sha256=eff_sha,
        trusted_local=allow_untrusted_artifact,
    )
    meta = bundle.get("metadata", {})
    if cfg is not None:
        mapping = _mapping_from_config(cfg)
    else:
        fnames = tuple(meta.get("feature_names") or ())
        mapping = SemanticMapping(feature_columns=fnames) if fnames else None
    if profile_path is not None:
        ds = IngestionService().ingest_with_profile(
            dataset_path,
            profile_path=profile_path,
            config=cfg,
            mapping=mapping,
        ).normalization.dataset
    else:
        ds = IngestionService().ingest(dataset_path, config=cfg, mapping=mapping, require_labels=False).dataset
    out = NeuroVisionPipeline().predict_from_artifact(bundle, ds, out_csv=out_csv)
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
    p_insp.add_argument("--full", action="store_true", help="Emit full Phase 2 inspection report and draft profile")
    p_insp.add_argument("--draft-profile", default=None, help="Write reviewable draft YAML profile to path")

    p_val = sub.add_parser("validate", help="Validate config and dataset mapping")
    p_val.add_argument("config_path")
    p_val.add_argument("--profile", default=None, help="Confirmed YAML dataset profile path")

    p_run = sub.add_parser("run", help="Run full NeuroVision pipeline from YAML config")
    p_run.add_argument("config_path")
    p_run.add_argument("--run-id", default=None)
    p_run.add_argument("--profile", default=None, help="Confirmed YAML dataset profile path")
    p_run.add_argument("--selection", choices=["fixed", "nested"], default="fixed", help="Model selection strategy")
    p_run.add_argument("--selection-metric", choices=["balanced_accuracy", "macro_f1"], default="balanced_accuracy")
    p_run.add_argument(
        "--strict-budget",
        action="store_true",
        help="Abort the run when a fold exceeds max_train_seconds (default: record and continue)",
    )

    p_pred = sub.add_parser("predict", help="Run inference with a saved model artifact")
    p_pred.add_argument("model_path")
    p_pred.add_argument("dataset_path")
    p_pred.add_argument("--config", default=None)
    p_pred.add_argument("--profile", default=None, help="Confirmed YAML dataset profile path")
    p_pred.add_argument("--out", default=None)
    p_pred.add_argument("--trusted-sha256", default=None)
    p_pred.add_argument("--allow-untrusted-artifact", action="store_true")
    p_pred.add_argument("--trust-run-sidecar", action="store_true")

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
    # BLK-24: honour the user's project.log_level, falling back to process defaults.
    cfg_path = getattr(args, "config_path", None)
    try:
        from emolab.config import configure_logging, get_settings

        cfg_level = load_config(cfg_path).project.log_level if cfg_path else get_settings().log_level
        configure_logging(cfg_level or get_settings().log_level)
    except Exception:
        from emolab.config import configure_logging, get_settings

        configure_logging(get_settings().log_level)
    try:
        if args.command == "inspect":
            print(json.dumps(cmd_inspect(args.dataset_path, full=args.full, draft_profile=args.draft_profile), indent=2))
        elif args.command == "validate":
            print(json.dumps(cmd_validate(args.config_path, profile_path=args.profile), indent=2))
        elif args.command == "run":
            print(json.dumps(cmd_run(
                args.config_path,
                run_id=args.run_id,
                profile_path=args.profile,
                selection=args.selection,
                selection_metric=args.selection_metric,
                strict_budget=args.strict_budget,
            ), indent=2))
        elif args.command == "predict":
            print(json.dumps(cmd_predict(
                args.model_path,
                args.dataset_path,
                config_path=args.config,
                profile_path=args.profile,
                out_csv=args.out,
                trusted_sha256=args.trusted_sha256,
                allow_untrusted_artifact=args.allow_untrusted_artifact,
                trust_run_sidecar=args.trust_run_sidecar,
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
