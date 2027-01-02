"""Structured JSON, CSV, and Markdown report generation with provenance."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict

from emolab.eval import EvaluationSummary
from emolab.interpret import ExplanationResult
from emolab.tracking import canonical_json, full_sha256_file


class ReportArtifact(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_dir: str
    files: dict[str, str]  # filename -> 64-char SHA-256


class ReportGenerator:
    """Generates immutable, reproducible JSON/CSV/Markdown evaluation reports."""

    def generate_json_payload(
        self,
        summary: EvaluationSummary,
        *,
        explanation: Optional[ExplanationResult] = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": summary.run_id,
            "model_id": summary.model_id,
            "protocol_id": summary.protocol_id,
            "dataset_id": summary.dataset_id,
            "dataset_fingerprint": summary.dataset_fingerprint,
            "config_fingerprint": summary.config_fingerprint,
            "claim_level": summary.permitted_claim.claim_level.value,
            "stimulus_confounded": summary.permitted_claim.stimulus_confounded,
            "permitted_claim": summary.permitted_claim.model_dump(),
            "pooled_metrics": summary.pooled_metrics.model_dump(),
            "pooled_is_oof": summary.pooled_is_oof,
            "is_repeated_split": summary.is_repeated_split,
            "mean_fold_balanced_accuracy": summary.mean_fold_balanced_accuracy,
            "std_fold_balanced_accuracy": summary.std_fold_balanced_accuracy,
            "window_balanced_accuracy": summary.window_balanced_accuracy,
            "trial_balanced_accuracy": summary.trial_balanced_accuracy,
            "subject_macro_balanced_accuracy": summary.subject_macro_balanced_accuracy,
            "stimulus_macro_balanced_accuracy": summary.stimulus_macro_balanced_accuracy,
            "headline_unit": summary.headline_unit,
            "headline_balanced_accuracy": summary.headline_balanced_accuracy,
            "n_trials": summary.n_trials,
            "n_windows_excluded": summary.n_windows_excluded,
            "aggregation_dropped_trials": summary.aggregation_dropped_trials,
            "evaluation_warnings": list(summary.evaluation_warnings),
            "bootstrap_ci": summary.bootstrap_ci.model_dump() if summary.bootstrap_ci else None,
            "permutation_test": summary.permutation_test.model_dump() if summary.permutation_test else None,
            "error_analysis": summary.error_analysis.model_dump(),
            "explanation": explanation.model_dump() if explanation else None,
        }
        return payload

    def generate_markdown(
        self,
        summary: EvaluationSummary,
        *,
        explanation: Optional[ExplanationResult] = None,
    ) -> str:
        claim = summary.permitted_claim
        pm = summary.pooled_metrics
        win_line = (
            f"{summary.window_balanced_accuracy}"
            if summary.window_balanced_accuracy is not None
            else "N/A — input collapsed to trials"
        )
        lines = [
            f"# NeuroVision Evaluation Report — `{summary.run_id}`",
            "",
            f"- **Model:** `{summary.model_id}` | **Protocol:** `{summary.protocol_id}`",
            f"- **Dataset:** `{summary.dataset_id}` (`{summary.dataset_fingerprint[:16]}...`)",
            f"- **Permitted Claim Level:** `{claim.claim_level.value}` (Exploratory Only: `{claim.exploratory_only}`)",
            f"- **Allowed Axes:** `{list(claim.allowed_axes)}` | **Prohibited:** `{list(claim.prohibited_claims)}`",
            "",
            "## Aggregate Pooled Metrics",
            f"- Headline ({summary.headline_unit}): `{summary.headline_balanced_accuracy}`",
            f"- Trial-level balanced accuracy: `{summary.trial_balanced_accuracy}` (n_trials={summary.n_trials})",
            f"- Trials dropped (< min_windows): `{summary.aggregation_dropped_trials}`",
            f"- Subject-macro balanced accuracy: `{summary.subject_macro_balanced_accuracy}`",
            f"- Stimulus-macro balanced accuracy: `{summary.stimulus_macro_balanced_accuracy}`",
            f"- Window-level balanced accuracy: `{win_line}`",
            f"- Accuracy: `{pm.accuracy}` | Balanced Accuracy: `{pm.balanced_accuracy}` | Macro-F1: `{pm.macro_f1}`",
            f"- Cohen's Kappa: `{pm.cohen_kappa}` | MCC: `{pm.mcc}` | AUROC: `{pm.auroc}` | AUPRC: `{pm.auprc}`",
        ]
        if summary.bootstrap_ci:
            ci = summary.bootstrap_ci
            lines.append(
                f"- Group Bootstrap CI ({ci.confidence_level*100:.0f}%): `{ci.point_estimate}` [{ci.ci_low}, {ci.ci_high}] (supported={ci.supported})"
            )
        if summary.permutation_test:
            pt = summary.permutation_test
            lines.append(f"- Permutation Test: `p={pt.p_value}` (`n={pt.n_permutations}`, supported={pt.supported})")
        if claim.warnings:
            lines.extend(["", "## Scientific Limitations & Warnings"] + [f"- {w}" for w in claim.warnings])
        if explanation:
            lines.extend([
                "",
                f"## Interpretation (`{explanation.method}` — {explanation.importance_type})",
                f"- Causal Claim Permitted: `{explanation.causal_claim_permitted}`",
            ])
            for c in explanation.artifact_caveats:
                lines.append(f"- Caveat: {c}")
        return "\n".join(lines) + "\n"

    def write_run_reports(
        self,
        run_dir: str | Path,
        summary: EvaluationSummary,
        *,
        explanation: Optional[ExplanationResult] = None,
        overwrite: bool = False,
        model_artifact_path: Optional[str] = None,
        model_artifact_sha256: Optional[str] = None,
        artifact_policy: Optional[str] = None,
        extra_manifest: Optional[dict[str, Any]] = None,
    ) -> ReportArtifact:
        out_dir = Path(run_dir)
        manifest_p = out_dir / "manifest.json"
        json_p = out_dir / "evaluation_report.json"
        existing_manifest: dict[str, Any] = {}
        if manifest_p.exists():
            if json_p.exists() and not overwrite:
                raise FileExistsError(f"Run directory already contains evaluation_report.json (refusing silent overwrite): {out_dir}")
            try:
                parsed = json.loads(manifest_p.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ValueError(f"Corrupt manifest.json in {out_dir}: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError(f"Invalid manifest.json structure in {out_dir}")
            existing_manifest = parsed
        out_dir.mkdir(parents=True, exist_ok=True)

        eff_model_path = model_artifact_path or existing_manifest.get("model_artifact_path")
        eff_model_sha = model_artifact_sha256 or existing_manifest.get("model_artifact_sha256")
        eff_artifact_policy = artifact_policy or existing_manifest.get("artifact_policy")

        files_sha: dict[str, str] = {}

        # 1. JSON report
        json_p = out_dir / "evaluation_report.json"
        payload = self.generate_json_payload(summary, explanation=explanation)
        json_p.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")

        # 2. Markdown report
        md_p = out_dir / "evaluation_report.md"
        md_p.write_text(self.generate_markdown(summary, explanation=explanation), encoding="utf-8")

        # 3. Fold metrics CSV
        folds_p = out_dir / "folds.csv"
        with open(folds_p, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["fold_id", "n_samples", "accuracy", "balanced_accuracy", "macro_f1", "auroc"])
            for idx, fm in enumerate(summary.fold_metrics):
                w.writerow([idx, fm.n_samples, fm.accuracy, fm.balanced_accuracy, fm.macro_f1, fm.auroc])

        # Hash all run files inside out_dir (excluding manifest.json)
        for p in sorted(out_dir.rglob("*")):
            if p.is_file() and p != manifest_p:
                rel = p.relative_to(out_dir).as_posix()
                files_sha[rel] = full_sha256_file(p)

        if eff_model_path and eff_model_sha and eff_model_path not in files_sha:
            files_sha[eff_model_path] = eff_model_sha

        # 4. Manifest
        manifest_payload: dict[str, Any] = {
            "run_id": summary.run_id,
            "model_id": summary.model_id,
            "protocol_id": summary.protocol_id,
            "claim_level": summary.permitted_claim.claim_level.value,
            "exploratory_only": summary.permitted_claim.exploratory_only,
            "files": files_sha,
        }
        if eff_model_path:
            manifest_payload["model_artifact_path"] = eff_model_path
        if eff_model_sha:
            manifest_payload["model_artifact_sha256"] = eff_model_sha
        if eff_artifact_policy:
            manifest_payload["artifact_policy"] = eff_artifact_policy
        for k in ("dl_checkpoint",):
            if k in existing_manifest and k not in (extra_manifest or {}):
                manifest_payload[k] = existing_manifest[k]
        if extra_manifest:
            manifest_payload.update(extra_manifest)
        manifest_p.write_text(canonical_json(manifest_payload), encoding="utf-8")
        files_sha["manifest.json"] = full_sha256_file(manifest_p)
        return ReportArtifact(run_dir=str(out_dir), files=files_sha)
