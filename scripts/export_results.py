from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path


def main() -> None:
    src = Path("runs/w2_faced_expA_moments_only")
    dst = Path("results/final_p09")
    dst.mkdir(parents=True, exist_ok=True)
    for rel in ["evaluation_report.json", "evaluation_report.md", "manifest.json", "folds.csv"]:
        if (src / rel).exists():
            shutil.copy2(src / rel, dst / rel)
    for sub in ["predictions/oof_predictions.csv", "splits/split_manifest.json"]:
        if (src / sub).exists():
            shutil.copy2(src / sub, dst / Path(sub).name)

    rows = []
    for p in sorted(Path("runs").glob("w2_*/evaluation_report.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        ci = d.get("bootstrap_ci") or {}
        rows.append(
            {
                "run": p.parent.name,
                "model": d.get("model_id"),
                "unit": d.get("headline_unit"),
                "headline_bacc": d.get("headline_balanced_accuracy"),
                "subject_macro": d.get("subject_macro_balanced_accuracy"),
                "stimulus_macro": d.get("stimulus_macro_balanced_accuracy"),
                "ci_low": ci.get("ci_low"),
                "ci_high": ci.get("ci_high"),
                "n_trials": d.get("n_trials"),
                "claim_level": d.get("claim_level"),
            }
        )

    if rows:
        with open("results/wave2_summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        lines = [
            "| Run | Model | Unit | Headline BAcc | Subject Macro | Stimulus Macro | 95% CI | n_trials | Claim Level |",
            "|---|---|---|---:|---:|---:|---|---:|---|",
        ]
        for r in rows:
            ci_s = f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}]" if r["ci_low"] is not None else "N/A"
            lines.append(
                f"| {r['run']} | {r['model']} | {r['unit']} | {r['headline_bacc']:.4f} | "
                f"{r['subject_macro']:.4f} | {r['stimulus_macro']:.4f} | {ci_s} | {r['n_trials']} | {r['claim_level']} |"
            )
        Path("results/wave2_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Exported {len(rows)} Wave 2 runs and final_p09 artifacts to results/.")


if __name__ == "__main__":
    main()
