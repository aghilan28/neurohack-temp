"""Configurable prediction and competition submission exporter."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict


class SubmissionSchema(BaseModel):
    model_config = ConfigDict(frozen=True)

    id_column: str = "sample_id"
    prediction_column: str = "predicted_label"
    include_probabilities: bool = True
    probability_prefix: str = "prob_"
    required_columns: tuple[str, ...] = ()


class PredictionExporter:
    """Exports predictions with preserved sample identities (works without y_true)."""

    def export_csv(
        self,
        path: str | Path,
        *,
        sample_ids: tuple[str, ...],
        y_pred: np.ndarray,
        class_names: tuple[str, ...],
        y_proba: Optional[np.ndarray] = None,
        schema: Optional[SubmissionSchema] = None,
        overwrite: bool = False,
    ) -> Path:
        sc = schema or SubmissionSchema()
        if len(sample_ids) != len(y_pred):
            raise ValueError(f"sample_ids ({len(sample_ids)}) != y_pred ({len(y_pred)})")
        if y_proba is not None and y_proba.shape != (len(sample_ids), len(class_names)):
            raise ValueError(f"y_proba shape {y_proba.shape} != ({len(sample_ids)}, {len(class_names)})")

        target = Path(path)
        if target.exists() and not overwrite:
            raise FileExistsError(f"Prediction file already exists (refusing silent overwrite): {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        headers = [sc.id_column, sc.prediction_column]
        if sc.include_probabilities and y_proba is not None:
            headers.extend(f"{sc.probability_prefix}{c}" for c in class_names)

        for req in sc.required_columns:
            if req not in headers:
                raise ValueError(f"SubmissionSchema required_column {req!r} missing from export headers {headers}")

        with open(target, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(headers)
            for i, sid in enumerate(sample_ids):
                pred_label = class_names[int(y_pred[i])]
                row: list[Any] = [sid, pred_label]
                if sc.include_probabilities and y_proba is not None:
                    row.extend(round(float(p), 6) for p in y_proba[i])
                w.writerow(row)
        return target

    def export_json(
        self,
        path: str | Path,
        *,
        sample_ids: tuple[str, ...],
        y_pred: np.ndarray,
        class_names: tuple[str, ...],
        model_id: str,
        dataset_id: str,
        y_proba: Optional[np.ndarray] = None,
        overwrite: bool = False,
    ) -> Path:
        if len(sample_ids) != len(y_pred):
            raise ValueError(f"sample_ids ({len(sample_ids)}) != y_pred ({len(y_pred)})")
        target = Path(path)
        if target.exists() and not overwrite:
            raise FileExistsError(f"Prediction file already exists (refusing silent overwrite): {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        records = []
        for i, sid in enumerate(sample_ids):
            rec: dict[str, Any] = {
                "sample_id": sid,
                "predicted_class_index": int(y_pred[i]),
                "predicted_label": class_names[int(y_pred[i])],
            }
            if y_proba is not None:
                rec["probabilities"] = {c: round(float(y_proba[i, j]), 6) for j, c in enumerate(class_names)}
            records.append(rec)
        target.write_text(
            json.dumps({"model_id": model_id, "dataset_id": dataset_id, "predictions": records}, indent=2),
            encoding="utf-8",
        )
        return target
