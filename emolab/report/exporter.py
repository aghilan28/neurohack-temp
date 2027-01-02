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


def _validate_prediction_inputs(
    sample_ids: tuple[str, ...],
    y_pred: np.ndarray,
    class_names: tuple[str, ...],
    y_proba: Optional[np.ndarray],
    *,
    allow_duplicate_ids: bool = False,
) -> None:
    if len(sample_ids) != len(y_pred):
        raise ValueError(f"sample_ids ({len(sample_ids)}) != y_pred ({len(y_pred)})")
    if not allow_duplicate_ids and len(set(sample_ids)) != len(sample_ids):
        raise ValueError("sample_ids must be unique")
    if not class_names:
        raise ValueError("class_names must not be empty")
    yp_arr = np.asarray(y_pred)
    if yp_arr.ndim != 1:
        raise ValueError(f"y_pred must be 1-D, got shape {yp_arr.shape}")
    for i, val in enumerate(yp_arr):
        if isinstance(val, (bool, np.bool_)):
            raise ValueError(f"y_pred[{i}]={val!r} is boolean, expected integer class index")
        iv = int(val)
        if float(val) != float(iv) or iv < 0 or iv >= len(class_names):
            raise ValueError(
                f"y_pred[{i}]={val!r} is out of valid class index range [0, {len(class_names) - 1}]"
            )
    if y_proba is not None:
        pr = np.asarray(y_proba, dtype=np.float64)
        if pr.shape != (len(sample_ids), len(class_names)):
            raise ValueError(f"y_proba shape {pr.shape} != ({len(sample_ids)}, {len(class_names)})")
        if not np.all(np.isfinite(pr)):
            raise ValueError("y_proba must contain only finite values")
        if np.any(pr < -1e-6) or not np.allclose(pr.sum(axis=1), 1.0, atol=1e-3):
            raise ValueError("y_proba rows must be non-negative probabilities summing to 1.0")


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
        y_true: Optional[np.ndarray] = None,
        schema: Optional[SubmissionSchema] = None,
        overwrite: bool = False,
        allow_duplicate_ids: bool = False,
    ) -> Path:
        sc = schema or SubmissionSchema()
        _validate_prediction_inputs(sample_ids, y_pred, class_names, y_proba, allow_duplicate_ids=allow_duplicate_ids)
        if y_true is not None and len(y_true) != len(sample_ids):
            raise ValueError(f"y_true ({len(y_true)}) != sample_ids ({len(sample_ids)})")

        headers = [sc.id_column]
        if y_true is not None:
            headers.append("y_true")
        headers.append(sc.prediction_column)
        if sc.include_probabilities and y_proba is not None:
            headers.extend(f"{sc.probability_prefix}{c}" for c in class_names)

        for req in sc.required_columns:
            if req not in headers:
                raise ValueError(f"SubmissionSchema required_column {req!r} missing from export headers {headers}")

        target = Path(path)
        if target.exists() and not overwrite:
            raise FileExistsError(f"Prediction file already exists (refusing silent overwrite): {target}")
        target.parent.mkdir(parents=True, exist_ok=True)

        with open(target, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(headers)
            for i, sid in enumerate(sample_ids):
                pred_label = class_names[int(y_pred[i])]
                row: list[Any] = [sid]
                if y_true is not None:
                    yt_v = int(y_true[i])
                    row.append(class_names[yt_v] if 0 <= yt_v < len(class_names) else str(yt_v))
                row.append(pred_label)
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
        allow_duplicate_ids: bool = False,
    ) -> Path:
        _validate_prediction_inputs(sample_ids, y_pred, class_names, y_proba, allow_duplicate_ids=allow_duplicate_ids)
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
