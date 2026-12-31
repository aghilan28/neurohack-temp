"""Classification metrics engine wrapping foundation.evaluation.metrics and scikit-learn."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from foundation.evaluation.metrics import compute_metrics as foundation_compute_metrics
from foundation.evaluation.metrics import confusion_matrix as foundation_confusion_matrix

from .exceptions import MetricValidationError


class ClassificationMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    n_samples: int
    class_names: tuple[str, ...]
    accuracy: float
    balanced_accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    cohen_kappa: Optional[float] = None
    mcc: Optional[float] = None
    auroc: Optional[float] = None
    auprc: Optional[float] = None
    log_loss_val: Optional[float] = None
    brier_score: Optional[float] = None
    confusion_matrix: tuple[tuple[int, ...], ...]
    per_class: dict[str, dict[str, Any]]
    warnings: tuple[str, ...] = ()


def balanced_accuracy_from_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute balanced accuracy from confusion-matrix per-class recalls without sklearn warnings."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    n_cls = int(max(yt.max(initial=0), yp.max(initial=0)) + 1)
    cm = np.asarray(foundation_confusion_matrix(yt, yp, n_cls), dtype=np.float64)
    row_sums = cm.sum(axis=1)
    present_mask = row_sums > 0
    return float(np.mean(np.diag(cm)[present_mask] / row_sums[present_mask])) if present_mask.any() else 0.0


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    y_proba: Optional[np.ndarray] = None,
    class_names: tuple[str, ...],
) -> ClassificationMetrics:
    """Compute binary/multiclass metrics without fabricating undefined probability scores."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    k = len(class_names)
    if yt.ndim != 1 or yp.ndim != 1 or yt.size != yp.size or yt.size == 0:
        raise MetricValidationError(f"Invalid y_true/y_pred shapes: {yt.shape}, {yp.shape}")
    if np.any((yt < 0) | (yt >= k)) or np.any((yp < 0) | (yp >= k)):
        raise MetricValidationError(f"Labels must be in [0, {k - 1}]")

    warnings: list[str] = []
    cm = foundation_confusion_matrix(yt, yp, k)
    labels_all = list(range(k))
    present = set(np.unique(yt).tolist())
    if len(present) < k:
        warnings.append(f"Missing classes in y_true: {sorted(set(labels_all) - present)}")

    acc = float(np.mean(yt == yp))
    cm_arr = np.asarray(cm, dtype=np.float64)
    row_sums = cm_arr.sum(axis=1)
    present_mask = row_sums > 0
    bal_acc = float(np.mean(np.diag(cm_arr)[present_mask] / row_sums[present_mask])) if present_mask.any() else 0.0
    macro_p = float(precision_score(yt, yp, labels=labels_all, average="macro", zero_division=0))
    macro_r = float(recall_score(yt, yp, labels=labels_all, average="macro", zero_division=0))
    macro_f1 = float(f1_score(yt, yp, labels=labels_all, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(yt, yp, labels=labels_all, average="weighted", zero_division=0))
    if len(present) >= 2:
        kappa: Optional[float] = round(float(cohen_kappa_score(yt, yp, labels=labels_all)), 6)
        mcc: Optional[float] = round(float(matthews_corrcoef(yt, yp)), 6)
    else:
        kappa = None
        mcc = None
        warnings.append("Cohen's kappa and MCC undefined for single-class y_true")

    per_class: dict[str, dict[str, Any]] = {}
    auroc_val: Optional[float] = None
    auprc_val: Optional[float] = None
    ll_val: Optional[float] = None
    brier_val: Optional[float] = None

    if y_proba is not None:
        probs = np.asarray(y_proba, dtype=np.float64)
        if probs.ndim != 2 or probs.shape != (yt.size, k):
            raise MetricValidationError(f"y_proba shape {probs.shape} != expected ({yt.size}, {k})")
        if not np.isfinite(probs).all():
            raise MetricValidationError("y_proba contains NaN or Inf")

        if len(present) >= 2:
            _, f_per_class = foundation_compute_metrics(probs, yt, class_names)
            per_class = f_per_class
            try:
                if k == 2:
                    auroc_val = float(roc_auc_score(yt, probs[:, 1]))
                    auprc_val = float(average_precision_score(yt, probs[:, 1]))
                    brier_val = float(brier_score_loss(yt, probs[:, 1]))
                else:
                    if len(present) == k:
                        auroc_val = float(roc_auc_score(yt, probs, multi_class="ovr", average="macro"))
                    else:
                        warnings.append("Multiclass AUROC undefined when some classes are absent in y_true")
                    y_onehot = np.eye(k)[yt]
                    auprc_val = float(np.mean([
                        average_precision_score(y_onehot[:, c], probs[:, c])
                        for c in sorted(present)
                    ]))
                    brier_val = float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))
                ll_val = float(log_loss(yt, probs, labels=labels_all))
            except ValueError as exc:
                warnings.append(f"Probability metric warning: {exc}")
        else:
            warnings.append("AUROC/AUPRC undefined for single-class y_true")
            for c, name in enumerate(class_names):
                tp = int(cm[c, c])
                fn = int(cm[c, :].sum() - tp)
                fp = int(cm[:, c].sum() - tp)
                prec = tp / (tp + fp) if (tp + fp) else 0.0
                rec = tp / (tp + fn) if (tp + fn) else 0.0
                f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
                per_class[name] = {
                    "support": int(tp + fn),
                    "precision": round(prec, 6),
                    "recall": round(rec, 6),
                    "f1": round(f1, 6),
                    "auroc": None,
                }
    else:
        warnings.append("Probabilities unavailable; AUROC/AUPRC/log_loss/Brier skipped")
        for c, name in enumerate(class_names):
            tp = int(cm[c, c])
            fn = int(cm[c, :].sum() - tp)
            fp = int(cm[:, c].sum() - tp)
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
            per_class[name] = {
                "support": int(tp + fn),
                "precision": round(prec, 6),
                "recall": round(rec, 6),
                "f1": round(f1, 6),
                "auroc": None,
            }

    return ClassificationMetrics(
        n_samples=int(yt.size),
        class_names=class_names,
        accuracy=round(acc, 6),
        balanced_accuracy=round(bal_acc, 6),
        macro_precision=round(macro_p, 6),
        macro_recall=round(macro_r, 6),
        macro_f1=round(macro_f1, 6),
        weighted_f1=round(weighted_f1, 6),
        cohen_kappa=kappa,
        mcc=mcc,
        auroc=round(auroc_val, 6) if auroc_val is not None else None,
        auprc=round(auprc_val, 6) if auprc_val is not None else None,
        log_loss_val=round(ll_val, 6) if ll_val is not None else None,
        brier_score=round(brier_val, 6) if brier_val is not None else None,
        confusion_matrix=tuple(tuple(int(x) for x in row) for row in cm),
        per_class=per_class,
        warnings=tuple(warnings),
    )
