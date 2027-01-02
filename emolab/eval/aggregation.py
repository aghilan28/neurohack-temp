"""Trial-level OOF prediction aggregation with fold-integrity and zero-leakage checks (ACC-01)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from emolab.splits.exceptions import LeakageError


@dataclass(frozen=True)
class AggregatedResult:
    y_true: np.ndarray          # (n_trials,)
    y_pred: np.ndarray          # (n_trials,)
    y_proba: Optional[np.ndarray]  # (n_trials, n_classes) or None
    trial_keys: tuple[str, ...]
    trial_group_ids: tuple[str, ...]
    n_windows_per_trial: tuple[int, ...]
    dropped_trials: tuple[str, ...]
    n_ties: int = 0


@dataclass(frozen=True)
class TrialFeatureAggregationResult:
    X: np.ndarray
    trial_keys: tuple[str, ...]
    first_indices: tuple[int, ...]
    n_windows_per_trial: tuple[int, ...]
    dropped_trials: tuple[str, ...] = ()


def aggregate_features(
    X: np.ndarray,
    trial_keys: tuple[str, ...],
    *,
    y: Optional[np.ndarray] = None,
    reducer: str = "mean_stats",
    min_windows: int = 1,
) -> TrialFeatureAggregationResult:
    """Collapse window-level features to one row per trial before fitting (ACC2-03)."""
    if reducer not in {"mean_stats", "mean"}:
        raise ValueError(f"Unsupported feature reducer={reducer!r}; expected 'mean_stats' or 'mean'")
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"aggregate_features expects 2-D array, got shape {arr.shape}")
    if len(trial_keys) != arr.shape[0]:
        raise ValueError(f"trial_keys length ({len(trial_keys)}) != X rows ({arr.shape[0]})")

    by_trial: dict[str, list[int]] = {}
    for idx, tk in enumerate(trial_keys):
        by_trial.setdefault(tk, []).append(idx)

    rows: list[np.ndarray] = []
    out_keys: list[str] = []
    first_idxs: list[int] = []
    counts: list[int] = []
    dropped: list[str] = []
    for tk, idxs in by_trial.items():
        if len(idxs) < min_windows:
            dropped.append(tk)
            continue
        if y is not None:
            y_vals = {int(y[i]) for i in idxs}
            if len(y_vals) != 1:
                raise ValueError(f"Trial {tk!r} has inconsistent window labels: {sorted(y_vals)}")
        sub = arr[idxs]
        m = np.nanmean(sub, axis=0)
        if reducer == "mean_stats":
            s = np.nanstd(sub, axis=0)
            row = np.concatenate([m, s], axis=0)
        else:
            row = m
        rows.append(row)
        out_keys.append(tk)
        first_idxs.append(idxs[0])
        counts.append(len(idxs))

    if not rows:
        raise ValueError(f"All {len(by_trial)} trials were dropped under min_windows={min_windows}")

    return TrialFeatureAggregationResult(
        X=np.vstack(rows),
        trial_keys=tuple(out_keys),
        first_indices=tuple(first_idxs),
        n_windows_per_trial=tuple(counts),
        dropped_trials=tuple(dropped),
    )


def aggregate_oof(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
    trial_keys: tuple[str, ...],
    fold_ids: np.ndarray,
    class_ids: tuple[int, ...],
    *,
    group_ids: Optional[tuple[str, ...]] = None,
    mode: str = "mean_proba",
    min_windows: int = 1,
) -> AggregatedResult:
    """Aggregate window-level OOF predictions into trial-level predictions.

    Enforces:
    1. Every trial's windows belong to a single ``fold_id`` (no cross-fold leakage).
    2. Every trial's windows share a single ground-truth label.
    3. Aggregation never reads ``y_true`` to compute ``y_pred`` or ``y_proba``.
    """
    if mode not in {"mean_proba", "median_proba", "vote"}:
        raise ValueError(f"Unsupported aggregation_mode={mode!r}; expected 'mean_proba', 'median_proba', or 'vote'")
    n = len(trial_keys)
    if n == 0:
        raise ValueError("Cannot aggregate empty trial_keys")
    if len(y_pred) != n or len(fold_ids) != n or len(y_true) != n:
        raise ValueError("Length mismatch across y_true, y_pred, trial_keys, and fold_ids")

    # Group window indices by trial key preserving first-seen order
    by_trial: dict[str, list[int]] = {}
    for idx, tk in enumerate(trial_keys):
        by_trial.setdefault(tk, []).append(idx)

    out_yt: list[int] = []
    out_yp: list[int] = []
    out_ypr: list[np.ndarray] = []
    out_keys: list[str] = []
    out_gids: list[str] = []
    out_counts: list[int] = []
    dropped: list[str] = []
    n_ties = 0

    cls_arr = np.asarray(class_ids, dtype=np.int64)
    for tk, idxs in by_trial.items():
        if len(idxs) < min_windows:
            dropped.append(tk)
            continue

        fids = {int(fold_ids[i]) for i in idxs}
        if len(fids) != 1:
            raise LeakageError(
                f"Trial {tk!r} spans folds {sorted(fids)}; aggregation cannot cross fold boundaries"
            )

        y_vals = {int(y_true[i]) for i in idxs}
        if len(y_vals) != 1:
            raise ValueError(f"Trial {tk!r} has inconsistent window labels: {sorted(y_vals)}")
        out_yt.append(next(iter(y_vals)))

        if mode in {"mean_proba", "median_proba"} and y_proba is not None:
            probs = np.asarray(y_proba[idxs], dtype=np.float64)
            agg_p = np.mean(probs, axis=0) if mode == "mean_proba" else np.median(probs, axis=0)
            pred_cls = int(cls_arr[int(np.argmax(agg_p))])
            out_ypr.append(agg_p)
            out_yp.append(pred_cls)
        else:
            # Deterministic majority vote over window predictions (never reads y_true)
            preds = [int(y_pred[i]) for i in idxs]
            counts = {c: preds.count(c) for c in cls_arr.tolist()}
            max_cnt = max(counts.values()) if counts else 0
            if sum(1 for v in counts.values() if v == max_cnt) > 1:
                n_ties += 1
            best_c = max(cls_arr.tolist(), key=lambda c: (counts.get(c, 0), -c))
            out_yp.append(int(best_c))
            if y_proba is not None:
                out_ypr.append(np.mean(np.asarray(y_proba[idxs], dtype=np.float64), axis=0))

        out_keys.append(tk)
        out_gids.append(group_ids[idxs[0]] if group_ids is not None else tk)
        out_counts.append(len(idxs))

    if not out_keys:
        raise ValueError(f"All {len(by_trial)} trials were dropped under min_windows={min_windows}")

    return AggregatedResult(
        y_true=np.asarray(out_yt, dtype=np.int64),
        y_pred=np.asarray(out_yp, dtype=np.int64),
        y_proba=np.stack(out_ypr, axis=0) if out_ypr else None,
        trial_keys=tuple(out_keys),
        trial_group_ids=tuple(out_gids),
        n_windows_per_trial=tuple(out_counts),
        dropped_trials=tuple(dropped),
        n_ties=n_ties,
    )
