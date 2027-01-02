"""Within-subject / per-recording feature normalization without cross-subject leakage (ACC-02)."""

from __future__ import annotations

from typing import Literal, Optional
import warnings

import numpy as np
from pydantic import BaseModel, ConfigDict


class SubjectNormalizer(BaseModel):
    """Stateless per-subject feature normalizer (zero cross-subject statistics)."""

    model_config = ConfigDict(frozen=True)

    mode: Literal["none", "zscore", "robust", "baseline_logratio", "causal"] = "robust"
    eps: float = 1e-8
    causal_prefix_windows: Optional[int] = None

    def transform(
        self,
        X: np.ndarray,
        subject_ids: tuple[str, ...],
        *,
        baseline_mask: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]:
        """Normalize each subject's rows using only that subject's own data."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"SubjectNormalizer expects 2-D matrix, got shape {arr.shape}")
        if len(subject_ids) != arr.shape[0]:
            raise ValueError(f"subject_ids length ({len(subject_ids)}) != X rows ({arr.shape[0]})")

        if self.mode == "none":
            return arr.copy(), {}

        eff_mode = self.mode
        if eff_mode == "baseline_logratio" and baseline_mask is None:
            warnings.warn(
                "SubjectNormalizer mode='baseline_logratio' requested but no baseline intervals provided; falling back to 'robust'",
                UserWarning,
                stacklevel=2,
            )
            eff_mode = "robust"

        out = arr.copy()
        stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        subj_arr = np.asarray(subject_ids, dtype=object)

        for sid in dict.fromkeys(subject_ids):
            idx = np.flatnonzero(subj_arr == sid)
            sub_X = arr[idx]

            if eff_mode == "causal":
                # Strict causal normalization: window t only uses history [0..t] (never future windows > t).
                normed_sub = np.empty_like(sub_X)
                for t in range(sub_X.shape[0]):
                    hist = sub_X[: t + 1]
                    if self.causal_prefix_windows is not None and hist.shape[0] > self.causal_prefix_windows:
                        hist = hist[-self.causal_prefix_windows :]
                    c_t = np.nanmean(hist, axis=0)
                    s_t = np.nanstd(hist, axis=0) + self.eps if hist.shape[0] >= 2 else np.ones(arr.shape[1], dtype=np.float64)
                    c_t = np.where(np.isfinite(c_t), c_t, 0.0)
                    s_t = np.where(np.isfinite(s_t) & (s_t > 0.0), s_t, 1.0)
                    normed_sub[t] = (sub_X[t] - c_t) / s_t
                out[idx] = normed_sub
                stats[str(sid)] = (c_t, s_t)
                continue

            ref_X = sub_X[: self.causal_prefix_windows] if self.causal_prefix_windows else sub_X

            if eff_mode == "baseline_logratio":
                assert baseline_mask is not None
                b_idx = idx[baseline_mask[idx]]
                ref_b = arr[b_idx] if b_idx.size > 0 else ref_X
                center = np.nanmean(ref_b, axis=0)
                scale = np.ones(arr.shape[1], dtype=np.float64)
            elif eff_mode == "zscore":
                center = np.nanmean(ref_X, axis=0)
                scale = np.nanstd(ref_X, axis=0) + self.eps
            else:  # robust
                center = np.nanmedian(ref_X, axis=0)
                mad = np.nanmedian(np.abs(ref_X - center), axis=0)
                scale = (1.4826 * mad) + self.eps

            center = np.where(np.isfinite(center), center, 0.0)
            scale = np.where(np.isfinite(scale) & (scale > 0.0), scale, 1.0)
            out[idx] = (sub_X - center) / scale
            stats[str(sid)] = (center, scale)

        return out, stats
