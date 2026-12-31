"""Controlled anti-aliased resampling engine."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

from emolab.contracts import Field, FieldState, RepresentationType

from .exceptions import ResamplingError


@dataclass(frozen=True)
class ResampleResult:
    data: np.ndarray
    original_sfreq: float
    target_sfreq: float
    resampled: bool


def apply_resampling(
    data: np.ndarray,
    rep: RepresentationType,
    sfreq_field: Field[float],
    *,
    target_sfreq: float,
) -> ResampleResult:
    """Resample ``continuous_eeg`` or ``epoched_eeg`` using polyphase anti-aliasing."""
    if rep == RepresentationType.PRE_EXTRACTED_FEATURES:
        raise ResamplingError("Resampling is not applicable to pre_extracted_features")
    if sfreq_field.state not in {FieldState.KNOWN, FieldState.DECLARED} or sfreq_field.value is None:
        raise ResamplingError(
            f"Cannot resample without known/declared sampling_frequency (state={sfreq_field.state.value})"
        )
    orig = float(sfreq_field.value)
    tgt = float(target_sfreq)
    if not np.isfinite(orig) or orig <= 0:
        raise ResamplingError(f"Invalid original sampling_frequency={orig!r}")
    if not np.isfinite(tgt) or tgt <= 0:
        raise ResamplingError(f"Invalid target_sfreq={tgt!r}")

    if abs(orig - tgt) < 1e-9:
        return ResampleResult(data=data, original_sfreq=orig, target_sfreq=tgt, resampled=False)

    ratio = Fraction(tgt / orig).limit_denominator(1000)
    up, down = ratio.numerator, ratio.denominator
    arr = np.ascontiguousarray(data, dtype=np.float64)
    axis = 1 if rep == RepresentationType.CONTINUOUS_EEG else 2
    out = resample_poly(arr, up=up, down=down, axis=axis)
    return ResampleResult(data=out, original_sfreq=orig, target_sfreq=tgt, resampled=True)
