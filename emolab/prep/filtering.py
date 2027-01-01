"""Representation-aware digital filtering wrapping foundation.FilteringEngine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import butter, iirnotch

from foundation.signal_processing.filtering.filters import FilteringEngine, FilteringError

from emolab.contracts import Field, FieldState, RepresentationType

from .exceptions import FilteringValidationError


@dataclass(frozen=True)
class FilterResult:
    data: np.ndarray
    operation: str
    params: dict[str, Any]


def _require_raw_eeg_and_sfreq(
    data: np.ndarray,
    rep: RepresentationType,
    sfreq_field: Field[float],
) -> float:
    if rep == RepresentationType.PRE_EXTRACTED_FEATURES:
        raise FilteringValidationError(
            "Digital filtering is not applicable to pre_extracted_features",
            context={"representation": rep.value},
        )
    if sfreq_field.state not in {FieldState.KNOWN, FieldState.DECLARED} or sfreq_field.value is None:
        raise FilteringValidationError(
            f"Cannot filter without known/declared sampling_frequency (state={sfreq_field.state.value})"
        )
    sfreq = float(sfreq_field.value)
    if not np.isfinite(sfreq) or sfreq <= 0:
        raise FilteringValidationError(f"Invalid sampling_frequency={sfreq!r}")
    if not np.isfinite(data).all():
        raise FilteringValidationError("Cannot filter signal containing NaN or Inf values")
    return sfreq


def min_samples_for_band(low_hz: float, sfreq: float, *, min_cycles: float = 5.0) -> int:
    """Minimum signal length (samples) required to estimate ``low_hz`` without filter edge ringing."""
    return int(np.ceil(min_cycles * float(sfreq) / float(low_hz)))


def apply_filter(
    data: np.ndarray,
    rep: RepresentationType,
    sfreq_field: Field[float],
    *,
    operation: str,
    low_hz: float | None = None,
    high_hz: float | None = None,
    cutoff_hz: float | None = None,
    freq_hz: float | None = None,
    order: int = 4,
    quality: float = 30.0,
    enforce_min_cycles: bool = True,
) -> FilterResult:
    """Apply zero-phase IIR filtering (``bandpass``, ``highpass``, ``lowpass``, ``notch``).

    For ``epoched_eeg`` ``(trials, channels, time)``, each epoch is filtered
    independently so unrelated trials are never merged across epoch boundaries.
    """
    sfreq = _require_raw_eeg_and_sfreq(data, rep, sfreq_field)
    eng = FilteringEngine()
    arr = np.ascontiguousarray(data, dtype=np.float64)
    nyq = sfreq / 2.0
    n_samples = int(arr.shape[-1])

    # Compute exact SciPy/FilteringEngine padding requirement and reject too-short signals
    if operation == "bandpass":
        if low_hz is None or high_hz is None:
            raise FilteringValidationError("bandpass requires low_hz and high_hz")
        if not (0 < low_hz < high_hz < nyq):
            raise FilteringValidationError(f"bandpass requires 0 < low_hz < high_hz < Nyquist ({nyq})")
        sos = butter(order, [low_hz / nyq, high_hz / nyq], btype="bandpass", output="sos")
        req_padlen = 3 * sos.shape[0] * 2
    elif operation in {"highpass", "lowpass"}:
        if cutoff_hz is None:
            raise FilteringValidationError(f"{operation} requires cutoff_hz")
        if not (0 < cutoff_hz < nyq):
            raise FilteringValidationError(f"{operation} requires 0 < cutoff_hz < Nyquist ({nyq})")
        sos = butter(order, cutoff_hz / nyq, btype=operation, output="sos")
        req_padlen = 3 * sos.shape[0] * 2
    elif operation == "notch":
        if freq_hz is None:
            raise FilteringValidationError("notch requires freq_hz")
        if not (0 < freq_hz < nyq):
            raise FilteringValidationError(f"notch requires 0 < freq_hz < Nyquist ({nyq})")
        b, a = iirnotch(freq_hz / nyq, quality)
        req_padlen = 3 * max(len(a), len(b))
    else:
        raise FilteringValidationError(f"Unsupported filter operation: {operation!r}")

    if n_samples <= req_padlen:
        raise FilteringValidationError(
            f"Signal length n_samples={n_samples} is too short for {operation} filter "
            f"(min_required_samples={req_padlen + 1}, required_padlen={req_padlen}, order={order}, sfreq_hz={sfreq})",
            context={
                "operation": operation,
                "n_samples": n_samples,
                "min_required_samples": req_padlen + 1,
                "required_padlen": req_padlen,
                "order": order,
                "sfreq_hz": sfreq,
            },
        )

    def _run_2d(x2d: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        try:
            if operation == "bandpass":
                if low_hz is None or high_hz is None:
                    raise FilteringValidationError("bandpass requires low_hz and high_hz")
                out, cfg = eng.bandpass(x2d, sfreq, low_hz, high_hz, order=order)
            elif operation == "highpass":
                if cutoff_hz is None:
                    raise FilteringValidationError("highpass requires cutoff_hz")
                out, cfg = eng.highpass(x2d, sfreq, cutoff_hz, order=order)
            elif operation == "lowpass":
                if cutoff_hz is None:
                    raise FilteringValidationError("lowpass requires cutoff_hz")
                out, cfg = eng.lowpass(x2d, sfreq, cutoff_hz, order=order)
            elif operation == "notch":
                if freq_hz is None:
                    raise FilteringValidationError("notch requires freq_hz")
                out, cfg = eng.notch(x2d, sfreq, freq_hz, quality=quality)
            else:
                raise FilteringValidationError(f"Unsupported filter operation: {operation!r}")
        except FilteringError as exc:
            raise FilteringValidationError(str(exc), context={"operation": operation, "sfreq": sfreq}) from exc

        params = dict(cfg.params)
        params.update({"phase": "zero_phase", "filter_family": "butterworth" if operation != "notch" else "iir_notch", "sfreq_hz": sfreq})
        return out, params

    if rep == RepresentationType.CONTINUOUS_EEG:
        out, params = _run_2d(arr)
    elif rep == RepresentationType.EPOCHED_EEG:
        n_samp = int(arr.shape[2])
        eff_low = low_hz if operation == "bandpass" else (cutoff_hz if operation == "highpass" else None)
        if enforce_min_cycles and eff_low is not None and eff_low > 0.0:
            req = min_samples_for_band(eff_low, sfreq)
            if n_samp < req:
                raise FilteringValidationError(
                    f"n_samples={n_samp} too short to estimate {eff_low} Hz band: "
                    f"need >= {req} samples (5 cycles). Filter continuous data and epoch afterwards."
                )
        epochs = []
        params = {}
        for i in range(arr.shape[0]):
            ep_out, params = _run_2d(arr[i])
            epochs.append(ep_out)
        out = np.stack(epochs, axis=0)
    else:
        raise FilteringValidationError(f"Unsupported representation for filtering: {rep.value}")

    if not np.isfinite(out).all():
        raise FilteringValidationError(f"Filtering produced non-finite output for {operation}")

    return FilterResult(data=out, operation=operation, params=params)
