"""Structured signal, epoch, and feature quality-control engine."""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional
import warnings

import numpy as np
from pydantic import BaseModel, ConfigDict

from emolab.contracts import EEGDataset, FieldState, RepresentationType


class QCStatus(str, Enum):
    PASS = "PASS"
    WARNING = "WARNING"
    FAIL = "FAIL"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    NOT_EVALUATED = "NOT_EVALUATED"


class QCSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class QCResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    check_id: str
    scope: str  # "signal" | "channel" | "epoch" | "feature"
    status: QCStatus
    severity: QCSeverity
    observed_summary: Any = None
    threshold: Any = None
    explanation: str
    affected_identities: tuple[str, ...] = ()
    recommended_action: str = ""


class ExclusionRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    scope: str
    excluded_identities: tuple[str, ...]
    reason: str
    policy: str
    threshold: Any = None


class QCReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    representation: RepresentationType
    overall_status: QCStatus
    checks: tuple[QCResult, ...]
    exclusions: tuple[ExclusionRecord, ...] = ()
    usable: bool = True


def _nanstd_safe(arr: np.ndarray, axis: int | tuple[int, ...]) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanstd(arr, axis=axis)


def _nanmax_safe(arr: np.ndarray, axis: int | tuple[int, ...]) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmax(arr, axis=axis)


class QualityControlEngine:
    """Deterministic, representation-aware quality-control engine."""

    def __init__(
        self,
        *,
        flat_std_threshold: float = 1e-12,
        max_abs_amplitude: float = 1e6,
        exclusion_policy: str = "none",  # "none" | "flag" | "exclude" | "record_only"
        p2p_uv: Optional[float] = None,
        kurtosis_max: Optional[float] = None,
        emg_ratio_sigma: Optional[float] = None,
    ) -> None:
        self.flat_std_threshold = flat_std_threshold
        self.max_abs_amplitude = max_abs_amplitude
        self.exclusion_policy = exclusion_policy
        self.p2p_uv = p2p_uv
        self.kurtosis_max = kurtosis_max
        self.emg_ratio_sigma = emg_ratio_sigma

    def evaluate(self, dataset: EEGDataset) -> QCReport:
        rep = dataset.representation_type
        arr = dataset.data
        checks: list[QCResult] = []
        exclusions: list[ExclusionRecord] = []

        # 1. Non-finite check (all representations)
        nonfinite_count = int((~np.isfinite(arr)).sum())
        checks.append(QCResult(
            check_id="QC_FINITE",
            scope="signal" if rep != RepresentationType.PRE_EXTRACTED_FEATURES else "feature",
            status=QCStatus.FAIL if nonfinite_count > 0 else QCStatus.PASS,
            severity=QCSeverity.CRITICAL if nonfinite_count > 0 else QCSeverity.INFO,
            observed_summary=nonfinite_count,
            threshold=0,
            explanation=f"Found {nonfinite_count} non-finite values" if nonfinite_count else "All values finite",
            recommended_action="Interpolate or exclude non-finite samples" if nonfinite_count else "None",
        ))

        if rep == RepresentationType.PRE_EXTRACTED_FEATURES:
            # Feature-level checks
            col_stds = _nanstd_safe(arr, axis=0) if nonfinite_count else np.std(arr, axis=0)
            const_idx = [i for i, s in enumerate(col_stds) if s <= self.flat_std_threshold]
            const_names = tuple(
                dataset.feature_names[i] if i < len(dataset.feature_names) else f"f{i}"
                for i in const_idx
            )
            checks.append(QCResult(
                check_id="QC_CONSTANT_FEATURES",
                scope="feature",
                status=QCStatus.WARNING if const_idx else QCStatus.PASS,
                severity=QCSeverity.WARNING if const_idx else QCSeverity.INFO,
                observed_summary=len(const_idx),
                threshold=self.flat_std_threshold,
                explanation=f"{len(const_idx)} constant feature(s)" if const_idx else "No constant features",
                affected_identities=const_names,
                recommended_action="Drop constant features fold-locally in Phase 5/6" if const_idx else "None",
            ))
            checks.append(QCResult(
                check_id="QC_CHANNEL_LEVEL",
                scope="channel",
                status=QCStatus.NOT_APPLICABLE,
                severity=QCSeverity.INFO,
                explanation="Channel checks not applicable to pre_extracted_features",
            ))
        else:
            # Signal / Epoch EEG checks
            if dataset.sampling_frequency.state not in {FieldState.KNOWN, FieldState.DECLARED}:
                checks.append(QCResult(
                    check_id="QC_SAMPLING_FREQ",
                    scope="signal",
                    status=QCStatus.NOT_EVALUATED,
                    severity=QCSeverity.WARNING,
                    explanation="Sampling frequency unknown/missing; duration checks skipped",
                ))
            else:
                checks.append(QCResult(
                    check_id="QC_SAMPLING_FREQ",
                    scope="signal",
                    status=QCStatus.PASS,
                    severity=QCSeverity.INFO,
                    observed_summary=dataset.sampling_frequency.value,
                    explanation="Sampling frequency verified/declared",
                ))

            # Channel-level flat & amplitude checks
            if rep == RepresentationType.CONTINUOUS_EEG:
                stds = _nanstd_safe(arr, axis=1)
                max_abs = _nanmax_safe(np.abs(arr), axis=1)
            else:
                stds = _nanstd_safe(arr, axis=(0, 2))
                max_abs = _nanmax_safe(np.abs(arr), axis=(0, 2))

            flat_ch = tuple(
                dataset.channels[i].original_label if i < len(dataset.channels) else f"ch{i}"
                for i, s in enumerate(stds) if s <= self.flat_std_threshold
            )
            checks.append(QCResult(
                check_id="QC_FLAT_CHANNELS",
                scope="channel",
                status=QCStatus.WARNING if flat_ch else QCStatus.PASS,
                severity=QCSeverity.WARNING if flat_ch else QCSeverity.INFO,
                observed_summary=len(flat_ch),
                threshold=self.flat_std_threshold,
                explanation=f"Flat channels detected: {list(flat_ch)}" if flat_ch else "No flat channels",
                affected_identities=flat_ch,
                recommended_action="Repair or exclude flat channels via explicit policy" if flat_ch else "None",
            ))
            if flat_ch and self.exclusion_policy != "none":
                exclusions.append(ExclusionRecord(
                    scope="channel",
                    excluded_identities=flat_ch,
                    reason="flat_channel",
                    policy=self.exclusion_policy,
                    threshold=self.flat_std_threshold,
                ))

            amp_ch = tuple(
                dataset.channels[i].original_label if i < len(dataset.channels) else f"ch{i}"
                for i, m in enumerate(max_abs) if m > self.max_abs_amplitude
            )
            checks.append(QCResult(
                check_id="QC_EXCESSIVE_AMPLITUDE",
                scope="channel",
                status=QCStatus.WARNING if amp_ch else QCStatus.PASS,
                severity=QCSeverity.WARNING if amp_ch else QCSeverity.INFO,
                observed_summary=float(np.nanmax(max_abs)),
                threshold=self.max_abs_amplitude,
                explanation=f"Excessive amplitude on channels: {list(amp_ch)}" if amp_ch else "Amplitudes within threshold",
                affected_identities=amp_ch,
            ))

            if rep == RepresentationType.EPOCHED_EEG:
                ep_stds = _nanstd_safe(arr, axis=(1, 2))
                flat_ep = tuple(f"epoch_{i}" for i, s in enumerate(ep_stds) if s <= self.flat_std_threshold)
                checks.append(QCResult(
                    check_id="QC_FLAT_EPOCHS",
                    scope="epoch",
                    status=QCStatus.WARNING if flat_ep else QCStatus.PASS,
                    severity=QCSeverity.WARNING if flat_ep else QCSeverity.INFO,
                    observed_summary=len(flat_ep),
                    threshold=self.flat_std_threshold,
                    explanation=f"{len(flat_ep)} flat epoch(s)" if flat_ep else "No flat epochs",
                    affected_identities=flat_ep,
                ))

                ep_ch_stds = _nanstd_safe(arr, axis=2)  # (n_epochs, n_channels)
                flat_ep_ch: list[str] = []
                for ep_i in range(ep_ch_stds.shape[0]):
                    for ch_i in range(ep_ch_stds.shape[1]):
                        if ep_ch_stds[ep_i, ch_i] <= self.flat_std_threshold:
                            ch_lbl = dataset.channels[ch_i].original_label if ch_i < len(dataset.channels) else f"ch{ch_i}"
                            flat_ep_ch.append(f"epoch_{ep_i}:{ch_lbl}")
                checks.append(QCResult(
                    check_id="QC_FLAT_EPOCH_CHANNELS",
                    scope="epoch",
                    status=QCStatus.WARNING if flat_ep_ch else QCStatus.PASS,
                    severity=QCSeverity.WARNING if flat_ep_ch else QCSeverity.INFO,
                    observed_summary=len(flat_ep_ch),
                    threshold=self.flat_std_threshold,
                    explanation=(
                        f"{len(flat_ep_ch)} flat epoch-channel pair(s): {flat_ep_ch[:10]}"
                        if flat_ep_ch else "No per-epoch flat channels"
                    ),
                    affected_identities=tuple(flat_ep_ch),
                    recommended_action="Interpolate or exclude affected epoch-channel pairs" if flat_ep_ch else "None",
                ))

                # ACC-09: Per-subject within-recording artifact gates (p2p, kurtosis, EMG high-freq ratio)
                flagged_ep_idx: set[int] = set()
                if self.p2p_uv is not None:
                    # Convert signal to uV scale if dataset units are Volts
                    u_val = str(dataset.units.value or "").strip().lower()
                    scale_uv = 1e6 if u_val in {"v", "volt", "volts"} else (1e3 if u_val in {"mv", "millivolt", "millivolts"} else 1.0)
                    p2p = (np.nanmax(arr, axis=2) - np.nanmin(arr, axis=2)) * scale_uv  # (n_ep, n_ch)
                    bad_p2p = np.flatnonzero(np.any(p2p > float(self.p2p_uv), axis=1))
                    flagged_ep_idx.update(int(i) for i in bad_p2p)

                if self.kurtosis_max is not None and arr.shape[2] >= 4:
                    from scipy.stats import kurtosis as _sp_kurt

                    with np.errstate(all="ignore"):
                        k_vals = np.abs(_sp_kurt(arr, axis=2, bias=False))
                    bad_k = np.flatnonzero(np.any(k_vals > float(self.kurtosis_max), axis=1))
                    flagged_ep_idx.update(int(i) for i in bad_k)

                if self.emg_ratio_sigma is not None and dataset.sampling_frequency.value and float(dataset.sampling_frequency.value) >= 80.0:
                    sf = float(dataset.sampling_frequency.value)
                    freqs = np.fft.rfftfreq(arr.shape[2], d=1.0 / sf)
                    psd = np.abs(np.fft.rfft(arr, axis=2)) ** 2
                    tot_m = (freqs >= 1.0) & (freqs <= 45.0)
                    emg_m = (freqs >= 30.0) & (freqs <= 45.0)
                    if tot_m.any() and emg_m.any():
                        r_emg = np.mean(np.sum(psd[..., emg_m], axis=2) / np.maximum(np.sum(psd[..., tot_m], axis=2), 1e-18), axis=1)
                        subjs = [
                            str(s.subject_id.value) if s.subject_id.state in {FieldState.KNOWN, FieldState.DECLARED} and s.subject_id.value else "all"
                            for s in dataset.samples
                        ] if len(dataset.samples) == arr.shape[0] else ["all"] * arr.shape[0]
                        subj_arr = np.asarray(subjs, dtype=object)
                        for s_id in dict.fromkeys(subjs):
                            s_idx = np.flatnonzero(subj_arr == s_id)
                            med = float(np.median(r_emg[s_idx]))
                            mad = float(np.median(np.abs(r_emg[s_idx] - med)))
                            thresh = med + float(self.emg_ratio_sigma) * (1.4826 * mad + 1e-12)
                            for i in s_idx:
                                if r_emg[i] > thresh:
                                    flagged_ep_idx.add(int(i))

                if flagged_ep_idx and self.exclusion_policy != "none":
                    exclusions.append(ExclusionRecord(
                        scope="epoch",
                        excluded_identities=tuple(str(i) for i in sorted(flagged_ep_idx)),
                        reason="artifact_burst_or_emg",
                        policy=self.exclusion_policy,
                        threshold={
                            "p2p_uv": self.p2p_uv,
                            "kurtosis_max": self.kurtosis_max,
                            "emg_ratio_sigma": self.emg_ratio_sigma,
                        },
                    ))

        has_fail = any(c.status == QCStatus.FAIL for c in checks)
        has_warn = any(c.status == QCStatus.WARNING for c in checks)
        overall = QCStatus.FAIL if has_fail else (QCStatus.WARNING if has_warn else QCStatus.PASS)
        return QCReport(
            representation=rep,
            overall_status=overall,
            checks=tuple(checks),
            exclusions=tuple(exclusions),
            usable=not has_fail,
        )
