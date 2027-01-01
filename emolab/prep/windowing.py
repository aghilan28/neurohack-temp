"""Parent-aware windowing engine for continuous EEG."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field as PydField, model_validator

from emolab.contracts import (
    DatasetIdentity,
    EEGDataset,
    Field,
    FieldState,
    RepresentationType,
    SampleRef,
    WindowRef,
)
from emolab.tracking import short_id

from .exceptions import WindowingError


class WindowingConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    window_sec: float = PydField(gt=0.0)
    step_sec: Optional[float] = PydField(default=None, gt=0.0)
    overlap: Optional[float] = PydField(default=None, ge=0.0, lt=1.0)
    partial_policy: str = "drop"  # "drop" | "pad_zero" | "error"
    short_recording_policy: str = "error"  # "error" | "pad_zero"

    @model_validator(mode="after")
    def _validate_step_or_overlap(self) -> "WindowingConfig":
        if self.step_sec is not None and self.overlap is not None:
            raise WindowingError("Specify either step_sec or overlap, not both")
        if self.partial_policy not in {"drop", "pad_zero", "error"}:
            raise WindowingError(f"Unsupported partial_policy: {self.partial_policy!r}")
        if self.short_recording_policy not in {"error", "pad_zero"}:
            raise WindowingError(f"Unsupported short_recording_policy: {self.short_recording_policy!r}")
        return self


@dataclass(frozen=True)
class WindowingResult:
    dataset: EEGDataset
    n_windows: int
    window_samples: int
    step_samples: int
    padded_windows: int


class WindowingEngine:
    """Segments ``continuous_eeg`` into ``epoched_eeg`` while preserving parent identities."""

    def segment(
        self,
        dataset: EEGDataset,
        cfg: WindowingConfig,
        *,
        parent_subject_id: Field[str] | None = None,
        parent_session_id: Field[str] | None = None,
        parent_trial_id: Field[str] | None = None,
        parent_stimulus_id: Field[str] | None = None,
        parent_group_id: Field[str] | None = None,
    ) -> WindowingResult:
        if dataset.representation_type != RepresentationType.CONTINUOUS_EEG:
            raise WindowingError(
                f"Windowing requires continuous_eeg, got {dataset.representation_type.value}"
            )
        if dataset.sampling_frequency.state not in {FieldState.KNOWN, FieldState.DECLARED} or dataset.sampling_frequency.value is None:
            raise WindowingError("Windowing requires known/declared sampling_frequency")

        sfreq = float(dataset.sampling_frequency.value)
        win_samp = int(round(cfg.window_sec * sfreq))
        if win_samp <= 0:
            raise WindowingError(f"window_sec={cfg.window_sec} * sfreq={sfreq} produced <= 0 samples")

        if cfg.step_sec is not None:
            step_samp = int(round(cfg.step_sec * sfreq))
        elif cfg.overlap is not None:
            step_samp = int(round(win_samp * (1.0 - cfg.overlap)))
        else:
            step_samp = win_samp
        if step_samp <= 0:
            raise WindowingError(f"Computed step_samples={step_samp} must be > 0")

        arr = dataset.data
        rec_bounds = dataset.metadata.get("recording_boundaries")
        if isinstance(rec_bounds, (list, tuple)) and len(rec_bounds) > 1:
            # NV-01: segment each parent recording independently so windows never cross subject boundaries.
            windows_data: list[np.ndarray] = []
            win_refs: list[WindowRef] = []
            sample_refs: list[SampleRef] = []
            padded_count = 0
            for r_idx, (subj_v, r_start, r_end) in enumerate(rec_bounds):
                sub_ds = EEGDataset(
                    identity=DatasetIdentity(
                        dataset_id=f"{dataset.identity.dataset_id}_rec{r_idx}",
                        dataset_version=dataset.identity.dataset_version,
                        logical_name=dataset.identity.logical_name,
                    ),
                    representation_type=RepresentationType.CONTINUOUS_EEG,
                    data=arr[:, int(r_start):int(r_end)],
                    axes=("channels", "time"),
                    sampling_frequency=dataset.sampling_frequency,
                    units=dataset.units,
                    channels=dataset.channels,
                    samples=(dataset.samples[r_idx],) if r_idx < len(dataset.samples) else (),
                    preprocessing_state=dataset.preprocessing_state,
                    provenance=dataset.provenance,
                )
                sub_res = self.segment(
                    sub_ds,
                    cfg,
                    parent_subject_id=(
                        Field.known(str(subj_v), source="recording_boundary")
                        if subj_v
                        else (dataset.samples[r_idx].subject_id if r_idx < len(dataset.samples) else None)
                    ),
                )
                windows_data.extend(list(sub_res.dataset.data))
                win_refs.extend(sub_res.dataset.windows)
                sample_refs.extend(sub_res.dataset.samples)
                padded_count += sub_res.padded_windows
            ep_arr = np.stack(windows_data, axis=0)
            new_ds = EEGDataset(
                identity=DatasetIdentity(
                    dataset_id=f"{dataset.identity.dataset_id}_windowed",
                    dataset_version=dataset.identity.dataset_version,
                    logical_name=dataset.identity.logical_name,
                ),
                representation_type=RepresentationType.EPOCHED_EEG,
                data=ep_arr,
                axes=("trials", "channels", "time"),
                sampling_frequency=dataset.sampling_frequency,
                units=dataset.units,
                channels=dataset.channels,
                samples=tuple(sample_refs),
                windows=tuple(win_refs),
                labels=dataset.labels,
                label_spec=dataset.label_spec,
                preprocessing_state=dataset.preprocessing_state,
                provenance=dataset.provenance,
                metadata={
                    **dataset.metadata,
                    "windowing": {
                        "window_sec": cfg.window_sec,
                        "window_samples": win_samp,
                        "step_samples": step_samp,
                        "padded_windows": padded_count,
                    },
                },
            )
            return WindowingResult(
                dataset=new_ds,
                n_windows=len(windows_data),
                window_samples=win_samp,
                step_samples=step_samp,
                padded_windows=padded_count,
            )

        n_ch, n_total = arr.shape
        parent_rec_id = dataset.identity.dataset_id
        subj_f = parent_subject_id or (dataset.samples[0].subject_id if dataset.samples else Field.missing("no subject_id"))
        sess_f = parent_session_id or (dataset.samples[0].session_id if dataset.samples else Field.missing("no session_id"))
        trial_f = parent_trial_id or (dataset.samples[0].trial_id if dataset.samples else Field.missing("no trial_id"))
        stim_f = parent_stimulus_id or (dataset.samples[0].stimulus_id if dataset.samples else Field.not_applicable("stimulus_id not supplied"))
        grp_f = parent_group_id or (dataset.samples[0].group_id if dataset.samples else Field.not_applicable("group_id not supplied"))

        windows_data: list[np.ndarray] = []
        win_refs: list[WindowRef] = []
        sample_refs: list[SampleRef] = []
        padded_count = 0

        if n_total < win_samp:
            if cfg.short_recording_policy == "error":
                raise WindowingError(
                    f"Recording length ({n_total} samples) < window size ({win_samp} samples)"
                )
            pad = np.zeros((n_ch, win_samp), dtype=arr.dtype)
            pad[:, :n_total] = arr
            windows_data.append(pad)
            wid = short_id("win", {"rec": parent_rec_id, "s": 0, "e": win_samp, "pad": True})
            win_refs.append(WindowRef(
                window_id=wid,
                parent_recording_id=parent_rec_id,
                start_sample=0,
                end_sample=n_total,
            ))
            sample_refs.append(SampleRef(
                sample_id=wid,
                subject_id=subj_f,
                session_id=sess_f,
                trial_id=trial_f,
                stimulus_id=stim_f,
                window_id=Field.known(wid, source="windowing"),
                group_id=grp_f,
            ))
            padded_count = 1
        else:
            start = 0
            while start + win_samp <= n_total:
                end = start + win_samp
                windows_data.append(arr[:, start:end])
                wid = short_id("win", {"rec": parent_rec_id, "s": start, "e": end})
                win_refs.append(WindowRef(
                    window_id=wid,
                    parent_recording_id=parent_rec_id,
                    start_sample=start,
                    end_sample=end,
                ))
                sample_refs.append(SampleRef(
                    sample_id=wid,
                    subject_id=subj_f,
                    session_id=sess_f,
                    trial_id=trial_f,
                    stimulus_id=stim_f,
                    window_id=Field.known(wid, source="windowing"),
                    group_id=grp_f,
                ))
                start += step_samp

            if start < n_total:
                if cfg.partial_policy == "error":
                    raise WindowingError(f"Partial trailing window [{start}, {n_total}) under partial_policy='error'")
                if cfg.partial_policy == "pad_zero":
                    pad = np.zeros((n_ch, win_samp), dtype=arr.dtype)
                    rem = n_total - start
                    pad[:, :rem] = arr[:, start:n_total]
                    windows_data.append(pad)
                    wid = short_id("win", {"rec": parent_rec_id, "s": start, "e": n_total, "pad": True})
                    win_refs.append(WindowRef(
                        window_id=wid,
                        parent_recording_id=parent_rec_id,
                        start_sample=start,
                        end_sample=n_total,
                    ))
                    sample_refs.append(SampleRef(
                        sample_id=wid,
                        subject_id=subj_f,
                        session_id=sess_f,
                        trial_id=trial_f,
                        stimulus_id=stim_f,
                        window_id=Field.known(wid, source="windowing"),
                        group_id=grp_f,
                    ))
                    padded_count += 1

        if not windows_data:
            raise WindowingError("Windowing produced 0 windows")

        ep_arr = np.stack(windows_data, axis=0)
        win_labels = None
        if dataset.labels is not None:
            lbl_arr = np.asarray(dataset.labels)
            if lbl_arr.shape[0] == 1:
                win_labels = np.repeat(lbl_arr, len(windows_data), axis=0)
            elif lbl_arr.shape[0] == len(windows_data):
                win_labels = lbl_arr
            else:
                raise WindowingError(
                    f"Cannot align continuous labels of length {lbl_arr.shape[0]} to {len(windows_data)} windows"
                )

        new_ds = EEGDataset(
            identity=DatasetIdentity(
                dataset_id=f"{dataset.identity.dataset_id}_windowed",
                dataset_version=dataset.identity.dataset_version,
                logical_name=dataset.identity.logical_name,
            ),
            representation_type=RepresentationType.EPOCHED_EEG,
            data=ep_arr,
            axes=("trials", "channels", "time"),
            sampling_frequency=dataset.sampling_frequency,
            units=dataset.units,
            channels=dataset.channels,
            samples=tuple(sample_refs),
            windows=tuple(win_refs),
            labels=win_labels,
            label_spec=dataset.label_spec,
            preprocessing_state=dataset.preprocessing_state,
            provenance=dataset.provenance,
            metadata={
                **dataset.metadata,
                "windowing": {
                    "window_sec": cfg.window_sec,
                    "window_samples": win_samp,
                    "step_samples": step_samp,
                    "padded_windows": padded_count,
                },
            },
        )
        return WindowingResult(
            dataset=new_ds,
            n_windows=len(windows_data),
            window_samples=win_samp,
            step_samples=step_samp,
            padded_windows=padded_count,
        )

    def segment_by_annotations(
        self,
        dataset: EEGDataset,
        cfg: WindowingConfig,
        annotations: list[dict[str, object]] | tuple[dict[str, object], ...],
        label_mapping: dict[str, int],
        *,
        stop_at_next_event: bool = True,
        parent_subject_id: Field[str] | None = None,
        parent_session_id: Field[str] | None = None,
        parent_trial_id: Field[str] | None = None,
        parent_stimulus_id: Field[str] | None = None,
        parent_group_id: Field[str] | None = None,
    ) -> WindowingResult:
        """Segment ``continuous_eeg`` into event-anchored windows preserving event labels & identities."""
        if dataset.representation_type != RepresentationType.CONTINUOUS_EEG:
            raise WindowingError(f"Event-anchored windowing requires continuous_eeg, got {dataset.representation_type.value}")
        if dataset.sampling_frequency.state not in {FieldState.KNOWN, FieldState.DECLARED} or dataset.sampling_frequency.value is None:
            raise WindowingError("Windowing requires known/declared sampling_frequency")

        sfreq = float(dataset.sampling_frequency.value)
        win_samp = int(round(cfg.window_sec * sfreq))
        if win_samp <= 0:
            raise WindowingError(f"window_sec={cfg.window_sec} * sfreq={sfreq} produced <= 0 samples")
        if cfg.step_sec is not None:
            step_samp = int(round(cfg.step_sec * sfreq))
        elif cfg.overlap is not None:
            step_samp = int(round(win_samp * (1.0 - cfg.overlap)))
        else:
            step_samp = win_samp
        if step_samp <= 0:
            raise WindowingError(f"Computed step_samples={step_samp} must be > 0")

        arr = dataset.data
        _, n_total = arr.shape
        parent_rec_id = dataset.identity.dataset_id
        subj_f = parent_subject_id or (dataset.samples[0].subject_id if dataset.samples else Field.missing("no subject_id"))
        sess_f = parent_session_id or (dataset.samples[0].session_id if dataset.samples else Field.missing("no session_id"))
        grp_f = parent_group_id or (dataset.samples[0].group_id if dataset.samples else Field.not_applicable("group_id not supplied"))

        sorted_anns = sorted(annotations, key=lambda a: float(a["onset_sec"]))
        windows_data: list[np.ndarray] = []
        win_refs: list[WindowRef] = []
        sample_refs: list[SampleRef] = []
        win_labels: list[int] = []
        stimulus_id_fallback_used = False

        for ev_idx, ann in enumerate(sorted_anns):
            desc = str(ann["description"]).strip()
            if desc not in label_mapping:
                raise WindowingError(f"Unknown or unmapped annotation description: {desc!r}")
            lbl_id = int(label_mapping[desc])
            onset_samp = int(round(float(ann["onset_sec"]) * sfreq))
            dur_samp = int(round(float(ann.get("duration_sec", 0.0)) * sfreq))
            end_bound = onset_samp + dur_samp if dur_samp > 0 else n_total
            if stop_at_next_event and ev_idx + 1 < len(sorted_anns):
                next_onset = int(round(float(sorted_anns[ev_idx + 1]["onset_sec"]) * sfreq))
                end_bound = min(end_bound, next_onset)
            end_bound = min(end_bound, n_total)

            ev_trial_f = (
                Field.known(str(ann["trial_id"]), source="event_annotation")
                if "trial_id" in ann and ann["trial_id"] is not None
                else Field.known(f"{parent_rec_id}_ev{ev_idx}", source="event_windowing")
            )
            if "stimulus_id" in ann and ann["stimulus_id"] is not None:
                ev_stim_f = Field.known(str(ann["stimulus_id"]), source="event_annotation")
            else:
                stimulus_id_fallback_used = True
                ev_stim_f = Field.known(f"{parent_rec_id}_ev{ev_idx}", source="event_windowing")

            start = onset_samp
            while start + win_samp <= end_bound:
                end = start + win_samp
                windows_data.append(arr[:, start:end])
                wid = short_id("evw", {"rec": parent_rec_id, "ev": ev_idx, "s": start, "e": end})
                win_refs.append(WindowRef(
                    window_id=wid,
                    parent_recording_id=parent_rec_id,
                    start_sample=start,
                    end_sample=end,
                ))
                sample_refs.append(SampleRef(
                    sample_id=wid,
                    subject_id=subj_f,
                    session_id=sess_f,
                    trial_id=ev_trial_f,
                    stimulus_id=ev_stim_f,
                    window_id=Field.known(wid, source="event_windowing"),
                    group_id=grp_f,
                ))
                win_labels.append(lbl_id)
                start += step_samp

        if not windows_data:
            raise WindowingError("Event-anchored windowing produced 0 valid windows")

        if stimulus_id_fallback_used:
            import warnings as _warn

            _warn.warn(
                "WindowingEngine.segment_by_annotations: annotations lack stimulus_id; falling back to per-recording IDs (P09 invalid).",
                UserWarning,
                stacklevel=2,
            )

        new_ds = EEGDataset(
            identity=DatasetIdentity(
                dataset_id=f"{dataset.identity.dataset_id}_ev_windowed",
                dataset_version=dataset.identity.dataset_version,
                logical_name=dataset.identity.logical_name,
            ),
            representation_type=RepresentationType.EPOCHED_EEG,
            data=np.stack(windows_data, axis=0),
            axes=("trials", "channels", "time"),
            sampling_frequency=dataset.sampling_frequency,
            units=dataset.units,
            channels=dataset.channels,
            samples=tuple(sample_refs),
            windows=tuple(win_refs),
            labels=np.asarray(win_labels, dtype=np.int64),
            label_spec=dataset.label_spec,
            preprocessing_state=dataset.preprocessing_state,
            provenance=dataset.provenance,
            metadata={
                **dataset.metadata,
                "windowing": {
                    "mode": "event_anchored",
                    "window_sec": cfg.window_sec,
                    "window_samples": win_samp,
                    "step_samples": step_samp,
                    "stop_at_next_event": stop_at_next_event,
                    "n_events": len(sorted_anns),
                    "stimulus_id_fallback_used": stimulus_id_fallback_used,
                },
                "stimulus_id_fallback_used": stimulus_id_fallback_used,
            },
        )
        return WindowingResult(
            dataset=new_ds,
            n_windows=len(windows_data),
            window_samples=win_samp,
            step_samples=step_samp,
            padded_windows=0,
        )
