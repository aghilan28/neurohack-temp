"""Phase 3 Signal Structure Interpreter: explicit axis handling, variable-length trials, and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict

from emolab.config import EmolabConfig
from emolab.contracts import (
    ChannelMeta,
    DatasetIdentity,
    EEGDataset,
    Field,
    FieldState,
    ProvenanceRecord,
    RepresentationType,
    SampleRef,
)

from .adaptability import DatasetInterpreter, InterpretationResult, append_provenance_step
from .adapters.base import SemanticMapping
from .discovery import DatasetDiscoveryResult
from .exceptions import InterpretationError
from .mat_interpreter import InterpreterLimits, MatInterpreter, discover_dynamic_trial_fields
from .payload import RawPayload
from .profile import DatasetProfileConfig


class SignalValidationStatus(str, Enum):
    VALID = "valid"
    VALID_WITH_WARNINGS = "valid_with_warnings"
    INCOMPLETE = "incomplete"
    AMBIGUOUS = "ambiguous"
    UNSUPPORTED = "unsupported"
    INVALID = "invalid"


class AxisInterpretationRecord(BaseModel):
    """Audit record of explicit signal-axis interpretation and permutation."""

    model_config = ConfigDict(frozen=True)

    original_shape: tuple[int, ...]
    resulting_shape: tuple[int, ...]
    declared_axes: tuple[str, ...]
    canonical_axes: tuple[str, ...]
    permutation: tuple[int, ...]


class SignalStructureReport(BaseModel):
    """Pre-canonical signal structure validation summary."""

    model_config = ConfigDict(frozen=True)

    status: SignalValidationStatus
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    checks: dict[str, str] = {}


_CANONICAL_2D = ("channels", "time")
_CANONICAL_3D = ("trials", "channels", "time")
_AXIS_ALIASES = {
    "ch": "channels",
    "channel": "channels",
    "channels": "channels",
    "t": "time",
    "sample": "time",
    "samples": "time",
    "time": "time",
    "timepoints": "time",
    "trial": "trials",
    "trials": "trials",
    "epoch": "trials",
    "epochs": "trials",
}


def interpret_axes(
    arr: np.ndarray,
    declared_axes: Optional[tuple[str, ...]],
    *,
    expected_representation: Optional[RepresentationType] = None,
    source_label: str = "<array>",
) -> tuple[np.ndarray, AxisInterpretationRecord]:
    """Explicitly interpret and permute signal axes without heuristic guessing."""
    if not isinstance(arr, np.ndarray):
        raise InterpretationError(f"Expected numpy.ndarray for {source_label}, got {type(arr).__name__}")
    if arr.ndim == 0 or any(d <= 0 for d in arr.shape):
        raise InterpretationError(
            f"Empty or scalar array shape {arr.shape} cannot be interpreted for {source_label}",
            context={"source": source_label, "shape": arr.shape},
        )
    if not declared_axes:
        raise InterpretationError(
            f"Ambiguous signal orientation for {source_label} (shape={arr.shape}): explicit axes.order is required",
            context={"source": source_label, "shape": arr.shape},
        )
    if len(declared_axes) != arr.ndim:
        raise InterpretationError(
            f"Axis count mismatch for {source_label}: declared {declared_axes} (len={len(declared_axes)}) != ndim={arr.ndim}",
            context={"source": source_label, "declared_axes": declared_axes, "shape": arr.shape},
        )

    norm_axes = tuple(_AXIS_ALIASES.get(a.strip().lower(), a.strip().lower()) for a in declared_axes)
    if len(set(norm_axes)) != len(norm_axes):
        raise InterpretationError(
            f"Duplicate axis names in {declared_axes} for {source_label}",
            context={"source": source_label, "declared_axes": declared_axes},
        )

    if arr.ndim == 2:
        if set(norm_axes) != set(_CANONICAL_2D):
            raise InterpretationError(
                f"Unsupported 2-D signal axes {declared_axes} for {source_label}; expected channels & time/samples",
                context={"source": source_label, "declared_axes": declared_axes},
            )
        if expected_representation == RepresentationType.EPOCHED_EEG:
            raise InterpretationError(
                f"Expected 3-D EPOCHED_EEG but got 2-D shape {arr.shape} for {source_label}",
                context={"source": source_label, "shape": arr.shape},
            )
        target = _CANONICAL_2D
    elif arr.ndim == 3:
        if set(norm_axes) != set(_CANONICAL_3D):
            raise InterpretationError(
                f"Unsupported 3-D signal axes {declared_axes} for {source_label}; expected trials, channels & time/samples",
                context={"source": source_label, "declared_axes": declared_axes},
            )
        if expected_representation == RepresentationType.CONTINUOUS_EEG:
            raise InterpretationError(
                f"Expected 2-D CONTINUOUS_EEG but got 3-D shape {arr.shape} for {source_label}",
                context={"source": source_label, "shape": arr.shape},
            )
        target = _CANONICAL_3D
    else:
        raise InterpretationError(
            f"Unsupported signal ndim={arr.ndim} (shape={arr.shape}) for {source_label}",
            context={"source": source_label, "shape": arr.shape},
        )

    perm = tuple(norm_axes.index(ax) for ax in target)
    out = arr if perm == tuple(range(arr.ndim)) else np.ascontiguousarray(np.transpose(arr, perm))
    rec = AxisInterpretationRecord(
        original_shape=tuple(int(d) for d in arr.shape),
        resulting_shape=tuple(int(d) for d in out.shape),
        declared_axes=tuple(declared_axes),
        canonical_axes=target,
        permutation=perm,
    )
    return out, rec


@dataclass(frozen=True)
class ExtractedTrial:
    """Single extracted EEG trial preserving unequal sample lengths and provenance."""

    trial_id: str
    trial_index: int
    source_path: str
    source_field: str
    data: np.ndarray  # canonical (channels, time)
    original_shape: tuple[int, ...]
    sampling_frequency: Field[float] = field(default_factory=lambda: Field.unknown("not resolved"))
    units: Field[str] = field(default_factory=lambda: Field.unknown("not resolved"))
    channels: tuple[ChannelMeta, ...] = ()
    label: Optional[Any] = None
    event_info: dict[str, Any] = field(default_factory=dict)
    axis_record: Optional[AxisInterpretationRecord] = None
    provenance: Optional[ProvenanceRecord] = None

    @property
    def n_channels(self) -> int:
        return int(self.data.shape[0])

    @property
    def n_samples(self) -> int:
        return int(self.data.shape[1])

    def to_canonical_dataset(self, *, dataset_id: Optional[str] = None) -> EEGDataset:
        """Convert this individual trial into a canonical ``CONTINUOUS_EEG`` ``EEGDataset`` without padding/truncation."""
        return EEGDataset(
            identity=DatasetIdentity(
                dataset_id=dataset_id or self.trial_id,
                dataset_version="trial_v1",
                logical_name=Path(self.source_path).name if self.source_path else self.trial_id,
            ),
            representation_type=RepresentationType.CONTINUOUS_EEG,
            data=self.data,
            axes=_CANONICAL_2D,
            sampling_frequency=self.sampling_frequency,
            units=self.units,
            channels=self.channels,
            samples=(
                SampleRef(
                    sample_id=self.trial_id,
                    subject_id=Field.missing("deferred to Phase 4"),
                    session_id=Field.missing("deferred to Phase 4"),
                    trial_id=Field.known(self.trial_id, source=self.source_field),
                ),
            ),
            provenance=self.provenance,
            metadata={"source_field": self.source_field, "event_info": self.event_info},
        )


@dataclass(frozen=True)
class TrialCollection:
    """Ordered collection of extracted trials preserving unequal sample lengths."""

    trials: tuple[ExtractedTrial, ...]

    @property
    def has_variable_lengths(self) -> bool:
        return len({t.n_samples for t in self.trials}) > 1

    @property
    def sample_lengths(self) -> tuple[int, ...]:
        return tuple(t.n_samples for t in self.trials)

    @property
    def channel_counts(self) -> tuple[int, ...]:
        return tuple(t.n_channels for t in self.trials)

    def validate(self) -> SignalStructureReport:
        errors: list[str] = []
        warnings: list[str] = []
        checks: dict[str, str] = {}
        if not self.trials:
            errors.append("TrialCollection contains 0 trials")
            return SignalStructureReport(status=SignalValidationStatus.INVALID, errors=tuple(errors), checks={"trials": "FAIL"})

        ch_set = set(self.channel_counts)
        if len(ch_set) > 1:
            errors.append(f"Inconsistent channel counts across trials: {sorted(ch_set)}")
            checks["channels"] = "FAIL"
        else:
            checks["channels"] = "PASS"

        for t in self.trials:
            if t.data.ndim != 2 or t.n_samples <= 0 or t.n_channels <= 0:
                errors.append(f"Invalid trial {t.trial_id!r} shape {t.data.shape}")
            elif not np.isfinite(t.data).all():
                warnings.append(f"Trial {t.trial_id!r} contains NaN/Inf values")

        if self.has_variable_lengths:
            warnings.append(f"Variable-length trials preserved: lengths={sorted(set(self.sample_lengths))}")

        status = (
            SignalValidationStatus.INVALID
            if errors
            else (SignalValidationStatus.VALID_WITH_WARNINGS if warnings else SignalValidationStatus.VALID)
        )
        return SignalStructureReport(status=status, errors=tuple(errors), warnings=tuple(warnings), checks=checks)


def extract_trials_from_container(
    container: Any,
    *,
    source_path: str,
    source_field: str,
    declared_axes: Optional[tuple[str, ...]],
    trial_prefix: str = "trial",
    sampling_frequency: Optional[Field[float]] = None,
    units: Optional[Field[str]] = None,
    provenance: Optional[ProvenanceRecord] = None,
) -> TrialCollection:
    """Extract equal- or variable-length trials from cells, structs, dynamic fields, or 3-D arrays."""
    sf = sampling_frequency or Field.unknown("not resolved")
    un = units or Field.unknown("not resolved")
    extracted: list[ExtractedTrial] = []

    if isinstance(container, dict):
        dyn_keys = discover_dynamic_trial_fields(list(container.keys()), prefix=trial_prefix)
        if not dyn_keys:
            raise InterpretationError(
                f"No dynamic trial fields with prefix {trial_prefix!r} found in {source_field!r}",
                context={"file": source_path, "available": sorted(container.keys())},
            )
        for idx, k in enumerate(dyn_keys):
            arr = container[k]
            if not isinstance(arr, np.ndarray):
                raise InterpretationError(
                    f"Trial field {k!r} is not a numeric array ({type(arr).__name__})",
                    context={"file": source_path, "field": k},
                )
            c_arr, ax_rec = interpret_axes(
                arr,
                declared_axes,
                expected_representation=RepresentationType.CONTINUOUS_EEG,
                source_label=f"{source_field}.{k}",
            )
            extracted.append(
                ExtractedTrial(
                    trial_id=k,
                    trial_index=idx,
                    source_path=source_path,
                    source_field=f"{source_field}.{k}",
                    data=c_arr,
                    original_shape=ax_rec.original_shape,
                    sampling_frequency=sf,
                    units=un,
                    axis_record=ax_rec,
                    provenance=append_provenance_step(provenance, component="signal_interpreter", step=f"extract_{k}"),
                )
            )
    elif isinstance(container, list):
        if not container:
            raise InterpretationError(f"Empty cell/trial list at {source_field!r}", context={"file": source_path})
        for idx, item in enumerate(container):
            if not isinstance(item, np.ndarray):
                raise InterpretationError(
                    f"Trial cell[{idx}] at {source_field!r} is not a numeric array ({type(item).__name__})",
                    context={"file": source_path, "index": idx},
                )
            c_arr, ax_rec = interpret_axes(item, declared_axes, source_label=f"{source_field}[{idx}]")
            extracted.append(
                ExtractedTrial(
                    trial_id=f"{trial_prefix}_{idx}",
                    trial_index=idx,
                    source_path=source_path,
                    source_field=f"{source_field}[{idx}]",
                    data=c_arr,
                    original_shape=ax_rec.original_shape,
                    sampling_frequency=sf,
                    units=un,
                    axis_record=ax_rec,
                    provenance=append_provenance_step(provenance, component="signal_interpreter", step=f"extract_cell_{idx}"),
                )
            )
    elif isinstance(container, np.ndarray) and container.ndim == 3:
        c_arr, ax_rec = interpret_axes(
            container,
            declared_axes,
            expected_representation=RepresentationType.EPOCHED_EEG,
            source_label=source_field,
        )
        for idx in range(c_arr.shape[0]):
            extracted.append(
                ExtractedTrial(
                    trial_id=f"{trial_prefix}_{idx}",
                    trial_index=idx,
                    source_path=source_path,
                    source_field=f"{source_field}[{idx}]",
                    data=c_arr[idx],
                    original_shape=ax_rec.original_shape,
                    sampling_frequency=sf,
                    units=un,
                    axis_record=ax_rec,
                    provenance=append_provenance_step(provenance, component="signal_interpreter", step=f"slice_epoch_{idx}"),
                )
            )
    else:
        raise InterpretationError(
            f"Unsupported trial container type {type(container).__name__} at {source_field!r}",
            context={"file": source_path, "field": source_field},
        )

    return TrialCollection(trials=tuple(extracted))


def validate_signal_structure(
    arr: np.ndarray,
    *,
    expected_representation: RepresentationType,
    sampling_frequency: Field[float],
    units: Field[str],
    channels: tuple[ChannelMeta, ...] = (),
) -> SignalStructureReport:
    """Validate array dimensions, types, finiteness, sfreq, and channel consistency."""
    errors: list[str] = []
    warnings: list[str] = []
    checks: dict[str, str] = {}

    if not isinstance(arr, np.ndarray) or arr.size == 0 or any(d <= 0 for d in arr.shape):
        errors.append("Signal array is empty or invalid")
        checks["array"] = "FAIL"
    elif not (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
        errors.append(f"Signal dtype must be numeric, got {arr.dtype}")
        checks["array"] = "FAIL"
    else:
        checks["array"] = "PASS"
        if not np.isfinite(arr).all():
            warnings.append("Signal contains NaN or Inf values")

    exp_ndim = 2 if expected_representation == RepresentationType.CONTINUOUS_EEG else 3
    if isinstance(arr, np.ndarray) and arr.ndim != exp_ndim:
        errors.append(f"{expected_representation.value} requires {exp_ndim}-D array, got {arr.ndim}-D {arr.shape}")
        checks["dimensions"] = "FAIL"
    else:
        checks["dimensions"] = "PASS"

    if sampling_frequency.state not in {FieldState.KNOWN, FieldState.DECLARED} or not sampling_frequency.value:
        errors.append("Sampling frequency is missing/unknown")
        checks["sampling_frequency"] = "FAIL"
    else:
        checks["sampling_frequency"] = "PASS"

    if units.state in {FieldState.UNKNOWN, FieldState.MISSING}:
        warnings.append(f"Signal units state is {units.state.value}")

    if channels and isinstance(arr, np.ndarray) and arr.ndim == exp_ndim:
        ch_dim = arr.shape[0] if exp_ndim == 2 else arr.shape[1]
        if len(channels) != ch_dim:
            errors.append(f"Channel metadata count ({len(channels)}) != signal channels ({ch_dim})")
            checks["channels"] = "FAIL"
        else:
            checks["channels"] = "PASS"

    status = (
        SignalValidationStatus.INVALID
        if errors
        else (SignalValidationStatus.VALID_WITH_WARNINGS if warnings else SignalValidationStatus.VALID)
    )
    return SignalStructureReport(status=status, errors=tuple(errors), warnings=tuple(warnings), checks=checks)


class UniversalDatasetInterpreter(DatasetInterpreter):
    """Phase 3 DatasetInterpreter connecting Phase 2 profiles and MatInterpreter to Phase 1 boundaries."""

    def __init__(self, limits: Optional[InterpreterLimits] = None) -> None:
        self.mat_interpreter = MatInterpreter(limits=limits)

    def interpret(
        self,
        discovery: DatasetDiscoveryResult,
        *,
        config: Optional[EmolabConfig] = None,
        mapping: Optional[SemanticMapping] = None,
        profile: Optional[DatasetProfileConfig] = None,
    ) -> InterpretationResult:
        import fnmatch
        from .discovery import FileRole

        if discovery.is_single_file:
            candidates = list(discovery.files)
        else:
            role_signal = [
                f for f in discovery.candidate_data_files
                if f.role in {
                    FileRole.RAW_EEG,
                    FileRole.PREPROCESSED_EEG,
                    FileRole.PRE_EXTRACTED_FEATURES,
                    FileRole.UNRECOGNIZED,
                }
            ]
            candidates = role_signal if role_signal else list(discovery.candidate_data_files)
            if profile and profile.files.ignored_patterns:
                candidates = [
                    f for f in candidates
                    if not any(fnmatch.fnmatch(f.relative_path, pat) for pat in profile.files.ignored_patterns)
                ]
            if profile and profile.files.signal_patterns:
                candidates = [
                    f for f in candidates
                    if any(fnmatch.fnmatch(f.relative_path, pat) for pat in profile.files.signal_patterns)
                ]
            if profile and profile.files.auxiliary_patterns:
                candidates = [
                    f for f in candidates
                    if not any(fnmatch.fnmatch(f.relative_path, pat) for pat in profile.files.auxiliary_patterns)
                ]
        if not candidates:
            raise InterpretationError(f"No candidate data files found under {discovery.root_path}")

        nested_path = (
            (profile.signals.nested_field_path or profile.signals.data_path)
            if profile
            else None
        )
        eff_adapter_id = profile.signals.adapter_id if profile else None
        if eff_adapter_id:
            from .adapters import create_default_adapter_registry

            create_default_adapter_registry().get(eff_adapter_id)
        declared_axes = profile.axes.order if profile and profile.axes.order else None
        if not declared_axes and profile and profile.trials.trial_dimension:
            declared_axes = (profile.trials.trial_dimension, "channels", "time")
        force_var_len = bool(profile.trials.variable_length) if profile and profile.trials.variable_length is not None else None
        _missing_policy = profile.labels.missing_policy if profile else "error"
        _role_overrides: dict[str, list[str]] = {}
        if profile:
            for r_attr, r_files in (
                ("metadata", profile.files.metadata_patterns),
                ("labels", profile.files.label_patterns),
                ("events", profile.files.event_patterns),
                ("sidecars", profile.files.sidecar_patterns),
            ):
                if r_files:
                    _role_overrides[r_attr] = [
                        f.relative_path for f in discovery.files
                        if any(fnmatch.fnmatch(f.relative_path, pat) for pat in r_files)
                    ]
        rep_str = profile.structure.representation if profile else None
        rep_enum = RepresentationType(rep_str) if rep_str else None
        sf_val = profile.sampling.sfreq_hz if profile else (config.signal.sfreq_hz if config else None)
        sf_field = Field.declared(sf_val, source="profile") if sf_val is not None else Field.unknown("not resolved")
        u_val = profile.sampling.units if profile else (config.signal.units if config else None)
        u_field = Field.declared(u_val, source="profile") if u_val is not None else Field.unknown("not resolved")

        payloads: list[RawPayload] = []
        trial_collections: dict[str, TrialCollection] = {}
        notes: list[str] = []
        prov: Optional[ProvenanceRecord] = None

        for entry in candidates:
            if entry.extension in {".mat", ".h5", ".hdf5"} and nested_path:
                extracted = self.mat_interpreter.resolve_path(entry.path, nested_path)
                prov = append_provenance_step(
                    prov,
                    component="universal_dataset_interpreter",
                    step=f"resolve_path:{nested_path}",
                    source_id=entry.filename,
                    source_path=entry.path,
                )
                if isinstance(extracted, (list, dict)) or (isinstance(extracted, np.ndarray) and extracted.ndim == 3):
                    tc = extract_trials_from_container(
                        extracted,
                        source_path=entry.path,
                        source_field=nested_path,
                        declared_axes=declared_axes,
                        sampling_frequency=sf_field,
                        units=u_field,
                        provenance=prov,
                    )
                    report = tc.validate()
                    if report.status == SignalValidationStatus.INVALID:
                        raise InterpretationError(
                            f"Invalid extracted trials in {entry.relative_path}: {list(report.errors)}",
                            context={"file": entry.relative_path, "errors": list(report.errors)},
                        )
                    # BLK-18: extract MATLAB event/marker/stim/trig metadata from already-parsed container
                    # without a second scipy.io.loadmat pass or broad except Exception: pass.
                    extracted_events: dict[str, Any] = {}
                    event_errors: list[str] = []
                    if isinstance(extracted, dict):
                        for ek, ev in extracted.items():
                            if any(tok in ek.lower() for tok in ("stim", "event", "marker", "trig")):
                                try:
                                    if isinstance(ev, np.ndarray):
                                        extracted_events[ek] = ev.reshape(-1).tolist() if ev.size <= 256 else list(ev.shape)
                                    else:
                                        extracted_events[ek] = ev
                                except (ValueError, KeyError, NotImplementedError) as exc:
                                    event_errors.append(f"{ek}: {exc}")
                    if extracted_events:
                        from dataclasses import replace as _dc_replace_ev

                        tc = TrialCollection(
                            trials=tuple(
                                _dc_replace_ev(t, event_info={**t.event_info, **extracted_events})
                                for t in tc.trials
                            ),
                        )
                    trial_collections[entry.relative_path] = tc
                    notes.append(f"{entry.relative_path}: extracted {len(tc.trials)} trials (variable_length={tc.has_variable_lengths})")
                    is_var = tc.has_variable_lengths if force_var_len is None else (tc.has_variable_lengths or force_var_len)
                    if not is_var and len(set(tc.channel_counts)) == 1:
                        mat_data = np.stack([t.data for t in tc.trials], axis=0)
                        mat_axes: tuple[str, ...] = ("trials", "channels", "time")
                        rep_enum = RepresentationType.EPOCHED_EEG
                        trial_bounds = ()
                        hist_note = "trials->epoched_stack"
                    else:
                        mat_data = np.concatenate([t.data for t in tc.trials], axis=1)
                        mat_axes = ("channels", "time")
                        rep_enum = RepresentationType.CONTINUOUS_EEG
                        offset = 0
                        bounds_list: list[tuple[str, int, int]] = []
                        for t in tc.trials:
                            bounds_list.append((t.trial_id, offset, offset + t.n_samples))
                            offset += t.n_samples
                        trial_bounds = tuple(bounds_list)
                        hist_note = "trials->per_trial_continuous"
                    prov = append_provenance_step(prov, component="universal_dataset_interpreter", step=hist_note)
                    payloads.append(
                        RawPayload(
                            source_path=entry.path,
                            physical_format=entry.extension.lstrip(".").upper(),
                            reader_id="mat_interpreter",
                            data=mat_data,
                            axes=mat_axes,
                            sampling_frequency=sf_field,
                            channel_units=Field.declared((u_val,), source="profile") if u_val else Field.unknown("not resolved"),
                            epoch_info={"n_trials": len(tc.trials), "sample_lengths": tc.sample_lengths},
                            raw_metadata={
                                "nested_field_path": nested_path,
                                "variable_length": is_var,
                                "trial_boundaries": trial_bounds,
                                "trial_ids": tuple(t.trial_id for t in tc.trials),
                                **({"event_info": extracted_events, "events": extracted_events} if extracted_events else {}),
                                **({"event_extraction_errors": event_errors} if event_errors else {}),
                            },
                            provenance=prov,
                        )
                    )
                elif isinstance(extracted, np.ndarray) and extracted.ndim == 2:
                    c_arr, ax_rec = interpret_axes(
                        extracted,
                        declared_axes,
                        expected_representation=rep_enum or RepresentationType.CONTINUOUS_EEG,
                        source_label=f"{entry.relative_path}:{nested_path}",
                    )
                    payloads.append(
                        RawPayload(
                            source_path=entry.path,
                            physical_format=entry.extension.lstrip(".").upper(),
                            reader_id="mat_interpreter",
                            data=c_arr,
                            axes=ax_rec.canonical_axes,
                            sampling_frequency=sf_field,
                            channel_units=Field.declared((u_val,), source="profile") if u_val else Field.unknown("not resolved"),
                            raw_metadata={"nested_field_path": nested_path, "axis_record": ax_rec.model_dump()},
                            provenance=prov,
                        )
                    )
                else:
                    raise InterpretationError(
                        f"Resolved object at {nested_path!r} in {entry.relative_path} has unsupported type {type(extracted).__name__}",
                        context={"file": entry.relative_path, "path": nested_path},
                    )
            else:
                from dataclasses import replace as _dc_replace
                from .readers import create_default_reader_registry

                reg = create_default_reader_registry()
                if profile and profile.signals.reader_id:
                    rdr = reg.get(profile.signals.reader_id)
                else:
                    rdr, _ = reg.select_for_file(entry.path)
                pld = rdr.read(entry.path)
                eff_arr_key = (
                    (mapping.array_key if mapping else None)
                    or (config.dataset.array_key if config else None)
                    or nested_path
                )
                eff_lbl_key = (
                    (profile.labels.field_or_column if profile and profile.labels.field_or_column else None)
                    or (mapping.label_key if mapping else None)
                    or (config.dataset.label_key if config else None)
                )
                if pld.data is None and pld.named_arrays:
                    sel_arr = pld.named_arrays.get(eff_arr_key) if eff_arr_key else None
                    if sel_arr is None:
                        cands_3d = [v for v in pld.named_arrays.values() if isinstance(v, np.ndarray) and v.ndim == 3 and np.issubdtype(v.dtype, np.number)]
                        if len(cands_3d) == 1:
                            sel_arr = cands_3d[0]
                        elif len(pld.named_arrays) == 1:
                            sel_arr = next(iter(pld.named_arrays.values()))
                    if sel_arr is not None:
                        extra_raw = dict(pld.raw_metadata)
                        if eff_lbl_key:
                            if eff_lbl_key not in pld.named_arrays:
                                raise InterpretationError(f"Declared label field {eff_lbl_key!r} not found in {entry.relative_path}")
                            lbl_arr = np.asarray(pld.named_arrays[eff_lbl_key])
                            if profile and (profile.labels.label_type == "continuous_rating" or profile.labels.rating_dimensions):
                                dims = profile.labels.rating_dimensions or (eff_lbl_key,)
                                if lbl_arr.ndim == 2 and lbl_arr.shape[1] == len(dims):
                                    extra_raw["continuous_ratings"] = {d: lbl_arr[:, i].astype(np.float64) for i, d in enumerate(dims)}
                                else:
                                    extra_raw["continuous_ratings"] = {dims[0]: lbl_arr.reshape(-1).astype(np.float64)}
                            else:
                                extra_raw["labels"] = lbl_arr.reshape(-1).tolist()
                        if profile and profile.labels.rating_dimensions and "continuous_ratings" not in extra_raw:
                            ratings_dict: dict[str, np.ndarray] = {}
                            for rdim in profile.labels.rating_dimensions:
                                for cand_k in (rdim, f"labels_{rdim}"):
                                    if cand_k in pld.named_arrays:
                                        ratings_dict[rdim] = np.asarray(pld.named_arrays[cand_k], dtype=np.float64).reshape(-1)
                                        break
                            if ratings_dict:
                                extra_raw["continuous_ratings"] = ratings_dict
                        ext_ids: dict[str, list[str]] = {}
                        id_sources = {
                            "subject_id": (profile.identities.subject_source if profile else None) or (mapping.subject_key if mapping else None) or (config.dataset.subject_key if config else None),
                            "session_id": (profile.identities.session_source if profile else None) or (mapping.session_key if mapping else None) or (config.dataset.session_key if config else None),
                            "trial_id": (profile.identities.trial_source if profile else None) or (mapping.trial_key if mapping else None) or (config.dataset.trial_key if config else None),
                            "stimulus_id": (profile.identities.stimulus_source if profile else None) or (mapping.stimulus_key if mapping else None) or (config.dataset.stimulus_key if config else None),
                            "group_id": (profile.identities.group_source if profile else None) or (mapping.group_key if mapping else None) or (config.dataset.group_key if config else None),
                        }
                        for id_f, src_k in id_sources.items():
                            if src_k and src_k in pld.named_arrays:
                                ext_ids[id_f] = [str(x) for x in np.asarray(pld.named_arrays[src_k]).reshape(-1).tolist()]
                        if ext_ids:
                            extra_raw["extracted_identities"] = ext_ids
                        pld = _dc_replace(pld, data=sel_arr, raw_metadata=extra_raw)
                elif pld.data is None and pld.tabular_data is not None:
                    df = pld.tabular_data
                    lbl_col = (
                        (profile.labels.field_or_column if profile and profile.labels.field_or_column else None)
                        or (mapping.label_field if mapping else None)
                        or (config.labels.target_field if config else None)
                    )
                    id_cols = {
                        "subject_id": (profile.identities.subject_source if profile else None) or (mapping.subject_field if mapping else None) or (config.metadata.subject_field if config else None),
                        "session_id": (profile.identities.session_source if profile else None) or (mapping.session_field if mapping else None) or (config.metadata.session_field if config else None),
                        "trial_id": (profile.identities.trial_source if profile else None) or (mapping.trial_field if mapping else None) or (config.metadata.trial_field if config else None),
                        "stimulus_id": (profile.identities.stimulus_source if profile else None) or (mapping.stimulus_field if mapping else None) or (config.metadata.stimulus_field if config else None),
                        "group_id": (profile.identities.group_source if profile else None) or (mapping.group_field if mapping else None) or (config.metadata.group_field if config else None),
                    }
                    exclude_cols = {c for c in (lbl_col, *id_cols.values()) if c}
                    feat_cols = list(mapping.feature_columns) if (mapping and mapping.feature_columns) else (
                        list(config.metadata.feature_columns) if (config and config.metadata.feature_columns) else [
                            c for c in pld.raw_metadata.get("numeric_columns", ()) if c not in exclude_cols
                        ]
                    )
                    if feat_cols:
                        extra_raw = dict(pld.raw_metadata)
                        if lbl_col:
                            if lbl_col not in df.columns:
                                raise InterpretationError(f"Declared label column {lbl_col!r} not found in {entry.relative_path}")
                            extra_raw["labels"] = df[lbl_col].tolist()
                        ext_ids = {}
                        for id_f, col_k in id_cols.items():
                            if col_k and col_k in df.columns:
                                ext_ids[id_f] = [str(x) for x in df[col_k].tolist()]
                        if ext_ids:
                            extra_raw["extracted_identities"] = ext_ids
                        pld = _dc_replace(
                            pld,
                            data=df[feat_cols].to_numpy(dtype=np.float64),
                            column_names=tuple(feat_cols),
                            raw_metadata=extra_raw,
                        )
                payloads.append(pld)
                prov = append_provenance_step(
                    pld.provenance,
                    component="universal_dataset_interpreter",
                    step=f"read:{rdr.reader_id}",
                )

        return InterpretationResult(
            discovery=discovery,
            payloads=tuple(payloads),
            proposed_representation=rep_enum,
            structural_notes=tuple(notes),
            metadata={
                "trial_collections": trial_collections,
                "role_overrides": _role_overrides,
                "missing_label_policy": _missing_policy,
                "organization": profile.structure.organization if profile else None,
                "adapter_id": eff_adapter_id,
            },
            provenance=prov,
        )
