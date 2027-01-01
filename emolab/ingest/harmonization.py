"""Phase 4 Metadata, Identity, Label, Channel, and Signal Harmonization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field as PydField

from emolab.config import EmolabConfig
from emolab.contracts import (
    ChannelMeta,
    DatasetIdentity,
    EEGDataset,
    Field,
    FieldState,
    LabelSpec,
    MissingLabelPolicy,
    OperationStatus,
    PreprocessingState,
    RepresentationType,
    SampleRef,
    TaskType,
)

from .adaptability import (
    CanonicalNormalizer,
    CompatibilityReport,
    InterpretationResult,
    MetadataLabelResolver,
    NormalizationResult,
    ResolutionResult,
    append_provenance_step,
)
from .adapters.base import SemanticMapping, decode_identity_value, normalize_label_token
from .exceptions import (
    ChannelCompatibilityError,
    CompatibilityValidationError,
    IdentityConflictError,
    MappingValidationError,
    MetadataJoinError,
)
from .profile import DatasetProfileConfig, PreprocessingHistorySection

_IDENTITY_FIELDS = ("subject_id", "session_id", "trial_id", "stimulus_id", "group_id", "window_id")


class IdentityOverride(BaseModel):
    """Traceable explicit override resolving an identity conflict."""

    model_config = ConfigDict(frozen=True)

    field: str
    value: str
    reason: str

    def model_post_init(self, __context: Any) -> None:
        if self.field not in _IDENTITY_FIELDS:
            raise MappingValidationError(f"Unsupported identity field {self.field!r}; allowed={_IDENTITY_FIELDS}")
        if not self.value.strip() or not self.reason.strip():
            raise MappingValidationError("IdentityOverride requires non-empty value and reason")


class JoinSpec(BaseModel):
    """Explicit metadata join configuration."""

    model_config = ConfigDict(frozen=True)

    recording_key: str
    metadata_key: str
    cardinality: str = "one_to_one"  # one_to_one | one_to_many
    allow_unmatched_recordings: bool = False
    allow_unused_metadata: bool = True


class JoinReport(BaseModel):
    """Audit summary of an executed metadata table join."""

    model_config = ConfigDict(frozen=True)

    recording_key: str
    metadata_key: str
    cardinality: str
    matched_count: int
    unused_metadata_rows: int


class TargetTransformSpec(BaseModel):
    """Explicit deterministic transformation from continuous emotion rating to classification target."""

    model_config = ConfigDict(frozen=True)

    source_dimension: str
    transform_type: str = "threshold"  # threshold | mapping
    threshold: Optional[float] = None
    operator: str = ">="  # >= | > | <= | <
    class_names: tuple[str, ...] = ("low", "high")
    class_encoding: tuple[int, ...] = (0, 1)
    value_mapping: dict[str, int] = PydField(default_factory=dict)


@dataclass(frozen=True)
class HarmonizedChannelsResult:
    data: np.ndarray
    channels: tuple[ChannelMeta, ...]
    policy: str
    applied_step: str


def resolve_identities(
    sources_by_priority: list[tuple[str, dict[str, Optional[str]]]],
    *,
    record_ref: str,
    overrides: tuple[IdentityOverride, ...] = (),
    allow_positional_identity: bool = False,
) -> tuple[dict[str, Field[str]], dict[str, Any]]:
    """Resolve identities using explicit precedence while detecting source conflicts."""
    override_map = {ov.field: ov for ov in overrides}
    resolved: dict[str, Field[str]] = {}
    audit: dict[str, Any] = {"record_ref": record_ref, "overrides": {}, "sources": {}}

    for fname in _IDENTITY_FIELDS:
        if fname in override_map:
            ov = override_map[fname]
            resolved[fname] = Field.declared(ov.value, source=f"override:{ov.reason}")
            audit["overrides"][fname] = {"value": ov.value, "reason": ov.reason}
            continue

        found: list[tuple[str, str]] = []
        for src_name, mapping in sources_by_priority:
            if src_name == "positional" and not allow_positional_identity:
                continue
            raw_v = mapping.get(fname)
            if raw_v is not None and str(raw_v).strip():
                found.append((src_name, decode_identity_value(raw_v)))

        if not found:
            resolved[fname] = (
                Field.not_applicable(f"{fname} not supplied")
                if fname in {"stimulus_id", "group_id", "window_id"}
                else Field.missing(f"no {fname}")
            )
            continue

        distinct_vals = {v for _, v in found}
        if len(distinct_vals) > 1:
            raise IdentityConflictError(
                f"Conflicting {fname!r} values for {record_ref!r}: {found}. "
                "Provide an explicit IdentityOverride with a documented reason to resolve.",
                context={
                    "field": fname,
                    "record_ref": record_ref,
                    "sources": {s: v for s, v in found},
                    "override_available": True,
                },
            )
        chosen_src, chosen_val = found[0]
        resolved[fname] = Field.known(chosen_val, source=chosen_src)
        audit["sources"][fname] = chosen_src

    return resolved, audit


def execute_metadata_join(
    recording_records: list[dict[str, Any]],
    metadata_df: pd.DataFrame,
    spec: JoinSpec,
) -> tuple[list[dict[str, Any]], JoinReport]:
    """Perform an explicit, exact, cardinality-validated join between recordings and a metadata table."""
    if spec.cardinality not in {"one_to_one", "one_to_many"}:
        raise MetadataJoinError(f"Unsupported join cardinality: {spec.cardinality!r}")
    if spec.metadata_key not in metadata_df.columns:
        raise MetadataJoinError(f"Join key {spec.metadata_key!r} missing from metadata table columns {list(metadata_df.columns)}")
    if not recording_records:
        raise MetadataJoinError("Cannot join empty recording_records")
    for idx, rec in enumerate(recording_records):
        if spec.recording_key not in rec or rec[spec.recording_key] is None:
            raise MetadataJoinError(f"Recording[{idx}] missing join key {spec.recording_key!r}")

    meta_series = metadata_df[spec.metadata_key]
    if meta_series.isna().any():
        raise MetadataJoinError(f"Metadata join key {spec.metadata_key!r} contains null/NaN values")

    # Validate key type consistency (disallow mixing numeric & non-numeric key domains)
    rec_vals = [rec[spec.recording_key] for rec in recording_records]
    rec_is_num = all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)) for v in rec_vals)
    meta_is_num = pd.api.types.is_numeric_dtype(meta_series) and not pd.api.types.is_bool_dtype(meta_series)
    if rec_is_num != meta_is_num:
        raise MetadataJoinError(
            f"Join key type mismatch between recording_key={spec.recording_key!r} (numeric={rec_is_num}) "
            f"and metadata_key={spec.metadata_key!r} (numeric={meta_is_num})"
        )

    def _norm_key(v: Any) -> str:
        return normalize_label_token(v)

    meta_lookup: dict[str, list[int]] = {}
    for row_idx, raw_k in enumerate(meta_series.tolist()):
        nk = _norm_key(raw_k)
        meta_lookup.setdefault(nk, []).append(row_idx)

    dups = [k for k, idxs in meta_lookup.items() if len(idxs) > 1]
    if dups:
        raise MetadataJoinError(
            f"Duplicate keys in metadata table for {spec.metadata_key!r}: {dups[:10]}"
        )

    if spec.cardinality == "one_to_one":
        rec_keys = [_norm_key(v) for v in rec_vals]
        if len(set(rec_keys)) != len(rec_keys):
            raise MetadataJoinError(
                f"one_to_one join violated: duplicate recording keys in {spec.recording_key!r}"
            )

    used_meta_rows: set[int] = set()
    joined: list[dict[str, Any]] = []
    for idx, rec in enumerate(recording_records):
        nk = _norm_key(rec[spec.recording_key])
        if nk not in meta_lookup:
            if not spec.allow_unmatched_recordings:
                raise MetadataJoinError(
                    f"Unmatched recording[{idx}] key {rec[spec.recording_key]!r} in metadata column {spec.metadata_key!r}"
                )
            joined.append({})
            continue
        m_row_idx = meta_lookup[nk][0]
        used_meta_rows.add(m_row_idx)
        joined.append(metadata_df.iloc[m_row_idx].to_dict())

    unused_count = len(metadata_df) - len(used_meta_rows)
    if unused_count > 0 and not spec.allow_unused_metadata:
        raise MetadataJoinError(f"{unused_count} unused metadata row(s) with allow_unused_metadata=False")

    return joined, JoinReport(
        recording_key=spec.recording_key,
        metadata_key=spec.metadata_key,
        cardinality=spec.cardinality,
        matched_count=len(used_meta_rows),
        unused_metadata_rows=unused_count,
    )


def apply_target_transform(
    ratings: np.ndarray,
    spec: TargetTransformSpec,
) -> tuple[np.ndarray, LabelSpec]:
    """Deterministically transform continuous emotion ratings into classification labels via explicit spec."""
    arr = np.asarray(ratings, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise MappingValidationError(f"Expected 1-D non-empty continuous ratings array, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise MappingValidationError("Continuous ratings contain NaN/Inf; cannot apply threshold transform")

    if spec.transform_type == "threshold":
        if spec.threshold is None:
            raise MappingValidationError("TargetTransformSpec with transform_type='threshold' requires explicit threshold")
        if len(spec.class_names) != 2 or len(spec.class_encoding) != 2:
            raise MappingValidationError("Threshold transform requires exactly 2 class_names and 2 class_encoding values")
        ops = {
            ">=": lambda x, t: x >= t,
            ">": lambda x, t: x > t,
            "<=": lambda x, t: x <= t,
            "<": lambda x, t: x < t,
        }
        if spec.operator not in ops:
            raise MappingValidationError(f"Unsupported threshold operator {spec.operator!r}")
        mask = ops[spec.operator](arr, float(spec.threshold))
        lo_id, hi_id = int(spec.class_encoding[0]), int(spec.class_encoding[1])
        encoded = np.where(mask, hi_id, lo_id).astype(np.int64)
        lspec = LabelSpec(
            target_name=spec.source_dimension,
            task_type=TaskType.BINARY_CLASSIFICATION,
            original_values=tuple(round(float(v), 6) for v in arr[:16]),
            canonical_mapping={spec.class_names[0]: lo_id, spec.class_names[1]: hi_id},
            class_names=spec.class_names,
            class_ids=(lo_id, hi_id),
            label_source=f"transform:{spec.source_dimension}",
            mapping_provenance=f"threshold:{spec.operator}{spec.threshold}",
            transform_params=spec.model_dump(mode="json"),
        )
        return encoded, lspec

    if spec.transform_type == "mapping":
        if not spec.value_mapping:
            raise MappingValidationError("TargetTransformSpec with transform_type='mapping' requires value_mapping")
        norm_map = {normalize_label_token(k): int(v) for k, v in spec.value_mapping.items()}
        tokens = [normalize_label_token(v) for v in arr.tolist()]
        unknown = sorted({t for t in tokens if t not in norm_map})
        if unknown:
            raise MappingValidationError(f"Unmapped values in target mapping: {unknown}")
        encoded = np.array([norm_map[t] for t in tokens], dtype=np.int64)
        c_names = spec.class_names if len(spec.class_names) == len(set(norm_map.values())) else tuple(
            sorted(spec.value_mapping.keys(), key=lambda k: spec.value_mapping[k])
        )
        c_ids = tuple(sorted(set(norm_map.values())))
        lspec = LabelSpec(
            target_name=spec.source_dimension,
            task_type=TaskType.BINARY_CLASSIFICATION if len(c_ids) == 2 else TaskType.MULTICLASS_CLASSIFICATION,
            original_values=tuple(sorted(set(tokens))),
            canonical_mapping=norm_map,
            class_names=c_names,
            class_ids=c_ids,
            label_source=f"transform:{spec.source_dimension}",
            mapping_provenance="explicit_value_mapping",
            transform_params=spec.model_dump(mode="json"),
        )
        return encoded, lspec

    raise MappingValidationError(f"Unsupported transform_type: {spec.transform_type!r}")


def resolve_labels_and_targets(
    raw_labels: Optional[list[Any]],
    *,
    mapping: Optional[SemanticMapping] = None,
    target_transform: Optional[TargetTransformSpec] = None,
    continuous_ratings: Optional[dict[str, np.ndarray]] = None,
    require_labels: bool = False,
    label_source: str = "resolved",
    missing_policy: str = "error",
) -> tuple[Optional[np.ndarray], Optional[LabelSpec], dict[str, np.ndarray]]:
    """Resolve discrete labels, non-zero-indexed codes, continuous ratings, or missing inference labels."""
    if missing_policy not in {"error", "drop", "allow_missing"}:
        raise MappingValidationError(
            f"Unsupported labels.missing_policy={missing_policy!r}; expected one of ('error', 'drop', 'allow_missing')"
        )
    ratings_out: dict[str, np.ndarray] = dict(continuous_ratings or {})
    if target_transform is not None:
        if target_transform.source_dimension not in ratings_out:
            raise MappingValidationError(
                f"TargetTransformSpec source_dimension={target_transform.source_dimension!r} not in continuous_ratings"
            )
        encoded, lspec = apply_target_transform(ratings_out[target_transform.source_dimension], target_transform)
        return encoded, lspec, ratings_out

    if raw_labels is None:
        if ratings_out and not require_labels:
            first_dim = next(iter(ratings_out))
            lspec = LabelSpec(
                target_name=first_dim,
                task_type=TaskType.CONTINUOUS_REGRESSION,
                label_source=label_source,
                missing_policy=MissingLabelPolicy(missing_policy) if missing_policy != "allow_missing" else MissingLabelPolicy.KEEP,
            )
            return None, lspec, ratings_out
        if require_labels and missing_policy != "allow_missing":
            raise MappingValidationError("Supervised dataset requires labels, but none were resolved")
        return None, None, ratings_out

    def _is_missing_lbl(v: Any) -> bool:
        if v is None:
            return True
        if isinstance(v, (float, np.floating)) and np.isnan(v):
            return True
        if isinstance(v, str) and v.strip().lower() in {"", "nan", "none", "null", "na"}:
            return True
        return False

    if any(_is_missing_lbl(v) for v in raw_labels):
        if missing_policy == "error":
            raise MappingValidationError(
                f"Missing label values detected in {label_source!r} with missing_policy='error'"
            )
        if missing_policy == "drop":
            raw_labels = [v for v in raw_labels if not _is_missing_lbl(v)]
            if not raw_labels:
                raise MappingValidationError(f"All labels were missing in {label_source!r} after applying missing_policy='drop'")

    # Discrete / non-zero-indexed / string labels
    if mapping and mapping.label_mapping:
        norm_map = {normalize_label_token(k): int(v) for k, v in mapping.label_mapping.items()}
        valid_ids = set(norm_map.values())
        resolved_ids: list[int] = []
        unknown: list[str] = []
        for raw in raw_labels:
            tok = normalize_label_token(raw)
            if tok in norm_map:
                resolved_ids.append(norm_map[tok])
            elif (
                not isinstance(raw, (bool, np.bool_))
                and (isinstance(raw, (int, np.integer)) or (isinstance(raw, (float, np.floating)) and float(raw).is_integer()))
                and int(raw) in valid_ids
            ):
                resolved_ids.append(int(raw))
            else:
                unknown.append(tok)
        if unknown:
            raise MappingValidationError(f"Unmapped label values in {label_source!r}: {sorted(set(unknown))}")
        arr = np.array(resolved_ids, dtype=np.int64)
        c_names = mapping.class_names or tuple(sorted(mapping.label_mapping.keys(), key=lambda k: mapping.label_mapping[k]))
        c_ids = tuple(sorted(set(norm_map.values())))
        lspec = LabelSpec(
            target_name=mapping.label_field or "emotion",
            task_type=TaskType.BINARY_CLASSIFICATION if len(c_ids) == 2 else TaskType.MULTICLASS_CLASSIFICATION,
            original_values=tuple(sorted({normalize_label_token(v) for v in raw_labels})),
            canonical_mapping=norm_map,
            class_names=c_names,
            class_ids=c_ids,
            label_source=label_source,
        )
        return arr, lspec, ratings_out

    # Integer labels (including non-zero-indexed like [1, 2, 3] or [-1, 0, 1]) -> map deterministically to 0..K-1
    tokens = [normalize_label_token(v) for v in raw_labels]
    try:
        int_vals = [int(t) for t in tokens]
    except (TypeError, ValueError) as exc:
        raise MappingValidationError(
            f"String labels {sorted(set(tokens))[:5]} require explicit label_mapping"
        ) from exc
    uniq = sorted(set(int_vals))
    canon_map = {str(u): idx for idx, u in enumerate(uniq)}
    arr = np.array([canon_map[str(v)] for v in int_vals], dtype=np.int64)
    c_names = (
        mapping.class_names
        if (mapping and len(mapping.class_names) == len(uniq))
        else tuple(f"class_{u}" for u in uniq)
    )
    lspec = LabelSpec(
        target_name=(mapping.label_field if mapping and mapping.label_field else "emotion"),
        task_type=TaskType.BINARY_CLASSIFICATION if len(uniq) == 2 else TaskType.MULTICLASS_CLASSIFICATION,
        original_values=tuple(uniq),
        canonical_mapping=canon_map,
        class_names=c_names,
        class_ids=tuple(range(len(uniq))),
        label_source=label_source,
        mapping_provenance="sorted_unique_integer_reencoding",
    )
    return arr, lspec, ratings_out


def harmonize_channels(
    data: np.ndarray,
    channels: tuple[ChannelMeta, ...],
    *,
    policy: str = "strict",
    expected_channels: tuple[str, ...] = (),
    expected_types: Optional[dict[str, str]] = None,
    rep: RepresentationType = RepresentationType.EPOCHED_EEG,
) -> HarmonizedChannelsResult:
    """Apply explicit channel policy ('strict', 'reorder', or 'select') without interpolation or padding."""
    if rep == RepresentationType.PRE_EXTRACTED_FEATURES:
        return HarmonizedChannelsResult(data=data, channels=channels, policy=policy, applied_step="channels_not_applicable")
    if policy not in {"strict", "reorder", "select"}:
        raise ChannelCompatibilityError(f"Unsupported channel policy: {policy!r}")

    ch_axis = 0 if rep == RepresentationType.CONTINUOUS_EEG else 1
    if not channels:
        raise ChannelCompatibilityError(
            "Channel metadata is required for channel harmonization",
            context={"policy": policy},
        )
    if data.shape[ch_axis] != len(channels):
        raise ChannelCompatibilityError(
            f"Signal channel dimension ({data.shape[ch_axis]}) != channel metadata count ({len(channels)})",
            context={"policy": policy},
        )

    obs_names = tuple(c.original_label for c in channels)
    if len(set(obs_names)) != len(obs_names):
        raise ChannelCompatibilityError(
            f"Duplicate observed channel names detected: {obs_names}",
            context={"policy": policy, "observed": obs_names},
        )

    if policy == "strict":
        if expected_channels and obs_names != expected_channels:
            raise ChannelCompatibilityError(
                f"Strict channel mismatch: expected {expected_channels}, observed {obs_names}",
                context={"policy": "strict", "expected": expected_channels, "observed": obs_names},
            )
        if expected_types:
            for ch in channels:
                exp_t = expected_types.get(ch.original_label)
                if exp_t is not None and ch.channel_type.lower() != exp_t.lower():
                    raise ChannelCompatibilityError(
                        f"Channel {ch.original_label!r} type mismatch: expected {exp_t!r}, got {ch.channel_type!r}",
                        context={"policy": "strict", "channel": ch.original_label},
                    )
        return HarmonizedChannelsResult(data=data, channels=channels, policy="strict", applied_step="channel_strict_verified")

    if not expected_channels:
        raise ChannelCompatibilityError(f"Channel policy {policy!r} requires explicit expected_channels")
    if len(set(expected_channels)) != len(expected_channels):
        raise ChannelCompatibilityError(f"Duplicate channels in expected_channels: {expected_channels}")

    idx_by_name = {c.original_label: i for i, c in enumerate(channels)}
    missing = [name for name in expected_channels if name not in idx_by_name]
    if missing:
        raise ChannelCompatibilityError(
            f"Required channels missing for policy {policy!r}: {missing}",
            context={"policy": policy, "missing": missing, "observed": obs_names},
        )
    if policy == "reorder" and len(expected_channels) != len(obs_names):
        extra = [name for name in obs_names if name not in set(expected_channels)]
        raise ChannelCompatibilityError(
            f"Channel policy 'reorder' cannot drop channels {extra}; use 'select' explicitly",
            context={"policy": "reorder", "extra": extra},
        )

    sel_idx = [idx_by_name[name] for name in expected_channels]
    new_data = np.ascontiguousarray(np.take(data, sel_idx, axis=ch_axis))
    new_channels = tuple(
        ChannelMeta(
            index=new_i,
            original_label=channels[old_i].original_label,
            canonical_label=channels[old_i].canonical_label,
            channel_type=(expected_types or {}).get(channels[old_i].original_label, channels[old_i].channel_type),
            unit=channels[old_i].unit,
        )
        for new_i, old_i in enumerate(sel_idx)
    )
    return HarmonizedChannelsResult(
        data=new_data,
        channels=new_channels,
        policy=policy,
        applied_step=f"channel_{policy}",
    )


def build_preprocessing_state_from_profile(
    history: Optional[PreprocessingHistorySection],
    *,
    sfreq: Field[float],
) -> PreprocessingState:
    """Build ``PreprocessingState`` preserving unknown history as ``OperationStatus.UNKNOWN``."""
    if history is None:
        return PreprocessingState(
            original_sfreq=sfreq,
            current_sfreq=sfreq,
            highpass_status=OperationStatus.UNKNOWN,
            lowpass_status=OperationStatus.UNKNOWN,
            bandpass_status=OperationStatus.UNKNOWN,
            notch_status=OperationStatus.UNKNOWN,
            reference_status=OperationStatus.UNKNOWN,
            resampling_status=OperationStatus.UNKNOWN,
            baseline_status=OperationStatus.UNKNOWN,
            artifact_status=OperationStatus.UNKNOWN,
            normalization_status=OperationStatus.UNKNOWN,
        )

    def _map_bool(v: Optional[bool]) -> OperationStatus:
        if v is None:
            return OperationStatus.UNKNOWN
        return OperationStatus.PERFORMED if v else OperationStatus.NOT_PERFORMED

    ref_st = OperationStatus.PERFORMED if history.referenced else OperationStatus.UNKNOWN
    # BLK-13: filtered=True does not specify which filter ran, so keep bandpass/highpass/lowpass UNKNOWN;
    # filtered=False explicitly certifies no filtering occurred.
    filt_st = OperationStatus.NOT_PERFORMED if history.filtered is False else OperationStatus.UNKNOWN
    return PreprocessingState(
        original_sfreq=sfreq,
        current_sfreq=sfreq,
        bandpass_status=filt_st,
        highpass_status=filt_st,
        lowpass_status=filt_st,
        notch_status=_map_bool(history.notch_applied),
        reference_status=ref_st,
        reference_scheme=history.referenced,
        resampling_status=_map_bool(history.resampled),
        baseline_status=_map_bool(history.baseline_corrected),
        artifact_status=_map_bool(history.artifact_processed),
        normalization_status=OperationStatus.UNKNOWN,
    )


class UniversalMetadataLabelResolver(MetadataLabelResolver):
    """Phase 4 MetadataLabelResolver implementing identity precedence, joins, targets, and channel policy."""

    def resolve(
        self,
        interpretation: InterpretationResult,
        *,
        config: Optional[EmolabConfig] = None,
        mapping: Optional[SemanticMapping] = None,
        profile: Optional[DatasetProfileConfig] = None,
        overrides: tuple[IdentityOverride, ...] = (),
        target_transform: Optional[TargetTransformSpec] = None,
        channel_policy: str = "strict",
        allow_positional_identity: bool = False,
    ) -> ResolutionResult:
        if not interpretation.payloads:
            raise MappingValidationError("InterpretationResult has no payloads to resolve")

        rep = interpretation.proposed_representation or (
            RepresentationType(profile.structure.representation)
            if profile and profile.structure.representation
            else RepresentationType.EPOCHED_EEG
        )
        eff_mapping = mapping
        if profile and profile.labels.class_mapping and (eff_mapping is None or not eff_mapping.label_mapping):
            eff_mapping = (eff_mapping or SemanticMapping()).model_copy(
                update={"label_mapping": dict(profile.labels.class_mapping)}
            )
        eff_transform = target_transform
        target_dims = profile.labels.rating_dimensions or profile.targets.target_names if profile else ()
        if eff_transform is None and profile and profile.targets.binarize_threshold is not None and target_dims:
            eff_transform = TargetTransformSpec(
                source_dimension=target_dims[0],
                transform_type="threshold",
                threshold=profile.targets.binarize_threshold,
            )

        all_data: list[np.ndarray] = []
        all_samples: list[SampleRef] = []
        all_labels: list[np.ndarray] = []
        all_ratings: dict[str, list[np.ndarray]] = {}
        source_files: list[str] = []
        ref_channels: Optional[tuple[ChannelMeta, ...]] = None
        ref_sf: Optional[Field[float]] = None
        ref_units: Optional[Field[str]] = None
        ref_feat_names: Optional[tuple[str, ...]] = None
        ref_lspec: Optional[LabelSpec] = None
        req_lbls = bool(eff_mapping.require_labels) if eff_mapping else (config.dataset.require_labels if config else False)
        sample_offset = 0

        for p_idx, pld in enumerate(interpretation.payloads):
            if pld.data is None:
                raise MappingValidationError(
                    f"Payload[{p_idx}] ({pld.source_path}) data is None; Phase 4 resolution requires materialized array"
                )
            source_files.append(pld.source_path)

            sf = pld.sampling_frequency
            if profile and profile.sampling.sfreq_hz is not None:
                if sf.state in {FieldState.KNOWN, FieldState.DECLARED} and sf.value is not None and float(sf.value) != float(profile.sampling.sfreq_hz):
                    raise CompatibilityValidationError(
                        f"Sampling frequency mismatch in {pld.source_path}: payload={sf.value} Hz != profile={profile.sampling.sfreq_hz} Hz"
                    )
                sf = Field.declared(float(profile.sampling.sfreq_hz), source="profile")

            u_val = profile.sampling.units if profile and profile.sampling.units else None
            if u_val:
                units = Field.declared(u_val, source="profile")
            elif pld.channel_units.state in {FieldState.KNOWN, FieldState.DECLARED} and pld.channel_units.value:
                uniq_u = {str(u) for u in pld.channel_units.value if u and str(u).lower() != "unknown"}
                units = Field.known(next(iter(uniq_u)), source="payload") if len(uniq_u) == 1 else Field.unknown("mixed or unknown channel units")
            else:
                units = Field.unknown("units not specified")

            ch_names = tuple(profile.channels.names) if profile and profile.channels.names else (pld.channel_labels.value or ())
            ch_types = profile.channel_policy.channel_types if profile else {}
            def _infer_ch_type(cname: str) -> str:
                if cname in ch_types:
                    return ch_types[cname]
                low = cname.lower()
                for aux_t in ("eog", "ecg", "emg", "gsr", "eda", "resp", "ppg"):
                    if aux_t in low:
                        return aux_t
                return "eeg"
            channels = tuple(
                ChannelMeta(
                    index=i,
                    original_label=name,
                    channel_type=_infer_ch_type(name),
                    unit=(
                        Field.known(pld.channel_units.value[i], source="payload")
                        if pld.channel_units.value and i < len(pld.channel_units.value)
                        else Field.unknown("unit not specified")
                    ),
                )
                for i, name in enumerate(ch_names)
            )
            data = pld.data
            if rep != RepresentationType.PRE_EXTRACTED_FEATURES and channels:
                exp_ch = tuple(profile.channel_policy.selected_channels or profile.channel_policy.channel_order or ch_names) if profile else ch_names
                harm = harmonize_channels(
                    data,
                    channels,
                    policy=channel_policy,
                    expected_channels=exp_ch,
                    expected_types=ch_types or None,
                    rep=rep,
                )
                data = harm.data
                channels = harm.channels

            if ref_channels is None:
                ref_channels, ref_sf, ref_units, ref_feat_names = channels, sf, units, pld.column_names
            else:
                if tuple(c.original_label for c in channels) != tuple(c.original_label for c in ref_channels):
                    raise CompatibilityValidationError(
                        f"Channel mismatch across payloads: {source_files}"
                    )
                if sf.value != ref_sf.value:
                    raise CompatibilityValidationError(
                        f"Sampling frequency mismatch across payloads: {source_files}"
                    )
                if pld.column_names != ref_feat_names:
                    raise CompatibilityValidationError(
                        f"Feature names mismatch across payloads: {source_files}"
                    )

            n_obs = 1 if rep == RepresentationType.CONTINUOUS_EEG else int(data.shape[0])
            fname_subj: Optional[str] = None
            if profile and profile.identities.filename_regex and pld.source_path:
                m = re.search(profile.identities.filename_regex, Path(pld.source_path).name)
                if m:
                    fname_subj = m.group(1) if m.groups() else m.group(0)

            ext_ids = pld.raw_metadata.get("extracted_identities", {})
            trial_ids_meta = pld.raw_metadata.get("trial_ids")
            for idx in range(n_obs):
                rec_map: dict[str, Optional[str]] = {}
                for id_f in _IDENTITY_FIELDS:
                    seq = ext_ids.get(id_f)
                    if seq is not None and idx < len(seq):
                        rec_map[id_f] = seq[idx]
                if trial_ids_meta and idx < len(trial_ids_meta) and "trial_id" not in rec_map:
                    rec_map["trial_id"] = str(trial_ids_meta[idx])
                sources = [
                    ("recording", rec_map),
                    ("filename", {"subject_id": fname_subj}),
                    ("positional", {"trial_id": f"pos_{sample_offset + idx}"}),
                ]
                res_ids, _ = resolve_identities(
                    sources,
                    record_ref=f"{Path(pld.source_path).name}[{idx}]",
                    overrides=overrides,
                    allow_positional_identity=allow_positional_identity,
                )
                all_samples.append(
                    SampleRef(
                        sample_id=f"s_{sample_offset + idx}",
                        subject_id=res_ids["subject_id"],
                        session_id=res_ids["session_id"],
                        trial_id=res_ids["trial_id"],
                        stimulus_id=res_ids["stimulus_id"],
                        group_id=res_ids["group_id"],
                        window_id=res_ids["window_id"],
                    )
                )
            sample_offset += n_obs

            raw_lbls = pld.raw_metadata.get("labels")
            eff_missing_policy = profile.labels.missing_policy if profile else "error"
            if raw_lbls is not None and eff_missing_policy == "drop":
                def _is_miss(v: Any) -> bool:
                    return (
                        v is None
                        or (isinstance(v, (float, np.floating)) and np.isnan(v))
                        or (isinstance(v, str) and v.strip().lower() in {"", "nan", "none", "null", "na"})
                    )
                keep_idx = [i for i, v in enumerate(raw_lbls) if not _is_miss(v)]
                if len(keep_idx) < len(raw_lbls):
                    if rep != RepresentationType.CONTINUOUS_EEG and data.shape[0] == len(raw_lbls):
                        data = data[keep_idx]
                    n_prev = len(all_samples)
                    tail = all_samples[n_prev - len(raw_lbls):]
                    all_samples = all_samples[:n_prev - len(raw_lbls)] + [tail[i] for i in keep_idx]
                    raw_lbls = [raw_lbls[i] for i in keep_idx]
            cont_ratings = pld.raw_metadata.get("continuous_ratings")
            labels_arr, lspec, ratings_out = resolve_labels_and_targets(
                raw_lbls,
                mapping=eff_mapping,
                target_transform=eff_transform,
                continuous_ratings=cont_ratings,
                require_labels=req_lbls,
                label_source=Path(pld.source_path).name if pld.source_path else "payload",
                missing_policy=eff_missing_policy,
            )
            if labels_arr is not None:
                all_labels.append(labels_arr)
            if ref_lspec is None:
                ref_lspec = lspec
            for r_k, r_v in ratings_out.items():
                all_ratings.setdefault(r_k, []).append(r_v)
            all_data.append(data)

        merged_data = all_data[0] if len(all_data) == 1 else (
            np.concatenate(all_data, axis=1) if rep == RepresentationType.CONTINUOUS_EEG else np.concatenate(all_data, axis=0)
        )
        merged_labels = np.concatenate(all_labels, axis=0) if all_labels else None
        merged_ratings = {k: np.concatenate(v, axis=0) for k, v in all_ratings.items()}
        merged_meta = {**interpretation.metadata, "continuous_ratings": merged_ratings, "source_files": source_files}
        if len(interpretation.payloads) == 1 and "trial_boundaries" in interpretation.payloads[0].raw_metadata:
            merged_meta["trial_boundaries"] = interpretation.payloads[0].raw_metadata["trial_boundaries"]
        elif len(all_data) > 1 and rep == RepresentationType.CONTINUOUS_EEG:
            rec_bounds: list[tuple[Optional[str], int, int]] = []
            offset = 0
            for idx_rec, arr_rec in enumerate(all_data):
                n_s = int(arr_rec.shape[1])
                subj_v = all_samples[idx_rec].subject_id.value if idx_rec < len(all_samples) else None
                rec_bounds.append((str(subj_v) if subj_v else None, offset, offset + n_s))
                offset += n_s
            merged_meta["recording_boundaries"] = tuple(rec_bounds)

        if profile and profile.channels.count is not None and len(ref_channels or ()) != profile.channels.count:
            from .profile import ProfileValidationError

            raise ProfileValidationError(
                f"channels.count declares {profile.channels.count} but dataset has {len(ref_channels or ())}"
            )
        if profile and profile.channels.types:
            from .profile import ProfileValidationError

            got_types = tuple(c.channel_type for c in (ref_channels or ()))
            if got_types != tuple(profile.channels.types):
                raise ProfileValidationError(
                    f"channels.types mismatch: declared {profile.channels.types}, got {got_types}"
                )
        prep_state = build_preprocessing_state_from_profile(
            profile.preprocessing if profile else None,
            sfreq=ref_sf,
        )
        axes = (
            ("channels", "time")
            if rep == RepresentationType.CONTINUOUS_EEG
            else (("trials", "channels", "time") if rep == RepresentationType.EPOCHED_EEG else ("samples", "features"))
        )
        first_pld = interpretation.payloads[0]
        prov = append_provenance_step(
            interpretation.provenance or first_pld.provenance,
            component="universal_metadata_label_resolver",
            step="resolve_metadata_and_labels",
            dataset_id=profile.dataset.dataset_id if profile else "resolved",
        )
        return ResolutionResult(
            identity=DatasetIdentity(
                dataset_id=profile.dataset.dataset_id if profile else Path(first_pld.source_path).stem,
                dataset_version=(profile.dataset.version or "1.0.0") if profile else "1.0.0",
                logical_name=Path(first_pld.source_path).name if first_pld.source_path else "",
            ),
            representation_type=rep,
            data=merged_data,
            axes=axes,
            sampling_frequency=ref_sf,
            units=ref_units,
            channels=ref_channels or (),
            feature_names=ref_feat_names or (),
            samples=tuple(all_samples),
            labels=merged_labels,
            label_spec=ref_lspec,
            preprocessing_state=prep_state,
            allow_nonfinite=(rep == RepresentationType.PRE_EXTRACTED_FEATURES),
            require_labels=req_lbls,
            metadata=merged_meta,
            provenance=prov,
        )


class UniversalCanonicalNormalizer(CanonicalNormalizer):
    """Phase 4 CanonicalNormalizer producing a validated canonical ``EEGDataset``."""

    def normalize(
        self,
        resolved: ResolutionResult,
        compatibility: CompatibilityReport,
    ) -> NormalizationResult:
        if not compatibility.compatible:
            raise CompatibilityValidationError(
                f"Refusing canonical normalization for incompatible ResolutionResult: {list(compatibility.errors)}",
                context={"errors": list(compatibility.errors), "checks": compatibility.checks},
            )
        from emolab.tracking import compute_dataset_fingerprint, hash_array

        prov = append_provenance_step(
            resolved.provenance,
            component="universal_canonical_normalizer",
            step="normalize_to_eeg_dataset",
        )
        ds = EEGDataset(
            identity=resolved.identity,
            representation_type=resolved.representation_type,
            data=resolved.data,
            axes=resolved.axes,
            sampling_frequency=resolved.sampling_frequency,
            units=resolved.units,
            channels=resolved.channels,
            feature_names=resolved.feature_names,
            samples=resolved.samples,
            labels=resolved.labels,
            label_spec=resolved.label_spec,
            preprocessing_state=resolved.preprocessing_state,
            provenance=prov,
            metadata=resolved.metadata,
            allow_nonfinite=resolved.allow_nonfinite,
        )
        extra_meta: dict[str, Any] = {"dataset_fingerprint": compute_dataset_fingerprint(ds)}
        if ds.data.ndim >= 2 and ds.data.shape[0] == len(ds.samples):
            extra_meta["recording_checksums"] = [hash_array(ds.data[i]) for i in range(len(ds.samples))]
        elif ds.data.ndim == 2 and isinstance(ds.metadata.get("trial_boundaries"), (list, tuple)):
            tbounds = ds.metadata["trial_boundaries"]
            if len(tbounds) == len(ds.samples):
                extra_meta["recording_checksums"] = [
                    hash_array(ds.data[:, int(tb[1]):int(tb[2])]) for tb in tbounds
                ]
        ds = EEGDataset(
            identity=ds.identity,
            representation_type=ds.representation_type,
            data=ds.data,
            axes=ds.axes,
            sampling_frequency=ds.sampling_frequency,
            units=ds.units,
            channels=ds.channels,
            feature_names=ds.feature_names,
            samples=ds.samples,
            labels=ds.labels,
            label_spec=ds.label_spec,
            preprocessing_state=ds.preprocessing_state,
            provenance=ds.provenance,
            metadata={**ds.metadata, **extra_meta},
            allow_nonfinite=ds.allow_nonfinite,
        )
        validation = ds.validate()
        if not validation.valid:
            raise CompatibilityValidationError(
                f"Canonical EEGDataset semantic validation failed: {list(validation.errors)}",
                context={"errors": list(validation.errors)},
            )
        return NormalizationResult(
            dataset=ds,
            compatibility=compatibility,
            validation=validation,
            provenance=prov,
        )
