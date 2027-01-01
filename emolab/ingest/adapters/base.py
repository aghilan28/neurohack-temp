"""Semantic adapter base interface, confirmation structures, and AdapterRegistry."""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict

from emolab.config import EmolabConfig
from emolab.contracts import EEGDataset, LabelSpec, TaskType

from ..exceptions import AdapterNotFoundError, AmbiguousAdapterError, MappingValidationError
from ..payload import RawPayload


class MappingProposal(BaseModel):
    """Proposed semantic mapping emitted by inspect_mapping for human confirmation."""

    model_config = ConfigDict(frozen=True)

    adapter_id: str
    proposed_representation: Optional[str] = None
    field_mappings: dict[str, str] = {}
    unresolved_fields: tuple[str, ...] = ()
    requires_confirmation: bool = True
    notes: tuple[str, ...] = ()


class SemanticMapping(BaseModel):
    """Confirmed or declared semantic mapping passed to an adapter."""

    model_config = ConfigDict(frozen=True)

    subject_field: Optional[str] = None
    session_field: Optional[str] = None
    trial_field: Optional[str] = None
    stimulus_field: Optional[str] = None
    group_field: Optional[str] = None
    label_field: Optional[str] = None
    label_mapping: dict[str, int] = {}
    class_names: tuple[str, ...] = ()
    feature_columns: tuple[str, ...] = ()
    array_key: Optional[str] = None
    label_key: Optional[str] = None
    subject_key: Optional[str] = None
    session_key: Optional[str] = None
    trial_key: Optional[str] = None
    stimulus_key: Optional[str] = None
    group_key: Optional[str] = None
    sidecar_path: Optional[str] = None
    require_labels: bool = False
    sampling_frequency_hz: Optional[float] = None
    units: Optional[str] = None
    channel_labels: tuple[str, ...] = ()


class BaseDatasetAdapter(ABC):
    """Maps a physical ``RawPayload`` into a canonical Phase 2 ``EEGDataset``."""

    adapter_id: str = ""

    @abstractmethod
    def can_adapt(self, payload: RawPayload) -> bool:
        """Return True if this adapter supports ``payload``."""

    @abstractmethod
    def inspect_mapping(self, payload: RawPayload) -> MappingProposal:
        """Propose field mappings without inventing missing semantics."""

    @abstractmethod
    def adapt(
        self,
        payload: RawPayload,
        mapping: SemanticMapping,
        config: Optional[EmolabConfig] = None,
    ) -> EEGDataset:
        """Convert ``payload`` into a validated canonical ``EEGDataset``."""


class AdapterRegistry:
    """Registry for dataset-specific and generic semantic adapters."""

    def __init__(self) -> None:
        self._adapters: dict[str, BaseDatasetAdapter] = {}

    def register(self, adapter: BaseDatasetAdapter) -> None:
        if not adapter.adapter_id:
            raise ValueError("Adapter must define a non-empty adapter_id")
        if adapter.adapter_id in self._adapters:
            raise ValueError(f"Duplicate adapter registration: {adapter.adapter_id!r}")
        self._adapters[adapter.adapter_id] = adapter

    def get(self, adapter_id: str) -> BaseDatasetAdapter:
        if adapter_id not in self._adapters:
            raise AdapterNotFoundError(f"Adapter not registered: {adapter_id!r}")
        return self._adapters[adapter_id]

    def list_adapters(self) -> tuple[str, ...]:
        return tuple(sorted(self._adapters.keys()))

    def select(
        self,
        payload: RawPayload,
        *,
        adapter_id: Optional[str] = None,
        role: Optional[Any] = None,
    ) -> BaseDatasetAdapter:
        if adapter_id is not None:
            return self.get(adapter_id)
        candidates = [a for a in self._adapters.values() if a.can_adapt(payload)]
        if not candidates:
            raise AdapterNotFoundError(
                f"No registered adapter can adapt format {payload.physical_format!r}",
                context={"path": payload.source_path, "format": payload.physical_format},
            )
        if role is not None and len(candidates) > 1:
            role_val = role.value if hasattr(role, "value") else str(role)
            if role_val == "pre_extracted_features":
                preferred = [a for a in candidates if "tabular" in a.adapter_id or "feature" in a.adapter_id]
            elif role_val in {"raw_eeg", "preprocessed_eeg"}:
                preferred = [a for a in candidates if "eeg" in a.adapter_id or "signal" in a.adapter_id or "foundation" in a.adapter_id]
            else:
                preferred = []
            if len(preferred) == 1:
                return preferred[0]
            if preferred:
                candidates = preferred
        if len(candidates) > 1:
            raise AmbiguousAdapterError(
                f"Multiple adapters {[c.adapter_id for c in candidates]} claim {payload.source_path}; specify adapter_id",
                context={"candidates": [c.adapter_id for c in candidates]},
            )
        return candidates[0]


_UNIT_ALIASES = {
    "uv": "uV",
    "µv": "uV",
    "microvolt": "uV",
    "microvolts": "uV",
    "mv": "mV",
    "millivolt": "mV",
    "millivolts": "mV",
    "v": "V",
    "volt": "V",
    "volts": "V",
}


def canonical_unit(unit: str) -> str:
    return _UNIT_ALIASES.get(unit.strip().lower(), unit.strip())


def validate_unit_compatibility(mapping_unit: Optional[str], payload_units: object) -> None:
    """Validate that explicit ``mapping.units`` does not conflict with known container/payload units."""
    if not mapping_unit or not payload_units:
        return
    vals: tuple[str, ...]
    if isinstance(payload_units, (tuple, list)):
        vals = tuple(str(v) for v in payload_units if v)
    else:
        vals = (str(payload_units),)
    if not vals:
        return
    m_norm = canonical_unit(mapping_unit)
    for pv in vals:
        if canonical_unit(pv) != m_norm:
            raise MappingValidationError(
                f"Declared mapping.units={mapping_unit!r} conflicts with payload unit {pv!r}",
                context={"mapping_units": mapping_unit, "payload_units": list(vals)},
            )


def load_sidecar_json(payload: RawPayload, mapping: SemanticMapping) -> dict[str, object]:
    """Load explicit ``mapping.sidecar_path`` or co-located ``<source>.json`` sidecar."""
    if mapping.sidecar_path:
        sp = Path(mapping.sidecar_path)
        if not sp.exists():
            raise MappingValidationError(f"Sidecar file not found: {sp}")
        return json.loads(sp.read_text(encoding="utf-8"))
    if payload.source_path:
        auto_sc = Path(payload.source_path).with_suffix(".json")
        if auto_sc.exists():
            return json.loads(auto_sc.read_text(encoding="utf-8"))
    return {}


def decode_identity_value(val: object) -> str:
    """Decode bytes/scalar identity values to clean UTF-8 strings without altering case."""
    if isinstance(val, (bytes, bytearray, np.bytes_)):
        return bytes(val).decode("utf-8", errors="replace").strip()
    return str(val).strip()


def normalize_label_token(val: object) -> str:
    """Normalize bytes, float ``.0``, integer, and whitespace-padded label tokens."""
    if isinstance(val, (bytes, bytearray, np.bytes_)):
        return bytes(val).decode("utf-8", errors="replace").strip()
    if isinstance(val, (float, np.floating)):
        if np.isfinite(val) and float(val).is_integer():
            return str(int(val))
        return str(val).strip()
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    return str(val).strip()


def resolve_labels(
    raw_vals: list[object],
    mapping: SemanticMapping,
    *,
    label_source: str,
    target_name: str,
) -> tuple[np.ndarray, Optional[LabelSpec]]:
    """Resolve raw label values against ``mapping.label_mapping`` or integer class coding."""
    if mapping.label_mapping:
        norm_map = {normalize_label_token(k): int(v) for k, v in mapping.label_mapping.items()}
        valid_int_ids = set(norm_map.values())
        norm_vals = [normalize_label_token(v) for v in raw_vals]
        resolved_ids: list[int] = []
        unknown: list[str] = []
        for raw, tok in zip(raw_vals, norm_vals):
            if tok in norm_map:
                resolved_ids.append(norm_map[tok])
            elif (
                not isinstance(raw, (bool, np.bool_))
                and (
                    isinstance(raw, (int, np.integer))
                    or (isinstance(raw, (float, np.floating)) and np.isfinite(raw) and float(raw).is_integer())
                )
                and int(raw) in valid_int_ids
            ):
                resolved_ids.append(int(raw))
            else:
                unknown.append(tok)
        if unknown:
            raise MappingValidationError(f"Unmapped label values in {label_source!r}: {sorted(set(unknown))}")
        labels_arr = np.array(resolved_ids, dtype=np.int64)
        c_names = mapping.class_names or tuple(
            sorted(mapping.label_mapping.keys(), key=lambda k: mapping.label_mapping[k])
        )
        label_spec = LabelSpec(
            target_name=target_name,
            task_type=TaskType.BINARY_CLASSIFICATION if len(c_names) == 2 else TaskType.MULTICLASS_CLASSIFICATION,
            original_values=tuple(sorted(set(norm_vals))),
            canonical_mapping=norm_map,
            class_names=c_names,
            class_ids=tuple(range(len(c_names))),
            label_source=label_source,
        )
        return labels_arr, label_spec

    # Numeric / integer-coded labels without explicit label_mapping
    norm_tokens = [normalize_label_token(v) for v in raw_vals]
    try:
        int_vals = [int(t) for t in norm_tokens]
        labels_arr = np.array(int_vals, dtype=np.int64)
        uniq = sorted(set(int_vals))
        c_names = mapping.class_names or tuple(f"class_{c}" for c in uniq)
        label_spec = LabelSpec(
            target_name=target_name,
            task_type=TaskType.BINARY_CLASSIFICATION if len(uniq) == 2 else TaskType.MULTICLASS_CLASSIFICATION,
            original_values=tuple(str(u) for u in uniq),
            canonical_mapping={str(u): u for u in uniq},
            class_names=c_names,
            class_ids=tuple(uniq),
            label_source=label_source,
        )
        return labels_arr, label_spec
    except (TypeError, ValueError):
        return np.asarray(norm_tokens), None
