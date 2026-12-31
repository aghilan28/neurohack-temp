"""Semantic adapter base interface, confirmation structures, and AdapterRegistry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from pydantic import BaseModel, ConfigDict

from emolab.config import EmolabConfig
from emolab.contracts import EEGDataset

from ..exceptions import AdapterNotFoundError, AmbiguousAdapterError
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

    def select(self, payload: RawPayload, *, adapter_id: Optional[str] = None) -> BaseDatasetAdapter:
        if adapter_id is not None:
            return self.get(adapter_id)
        candidates = [a for a in self._adapters.values() if a.can_adapt(payload)]
        if not candidates:
            raise AdapterNotFoundError(
                f"No registered adapter can adapt format {payload.physical_format!r}",
                context={"path": payload.source_path, "format": payload.physical_format},
            )
        if len(candidates) > 1:
            raise AmbiguousAdapterError(
                f"Multiple adapters {[c.adapter_id for c in candidates]} claim {payload.source_path}; specify adapter_id",
                context={"candidates": [c.adapter_id for c in candidates]},
            )
        return candidates[0]
