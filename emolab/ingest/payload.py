"""RawPayload contract separating physical file reading from semantic adaptation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from emolab.contracts import Field, ProvenanceRecord


@dataclass(frozen=True)
class RawPayload:
    """Physical reader output prior to dataset-specific semantic adaptation.

    Preserves raw arrays, tables, variable inventories, container metadata,
    and field-state certainty without prematurely normalizing labels or identities.
    """

    source_path: str
    physical_format: str
    reader_id: str
    checksum_sha256: str = ""
    data: Optional[np.ndarray] = None
    named_arrays: dict[str, np.ndarray] = field(default_factory=dict)
    array_inventory: dict[str, tuple[tuple[int, ...], str]] = field(default_factory=dict)
    tabular_data: Optional[Any] = None  # e.g. pandas.DataFrame when CSV
    column_names: tuple[str, ...] = ()
    axes: Optional[tuple[str, ...]] = None
    sampling_frequency: Field[float] = field(default_factory=lambda: Field.unknown("not inspected"))
    channel_labels: Field[tuple[str, ...]] = field(default_factory=lambda: Field.unknown("not inspected"))
    channel_units: Field[tuple[str, ...]] = field(default_factory=lambda: Field.unknown("not inspected"))
    channel_sampling_frequencies: Optional[tuple[float, ...]] = None
    annotations: tuple[tuple[float, float, str], ...] = ()
    epoch_info: dict[str, Any] = field(default_factory=dict)
    raw_metadata: dict[str, Any] = field(default_factory=dict)
    provenance: Optional[ProvenanceRecord] = None
    parse_ok: bool = True
    error: Optional[str] = None
